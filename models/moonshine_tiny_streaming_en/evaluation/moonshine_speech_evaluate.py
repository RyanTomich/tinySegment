"""Score the quantized Tiny Streaming checkpoint on fixed clips.

Accuracy is word error rate after light normalization. Speed is the wall
clock of one whole-utterance transcription, reported as inverse real-time
factor and as per-clip latency. Voice activity detection is off, matching
the published LibriSpeech check and the offline Faster-Whisper runs.

This uses the local ``quantized_26_11_02`` files. It does not apply the
live loader's Reachy keyterm bias, and it does not time the streaming path.

Examples, from the repository root:

    python -m models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate --limit 16
    python -m models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate --limit 16 --single-thread
    python -m models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate --manifest clips.jsonl

A manifest line is ``{"audio": "clip.wav", "text": "the reference"}``.
The default set is the first ``--limit`` utterances of LibriSpeech test-clean.
"""
import argparse
import json
import os
import re
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from models.storage import default_weights_dir, manifest_entries, sha256

FAMILY = 'moonshine_tiny_streaming_en'
REVISION = 'quantized_26_11_02'
SAMPLE_RATE = 16000
RUNS = Path(__file__).resolve().parents[3] / 'runs' / FAMILY


def normalize(text):
    text = text.lower().replace('’', "'")
    text = re.sub(r"[^a-z0-9'\s]", ' ', text)
    return [word for word in text.split() if word]


def word_errors(reference, hypothesis):
    """Return (edit distance, reference length)."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    previous = list(range(cols))
    for i in range(1, rows):
        current = [i] + [0] * (cols - 1)
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    return previous[-1], len(reference)


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def model_dir(weights_dir=None):
    root = Path(weights_dir or default_weights_dir()).expanduser()
    return root / FAMILY / 'baseline' / 'artifacts'


def verified_entries(directory):
    """Return the speech manifest after checking this directory is that revision."""
    entries = manifest_entries(FAMILY)
    if not entries or any(REVISION not in entry['url'] for entry in entries):
        raise ValueError(f'Speech manifest is not {REVISION}')
    missing = [entry['file'] for entry in entries if not (directory / Path(entry['file']).name).is_file()]
    if missing:
        raise FileNotFoundError(
            f'Missing {REVISION} files in {directory}: {", ".join(missing)}. '
            'Run tinysegment setup-weights --speech.')
    for entry in entries:
        path = directory / Path(entry['file']).name
        actual = sha256(path)
        if actual != entry['sha256']:
            raise ValueError(f'Checksum mismatch for {path.name}: {actual}')
    return entries


def read_wav(path):
    with wave.open(str(path), 'rb') as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    if sample_width != 2:
        raise ValueError(f'{path} must be 16-bit PCM wav')
    audio = frames.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    if rate != SAMPLE_RATE:
        target = int(audio.size / rate * SAMPLE_RATE)
        audio = np.interp(np.linspace(0, max(audio.size - 1, 0), target), np.arange(audio.size), audio).astype(np.float32)
    return audio


def load_manifest(path):
    clips = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        audio_path = Path(item['audio'])
        if not audio_path.is_absolute():
            audio_path = Path(path).parent / audio_path
        clips.append({'id': item.get('id', audio_path.stem), 'audio': read_wav(audio_path), 'text': item['text']})
    return clips


def decode_audio_bytes(payload):
    import io

    import av

    with av.open(io.BytesIO(payload)) as container:
        stream = container.streams.audio[0]
        rate = int(stream.sample_rate)
        pieces = []
        for frame in container.decode(stream):
            samples = frame.to_ndarray()
            if np.issubdtype(samples.dtype, np.integer):
                samples = samples.astype(np.float32) / np.iinfo(samples.dtype).max
            else:
                samples = samples.astype(np.float32)
            if samples.ndim == 2:
                samples = samples.mean(axis=0)
            pieces.append(samples)
    audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
    return audio, rate


def to_16k(audio, rate):
    if rate == SAMPLE_RATE:
        return audio
    target = int(audio.size / rate * SAMPLE_RATE)
    return np.interp(np.linspace(0, max(audio.size - 1, 0), target), np.arange(audio.size), audio).astype(np.float32)


def load_librispeech(limit):
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError('LibriSpeech loading needs the datasets package: python -m pip install datasets av') from exc
    dataset = load_dataset('openslr/librispeech_asr', 'clean', split='test', streaming=True)
    dataset = dataset.cast_column('audio', Audio(decode=False))
    clips = []
    for row in dataset:
        payload = row['audio'].get('bytes')
        if not payload:
            continue
        audio, rate = decode_audio_bytes(payload)
        clips.append({'id': row['id'], 'audio': to_16k(audio, rate), 'text': row['text']})
        if len(clips) >= limit:
            break
    return clips


def load_transcriber(directory, *, single_thread=False):
    if single_thread:
        # Read by the native library when each ONNX Runtime session is created.
        os.environ['MOONSHINE_ORT_SINGLE_THREAD'] = '1'
    from moonshine_voice import ModelArch, Transcriber

    # Whole clips are already one utterance. A live VAD would split them and add insertions.
    return Transcriber(directory, ModelArch.TINY_STREAMING, options={
        'vad_threshold': 0, 'vad_max_segment_duration': 3600})


def transcribe(transcriber, audio):
    transcript = transcriber.transcribe_without_streaming(audio.tolist(), SAMPLE_RATE)
    return ' '.join(line.text.strip() for line in transcript.lines if line.text.strip()).strip()


def benchmark(directory, clips, *, single_thread=False):
    started = time.perf_counter()
    transcriber = load_transcriber(directory, single_thread=single_thread)
    load_s = time.perf_counter() - started
    transcribe(transcriber, clips[0]['audio'])

    errors = words = 0
    infer_times = []
    audio_s = 0.0
    try:
        for clip in clips:
            started = time.perf_counter()
            hypothesis = transcribe(transcriber, clip['audio'])
            infer_times.append(time.perf_counter() - started)
            distance, ref_len = word_errors(normalize(clip['text']), normalize(hypothesis))
            errors += distance
            words += ref_len
            audio_s += clip['audio'].size / SAMPLE_RATE
    finally:
        transcriber.close()

    infer_s = float(sum(infer_times))
    return {
        'id': 'tiny-streaming-en',
        'revision': REVISION,
        'ort_threads': 1 if single_thread else None,
        'load_s': round(load_s, 3),
        'clips': len(clips),
        'audio_s': round(audio_s, 2),
        'wer': round(errors / words, 4) if words else None,
        'rtfx': round(audio_s / infer_s, 2) if infer_s else None,
        'infer_mean_ms': round(1000 * float(np.mean(infer_times)), 1),
        'infer_p50_ms': round(1000 * percentile(infer_times, 50), 1),
        'infer_p90_ms': round(1000 * percentile(infer_times, 90), 1),
    }


def print_table(row):
    wer = f'{100 * row["wer"]:.1f}%' if row['wer'] is not None else 'n/a'
    print()
    print(f'{"model":<20} {"WER":>7} {"RTFx":>7} {"mean ms":>8} {"p50 ms":>8} {"p90 ms":>8} {"load s":>7}')
    print(f'{row["id"]:<20} {wer:>7} {row["rtfx"]:>7.2f} {row["infer_mean_ms"]:>8.0f} '
          f'{row["infer_p50_ms"]:>8.0f} {row["infer_p90_ms"]:>8.0f} {row["load_s"]:>7.2f}')
    print()
    print('WER is substitutions+insertions+deletions over reference words, after lowercasing and stripping punctuation.')
    print('RTFx is audio seconds / compute seconds. mean/p50/p90 are per-clip transcribe_without_streaming times.')
    print('One warmup call on the first clip is not scored. Voice activity detection is off.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, help='JSONL of wav path plus reference text')
    parser.add_argument('--limit', type=int, default=16, help='LibriSpeech test-clean clips when no manifest is given')
    parser.add_argument('--weights-dir', type=Path, help='Parent of the model family directories')
    parser.add_argument('--output', type=Path, help='Report path. Default: runs/moonshine_tiny_streaming_en/<utc>.json')
    parser.add_argument('--single-thread', action='store_true',
                        help='Run ONNX Runtime on the calling thread (MOONSHINE_ORT_SINGLE_THREAD=1)')
    args = parser.parse_args(argv)

    directory = model_dir(args.weights_dir)
    entries = verified_entries(directory)
    if args.manifest:
        clips = load_manifest(args.manifest)
        source = str(args.manifest)
    else:
        print(f'Loading {args.limit} LibriSpeech test-clean clips...')
        clips = load_librispeech(args.limit)
        source = f'openslr/librispeech_asr clean test, first {len(clips)}'
    if not clips:
        raise SystemExit('No clips to score')

    print(f'Running {REVISION}{" on one ORT thread" if args.single_thread else ""}...')
    row = benchmark(directory, clips, single_thread=args.single_thread)
    print_table(row)
    destination = args.output
    if destination is None:
        RUNS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        destination = RUNS / f'{stamp}.json'
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'source': source,
        'revision': REVISION,
        'model_dir': str(directory),
        'files': {Path(entry['file']).name: entry['sha256'] for entry in entries},
        'transcription': 'transcribe_without_streaming',
        'vad': 'disabled',
        'ort_threads': 1 if args.single_thread else None,
        'models': [row],
    }
    destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {destination}')
    return report


if __name__ == '__main__':
    main()
