# Quantized Moonshine Tiny Streaming on LibriSpeech clips

This scores the local `quantized_26_11_02` checkpoint. Each clip is one call to `transcribe_without_streaming` with voice activity detection off. The live loader's Reachy keyterm is not applied. One warmup call on the first clip is not scored.

## Run from the checkout

Use the baseline Python 3.12 environment with the speech extra installed. The default set is the first `--limit` utterances of LibriSpeech test-clean, which needs two more packages. A manifest of 16-bit PCM wav files skips that download. Paths in the manifest are relative to the manifest file.

```sh
python -m pip install --no-build-isolation -e '.[speech]'
tinysegment setup-weights --speech
python -m pip install datasets av
python -m models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate --limit 16
python -m models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate --limit 16 --single-thread
```

```sh
python -m models.moonshine_tiny_streaming_en.evaluation.moonshine_speech_evaluate --manifest clips.jsonl
```

A manifest line is `{"audio": "clip.wav", "text": "the reference"}`. The command checks the eight files in `baseline/artifacts/` against the speech manifest and prints the table. `--single-thread` sets `MOONSHINE_ORT_SINGLE_THREAD=1` before the native sessions are created, so ONNX Runtime stays on the calling thread.

## Recorded comparison

The first 16 LibriSpeech test-clean clips are 125.85 seconds of audio. Both columns use that slice, voice activity detection off, and no Reachy keyterm. This slice ranks a checkpoint. The published LibriSpeech test-clean number for this model uses the full set.

| | Default pool | One ORT thread |
| --- | ---: | ---: |
| Word error rate | 4.42% | 4.42% |
| Real-time factor | 23.84 | 11.68 |
| Mean transcription | 329.9 ms | 673.3 ms |
| Median transcription | 202.1 ms | 468.6 ms |
| 90th percentile | 750.1 ms | 1506.3 ms |
| Checkpoint load | 0.348 s | 0.556 s |

| Resource | Default pool | One ORT thread |
| --- | --- | --- |
| CPU | 13th Gen Intel Core i9-13900H, 14 cores, 20 logical processors, 2.6 GHz base. Affinity was not limited. | Same CPU, no affinity limit. |
| GPU | None. RTX 4070 Laptop (8188 MiB) and Iris Xe are installed. `onnxruntime.dll` is the oneDNN CPU build, and `nvidia-smi` showed no compute process. | Same. |
| Memory | Peak resident set 825 MB. 501 MB after the clips were decoded, 607 MB after the checkpoint loaded. | Peak resident set 821 MB. |
| Inference threads | The native library adds an ONNX Runtime pool. The scoring process held 63 OS threads. A process that only loads the library, without the dataset client, holds 51. | One thread recorded the CPU time of a clip. Loading the library did not add threads: the scoring process stayed at the 37 it already had from the interpreter and dataset client. |
