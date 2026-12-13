# Moonshine Tiny Streaming English

The baseline is the quantized `quantized_26_11_02` checkpoint. `tinysegment setup-weights --speech` downloads it into `baseline/artifacts/`. The speech extra supplies the runtime:

```sh
python -m pip install --no-build-isolation -e '.[speech]'
tinysegment setup-weights --speech
```

## Listen on the microphone

From the repository root, with that environment active:

```sh
python models/moonshine_tiny_streaming_en/test_interactive.py
```

On Windows the interpreter is `.venv\Scripts\python.exe`. The script resolves `baseline/artifacts` next to itself, so the working directory does not matter.

The current line redraws in place about ten times a second while you speak. A finished line prints when the segment ends. Press Enter to stop. This uses the default microphone only. `tinysegment video` is the camera session, and it also loads CLIP, YOLO-World, and SAM.

## Offline benchmark

The clip scoring recipe and the recorded 16-clip result are in [evaluation/README.md](evaluation/README.md).

Model list: https://moonshine-voice.readthedocs.io/en/latest/models/available-models/
