# TinySegment demo

`tinysegment demo` serves a page on `127.0.0.1:8766`. Say “hey Bob”, then name an object. The page shows the laptop camera, the line Moonshine is writing, the object taken from the finished line, and the segmentation mask.

```sh
python -m pip install --no-build-isolation -e '.[speech]'
tinysegment setup-weights --speech
python -m pip install reachy_mini
tinysegment demo
```

## What the page does

The microphone gate drops quiet audio. Three controls change that gate without a restart: level threshold, silence that ends an utterance, and the shortest burst that counts as speech. While the gate is open, Moonshine revises the current line and the page replaces that text. When silence closes the utterance, the finished line is checked for `hey Bob`.

`where are my keys?` and `help me find my keys` both become `keys`. That word is the CLIP prompt. YOLO-World and baseline SAM run on the newest camera frame, once per new object, and the mask is drawn over the image.

## Robot

Head motion uses `ReachyMini.look_at_image` on the mask centroid. That call needs a Reachy daemon already running on localhost, either hardware, MuJoCo, or mockup. This demo does not start the daemon.

- With a daemon connected, the head turns toward the mask. The pixel is scaled from the laptop frame to the robot camera resolution when that resolution is known.
- With no daemon, the camera, transcript, object, and mask still run. The page keeps a warning that no simulated or real robot is connected, and no look command is sent.
- An empty mask does not move the head.

## Design decisions

- The wake name is `Bob`, not `Reachy`. The streaming checkpoint was not reliably hearing `Reachy`. The name is one constant in `focus.py`. The demo also sets Moonshine's keyterm list to `Bob`. The baseline video command still boosts `Reachy`.
- The object is a rule, not a language model. It strips a short list of question frames and keeps the span after `my` or `the`. The two example sentences are tested. Longer or unusual phrasing will miss.
- Speech on the page is the streaming line, not the offline whole-clip benchmark. The benchmark still uses `transcribe_without_streaming`.
- Segmentation runs when the object changes, not on every frame. A live mask that tracked a moving object would spend a core continuously. That can be added after user testing.
- The picture is the laptop camera through OpenCV, including when a daemon is connected. The daemon and this page would otherwise fight over one webcam. The head command is separate and is skipped when the daemon is absent.
- Library thread pools are left at their defaults. Capping Moonshine, PyTorch, and OpenBLAS to one thread each is a later pass for the four-core robot.
