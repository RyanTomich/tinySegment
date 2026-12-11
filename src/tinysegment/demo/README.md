# TinySegment demo

`tinysegment demo` serves a page on `127.0.0.1:8766`. Say “Hey Bob”, “Hi Bob”, “Okay Bob”, or simply “Bob” followed by the object. The page shows the laptop camera, the line Moonshine is writing, the object taken from the finished line, and the segmentation mask.

```sh
python -m pip install --no-build-isolation -e '.[speech]'
tinysegment setup-weights --speech
tinysegment demo
```

Open [the website](http://127.0.0.1:8766) in a browser. The server captures audio and video on the host that launched the command. For another webcam, use `tinysegment demo --camera 1`. macOS tries AVFoundation first. Windows tries DirectShow and then Media Foundation. Both fall back to OpenCV’s default. The camera status lists the attempted backends if capture fails.

### Run with the compiled detector and pruned SAM

From the checkout root, activate the Python 3.12 environment containing ExecuTorch 1.6.0,
the speech extra and the Reachy Mini SDK. Start the demo on the machine running the Reachy daemon.

```sh
tinysegment demo --weights-dir models \
  --detector-variant xnnpack_int8 \
  --segmenter-variant pruned_int8_stage3_stage4 \
  --segmenter-checkpoint models/efficientvit_sam_l0/pruned/prune50/best/model.pt
```

On another machine, copy the current source and these Git-ignored assets from the model checkout.
Keep the same relative paths. Run `tinysegment setup-weights --weights-dir models --speech` for
the baseline weights and Moonshine.

- `models/yolo_world_v2_small/xnnpack_int8/artifacts/`
- `models/efficientvit_sam_l0/pruned_int8_stage3_stage4/artifacts/`
- `models/efficientvit_sam_l0/pruned/prune50/best/model.pt`

The detector fits the camera frame inside its compiled 640 × 480 (height × width) input and maps
boxes back to camera coordinates. SAM receives the original frame. For an onboard launch, use
`ssh -L 8766:127.0.0.1:8766 USER@ROBOT` from the laptop and open `http://127.0.0.1:8766` there.

## What the page does

The microphone gate drops quiet audio. Three controls change that gate without a restart: level threshold, silence that ends an utterance, and the shortest burst that counts as speech. While the gate is open, Moonshine revises the current line and the page replaces that text. When silence closes the utterance, the finished line is checked for a wake phrase and object. Use bare “Bob” at the start of the line. Request history highlights the accepted wake phrase in blue and the object sent to the detector in amber, even when no boxes are found. The timing table shows the newest events first and scrolls to older entries.

`where are my keys?` and `help me find my keys` both become `keys`. That word is the CLIP prompt. The selected YOLO-World and SAM variants run on the newest camera frame, once per object command, including repeated requests for the same object, and the mask is drawn over the image.

## Robot

On the host connected to Reachy, run `python -m pip install reachy_mini` and start the daemon before launching the website. Head motion uses `ReachyMini.look_at_image` on the mask centroid. That call needs a Reachy daemon already running on localhost, either hardware, MuJoCo, or mockup. This demo does not start the daemon.

- When a Reachy daemon is connected, the page shows the robot camera and the head turns toward the mask centroid.
- With no daemon, the page uses the laptop camera and keeps a warning that the head will not move. Start the hardware daemon before `tinysegment demo` when the robot is plugged in over USB: `reachy-mini-daemon`.
- An empty mask does not move the head.

## Design decisions

- The wake name is `Bob`, not `Reachy`. The streaming checkpoint was not reliably hearing `Reachy`. The name is one constant in `focus.py`. The demo also sets Moonshine's keyterm list to `Bob`.
- The object is a rule, not a language model. It strips a short list of question frames and keeps the span after `my` or `the`. The two example sentences are tested. Longer or unusual phrasing will miss.
- Speech on the page is the streaming line, not the offline whole-clip benchmark. The benchmark still uses `transcribe_without_streaming`.
- Repeat “hey Bob, find a person” to refresh the mask using the latest frame.
- The picture comes from the Reachy camera when the daemon is connected, so the pixel sent to `look_at_image` is in that camera. The laptop camera is only the fallback when no daemon is running.
- Library thread pools are left at their defaults. Capping Moonshine, PyTorch, and OpenBLAS to one thread each is a later pass for the four-core robot.
