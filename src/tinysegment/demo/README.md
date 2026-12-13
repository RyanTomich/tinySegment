# TinySegment demo

Complete the [installation and weight setup](../../../README.md#installation) with speech enabled. Run these commands from the repository root.

```sh
source .venv/bin/activate
tinysegment demo
```

Open [the website](http://127.0.0.1:8766) and say **“Hey Bob, find my keys.”** The Python process needs access to your camera and microphone. If the wrong webcam opens, stop the server with Ctrl+C and try `tinysegment demo --camera 1`.

## What the page does

Moonshine updates the transcript while you speak. After a pause, the demo checks each finished line for “Hey Bob”, “Hi Bob”, “Okay Bob”, or an initial “Bob” and extracts the object. “Where are my keys?” and “help me find my keys” both yield `keys`.

Each spoken object command makes the [vision models](../../../README.md#models) segment the newest frame, even when you repeat the same target. The mask stays on that snapshot until the next command. An empty detection leaves the image unchanged.

If speech is cut short or ignored, adjust the level threshold, silence duration and minimum speech duration under **Microphone settings**. If vision fails to load, run the [installation check](../../../README.md#get-the-weights) in the same environment.

## Robot

For a USB-connected Reachy Mini, start the hardware daemon in one terminal.

```sh
source .venv/bin/activate
python -m pip install reachy_mini
reachy-mini-daemon
```

Leave the daemon running and launch the website in another terminal.

```sh
source .venv/bin/activate
tinysegment demo
```

The demo connects to an existing local daemon. With a robot camera available, it uses that camera and turns the head toward the mask centroid. An empty mask leaves the head in place. Without a daemon, the website uses the laptop camera and displays a warning.
