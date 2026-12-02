"""Listen to the default microphone with the local Tiny Streaming checkpoint."""
from pathlib import Path

from moonshine_voice import MicTranscriber, ModelArch

# Beside this file, so the script does not depend on the working directory.
MODEL_DIR = Path(__file__).resolve().parent / "baseline" / "artifacts"


def main():
    if not (MODEL_DIR / "streaming_config.json").is_file():
        raise FileNotFoundError(
            f"Missing Moonshine checkpoint in {MODEL_DIR}. Run tinysegment setup-weights --speech."
        )
    mic = (
        MicTranscriber()
        .models_from(MODEL_DIR)
        .model_arch(ModelArch.TINY_STREAMING)
        .update_interval(0.1)
        .on_text(lambda text: print("\r" + text[:120].ljust(120), end="", flush=True))
        .on_line(lambda line: print("\n" + line.text))
    )
    mic.load()
    mic.start()
    try:
        input("Listening. Press Enter to stop. ")
    finally:
        mic.stop()
        mic.close()


if __name__ == "__main__":
    main()
