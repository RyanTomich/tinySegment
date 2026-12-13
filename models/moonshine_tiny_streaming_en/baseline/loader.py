"""Offline Moonshine Tiny Streaming English baseline."""
from pathlib import Path

from models.storage import default_weights_dir


def load_transcriber(*, weights_dir=None):
    """Preload the local checkpoint. The caller owns the returned transcriber."""
    model_dir = Path(weights_dir or default_weights_dir()) / 'moonshine_tiny_streaming_en' / 'baseline' / 'artifacts'
    if not (model_dir / 'streaming_config.json').is_file():
        raise FileNotFoundError(f'Missing local Moonshine Tiny Streaming checkpoint in {model_dir}. Run tinysegment setup-weights --speech.')

    from moonshine_voice import ModelArch, Transcriber
    transcriber = Transcriber(model_dir, ModelArch.TINY_STREAMING, options={'keyterm_boost': 5})
    transcriber.set_keyterms(['Reachy'])
    return transcriber
