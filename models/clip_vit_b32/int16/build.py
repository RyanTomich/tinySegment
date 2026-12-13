"""Build the weight-only INT16 CLIP text artifact."""
import argparse
from pathlib import Path

from models.clip_vit_b32.text_quant.build import build as build_text

VARIANT = 'int16'


def build(weights_dir=None):
    return build_text(16, VARIANT, weights_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    args = parser.parse_args()
    print(build(args.weights_dir))
