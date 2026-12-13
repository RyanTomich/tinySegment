"""Prune the CLIP text tower to six inherited blocks and distill it in FP32.

This is the ``pruned_int8`` tower before weight quantization. One distillation
writes this FP32 artifact and replaces ``pruned_int8`` with the INT8 copy of the
same weights, so the two variants differ only by the integer rounding.
"""
import argparse
from pathlib import Path

from models.clip_vit_b32.pruned_int8.build import (
    FILENAME as INT8_FILENAME, HOLDOUT, KEPT_LAYERS, MLP_WIDTH, VARIANT as INT8_VARIANT,
    publish, train,
)
from models.clip_vit_b32.pruned_int8.build import _normalized
from models.clip_vit_b32.text_quant.build import min_cosine
from models.clip_vit_b32.text_quant.model import quantize_tower
from models.storage import sha256

VARIANT = 'pruned'
FILENAME = 'text-fp32.pt'


def build(weights_dir=None, *, epochs=60, batch_size=16, learning_rate=2e-5):
    stage, student, trained = train(weights_dir, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
    common = {
        'kept_layers': list(KEPT_LAYERS),
        'mlp_width': MLP_WIDTH,
        'checkpoint_sha256': sha256(stage.checkpoint),
        'training_prompts': trained['prompts'],
        'holdout_prompts': list(HOLDOUT),
        'inherited_cosine': trained['inherited_cosine'],
        'distilled_cosine': trained['distilled_cosine'],
        'epochs_ran': len(trained['history']),
        'history': trained['history'],
    }
    fp32 = publish(student.state_dict(), dict(common, bits=32), VARIANT, FILENAME, weights_dir, replace=True)
    quantized = quantize_tower(student, 8).eval()
    quantized_cosine = min_cosine(trained['reference'], _normalized(quantized, trained['scored_batches']))
    int8 = publish(quantized.state_dict(), dict(common, bits=8, quantized_cosine=quantized_cosine),
                   INT8_VARIANT, INT8_FILENAME, weights_dir, replace=True)
    print(f'{VARIANT} distilled cosine {trained["distilled_cosine"]:.4f}', flush=True)
    print(f'{INT8_VARIANT} quantized cosine {quantized_cosine:.4f}', flush=True)
    print(fp32)
    return int8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    args = parser.parse_args()
    build(args.weights_dir, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)
