"""Portable box-prompted SAM inference bundles."""
from pathlib import Path


def load_bundle(directory):
    from models.efficientvit_sam_l0.int8_stage3_stage4 import PRUNED_INT8_VARIANT
    from models.efficientvit_sam_l0.int8_stage3_stage4.loader import load_research_segmenter

    directory = Path(directory)
    return load_research_segmenter(checkpoint=directory / 'model.pt', program_dir=directory,
                                   variant=PRUNED_INT8_VARIANT)
