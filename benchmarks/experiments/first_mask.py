"""Time SAM image encoding and decoding one fixed box on a resident RGB image."""
from time import perf_counter_ns


def first_mask(sam, image, box, *, stage_ends=None):
    sam.predictor.set_image(image)
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    result = sam.predictor.predict(box=box, multimask_output=False)
    if stage_ends is not None:
        stage_ends.append(perf_counter_ns())
    return result
