"""Detector variant `structured_channels_v1`.

Rebuilds the baseline detector, applies the recorded per-block hidden widths,
then loads the pruned tensors with STRICT key/shape checks. The detect()
contract is the baseline's, because the baseline `Detector` adapter is reused.

Artifact = {config, state_dict} (tensors + plain data, loaded weights_only=True).
No pickled modules, so it does not depend on Ultralytics pickle layout.
"""
from __future__ import annotations

from pathlib import Path

from models.yolo_world_v2_small.baseline.loader import load_detector as _load_baseline
from models.yolo_world_v2_small.structured_channels_v1.prune import (
    apply_widths, count_params, load_artifact, sha256_file,
)

VARIANT = "structured_channels_v1"
DEFAULT_REL = "yolo_world_v2_small/structured_channels_v1/artifacts/model_p20.pt"


def load_detector(*, weights_dir=None, checkpoint=None, device="cpu"):
    if device != "cpu" and str(device).split(":")[0] != "cpu":
        # Experiment is validated on CPU only; fail loudly rather than silently untested.
        raise ValueError("structured_channels_v1 is only validated on CPU")
    if checkpoint is None:
        from models.storage import default_weights_dir
        checkpoint = Path(weights_dir or default_weights_dir()) / DEFAULT_REL
    artifact = Path(checkpoint)
    if not artifact.is_file():
        raise FileNotFoundError(
            f"Build the artifact first (python -m models.yolo_world_v2_small."
            f"structured_channels_v1.prune --fraction 0.2 --out {artifact}): {artifact}")

    payload = load_artifact(artifact)
    # Baseline weights provide the architecture (and are verified by the baseline loader).
    stage = _load_baseline(weights_dir=weights_dir, device=device)
    baseline_params = count_params(stage.model)
    apply_widths(stage.model, payload["config"]["widths"])
    result = stage.model.load_state_dict(payload["state_dict"], strict=True)  # raises on mismatch
    stage.model.eval()
    stage.checkpoint = artifact.resolve()
    stage.metadata.update({
        "variant": VARIANT,
        "pruning": {k: v for k, v in payload["config"].items() if k != "widths"},
        "baseline_sha256": payload.get("baseline_sha256"),
        "artifact_sha256": sha256_file(artifact),
        "baseline_parameters": baseline_params,
        "parameters": count_params(stage.model),
    })
    return stage
