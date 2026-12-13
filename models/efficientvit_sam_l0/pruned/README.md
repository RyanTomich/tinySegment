# Pruned EfficientViT-SAM L0

Structural pruning of the SAM image encoder. The prompt encoder and the mask decoder are left as they are. This package holds the surgery (`surgery.py`), the checkpoint format and its loader (`loader.py`), and the `pruned` segmenter variant. On top of that API sit the calibration data (`calibration.py`), importance scores (`importance.py`), width allocation (`allocate.py`), closed-form recovery (`reconstruct.py`) and the build CLI (`build.py`). Weights are never trained by gradient descent; gradients are used only to compute importance scores.

## Groups

Every group is named by its dotted module path from the `EfficientViTSam` root, as `model.get_submodule(path)` resolves it.

| Kind | Module | L0 baseline (`enumerate_groups`) |
| --- | --- | --- |
| hidden group | `MBConv`, `FusedMBConv` or `ResBlock` | 19 groups. Backbone `stages.{0..4}` entries and bodies, the four stage-4 `local_module.main`, and `neck.middle.op_list.{0..3}.main` |
| head group | `LiteMLA` | `stages.4.op_list.{1..4}.context_module.main`, 16 heads of dim 32 each |
| removable unit | `ResidualBlock` with an identity shortcut | 19 units: `stages.0.op_list.1`, `stages.1.op_list.1`, `stages.2.op_list.1`, `stages.3.op_list.{1..4}`, `stages.4.op_list.{1..4}.context_module` and `.local_module`, `neck.middle.op_list.{0..3}` |

Backbone paths start with `image_encoder.backbone.` and neck paths with `image_encoder.`. The stride-2 entries `stages.{1..4}.op_list.0` have no shortcut, so they cannot be removed, but their hidden channels can be pruned.

The hidden channels of each block are:

* `MBConv`: `inverted_conv` output rows (with bias and norm), then the depthwise `depth_conv` channels (with bias, norm and `groups`), then `point_conv` input columns.
* `FusedMBConv`: `spatial_conv` output rows (with bias and norm), then `point_conv` input columns.
* `ResBlock`: `conv1` output rows (with norm), then `conv2` input columns.

For a `LiteMLA` with H heads of dim d, head h owns qkv channels `[3d*h, 3d*h+3d)`. The same channels are sliced in every `aggreg` branch: the depthwise 5x5 convolution, and the 1x1 convolution grouped by 3H. The `proj` input carries `[H scale-1 heads | H aggregated heads]`, each block d channels wide. Head h therefore keeps `proj` columns `[d*h, d*h+d)` and `[d*(H+h), d*(H+h)+d)`. Linear attention normalizes each head separately, so pruning a head gives the same result as zeroing its attention output before `proj`.

## Spec

```json
{"format": "tinysegment-pruned-efficientvit-sam-l0/v1",
 "removed": ["image_encoder.neck.middle.op_list.2"],
 "hidden": {"image_encoder.backbone.stages.3.op_list.0.main": [0, 5, 9]},
 "heads": {"image_encoder.backbone.stages.4.op_list.1.context_module.main": [0, 3, 7]}}
```

All indices are **original** (unpruned) channel and head numbers, sorted. The model's channels appear in that order. The surgery keeps the spec on the model, and `current_spec(model)` returns a canonical copy of it. A model that was never touched has the empty spec. Pruning a group a second time composes the index lists. Removing a unit drops every hidden or head entry inside it. A hidden entry can also keep every channel, which leaves the group unpruned.

The optional `"replaced": {unit path: "conv1x1"}` lists removed units that were replaced by `surgery.LinearUnit` (`x + conv1x1(x)`, biased, created as zeros). Every replaced unit is also listed under `removed`. The key appears only when it is not empty, so specs without replacements keep their earlier form. `replace_unit(model, path)` removes a unit and inserts the replacement, and `apply_spec` rebuilds it. The weights come from the state dict.

## API (`models.efficientvit_sam_l0.pruned.surgery`)

Each operation edits the model in place and returns it. Rebuilt `Conv2d` and `BatchNorm2d` modules keep their dtype, device, `requires_grad`, training flag, eps, momentum and running statistics.

| Function | Behaviour |
| --- | --- |
| `build_l0_architecture()` | Randomly initialized L0 in eval mode, equal to `create_efficientvit_sam_model('efficientvit-sam-l0', pretrained=False)`, including `set_norm_eps(model, 1e-6)`. |
| `enumerate_groups(model)` | `{'hidden': {path: width}, 'heads': {path: heads}, 'units': [paths]}` at current sizes, in module order. Removed units and the groups inside them are absent. |
| `prune_hidden(model, path, keep_idx, *, original=False)` | Keeps the listed hidden channels. By default `keep_idx` are positions in the current (possibly already pruned) model. With `original=True` they are original channel numbers. |
| `prune_heads(model, path, keep_heads, *, original=False)` | Same as `prune_hidden`, for the heads of a `LiteMLA`. |
| `remove_unit(model, path)` | Replaces the unit with `IdentityLayer`. |
| `replace_unit(model, path, kind='conv1x1', *, channels=None)` | Removes the unit and puts a zero-initialized `LinearUnit` in its place, recorded under `replaced`. An already removed unit needs `channels`. `unit_channels(unit)` gives a unit's width. |
| `apply_spec(model, spec)` | Applies removed units, then hidden entries, then heads, until `current_spec(model) == spec`. The model must be unpruned, or pruned less than the spec. |
| `current_spec(model)`, `normalize_spec(spec)`, `empty_spec()`, `spec_json(spec)` | Spec bookkeeping and validation. |
| `kept_indices(model, path)` | Original indices that a hidden or head group currently keeps, in channel order. Use it to map current positions to original ones. |
| `hidden_parts(block)` | `(producers, consumer)` ConvLayers. The consumer's input is the hidden activation, so a forward pre-hook on it can capture or mask hidden channels. |
| `head_qkv_channels(mla, heads)`, `head_proj_channels(mla, heads)`, `num_heads(mla)`, `hidden_width(block)`, `is_unit(module)` | Channel maps for the hooks that importance scoring uses. |
| `round_width(width, multiple=16, minimum=16)` | Nearest multiple of `multiple` (ties round up), never below `minimum`. Clamp the result to the group's width. |
| `save_pruned(model, path, meta=None, *, sidecars=True)` | Writes `{'format', 'spec', 'state_dict', 'meta'}` atomically with `torch.save`. With `sidecars`, also writes `spec.json` and `build.json` (format, model file name, sha256, parameter count, `meta`) beside it. `meta` must be a JSON-serializable dict. Refuses to write over the original checkpoint. |

Saved models go to `runs/pruning/models/<name>/model.pt`, with `spec.json` and `build.json` beside it. Every file loads with `torch.load(path, weights_only=True)`.

## Loading (`models.efficientvit_sam_l0.pruned.loader`)

* `load_pruned_model(path, device='cpu')` builds the architecture, applies the saved spec and loads the state dict strictly. It returns an `EfficientViTSam` in eval mode, float32. A file that is unreadable, in the wrong format or with an incompatible spec raises `ValueError`.
* `load_segmenter(*, weights_dir=None, checkpoint=None, device='cpu')` wraps that model in the baseline `Segmenter`, and so in `EfficientViTSamPredictor`. `checkpoint` is required. `weights_dir` is accepted and ignored. Stage metadata records `variant: pruned`, the checkpoint sha256, the removed units, the kept widths and `meta`.
* `read_pruned(path)` returns the raw payload.

To use a model by name: `"baseline"` is `load_segmenter().model` from `tinysegment`, and any other value is a path that goes to `load_pruned_model(path)`.

The pipeline registers the variant as `pruned`:

```sh
tinysegment segment tests/fixtures/bus.jpg --boxes outputs/boxes.json \
  --variant pruned --checkpoint runs/pruning/models/<name>/model.pt --output outputs/pruned.npz
python -m benchmarks.pipeline_latency tests/fixtures/bus.jpg person --segmenter-variant pruned \
  --segmenter-checkpoint runs/pruning/models/<name>/model.pt
```

## Example

```python
from tinysegment import load_segmenter
from models.efficientvit_sam_l0.pruned import surgery

model = load_segmenter().model
groups = surgery.enumerate_groups(model)
path = 'image_encoder.backbone.stages.3.op_list.0.main'
width = surgery.round_width(groups['hidden'][path] * 0.5)
surgery.prune_hidden(model, path, range(width))        # Normally the top-scoring channels.
surgery.remove_unit(model, 'image_encoder.neck.middle.op_list.3')
surgery.save_pruned(model, 'runs/pruning/models/example/model.pt', meta={'recipe': 'example'})
```

## Calibration data (`calibration.py`)

The calibration images are 768 COCO **train2017** images, so they never overlap the val2017 benchmark in `../evaluation/`. They share its data root (`$COCO_ROOT`, else `models/data/coco2017/` in a checkout). Fetch them once with `python -m models.efficientvit_sam_l0.pruned.calibration setup [--coco-root DIR]`. Setup uses the evaluation's verified download helpers. It reads `instances_train2017.json` from `annotations/` when it is present, and otherwise extracts it from the official archive, and checks its SHA-256. `random.Random(0)` samples 768 ids from the sorted ids of images with at least one non-crowd annotation of area at least 1 and a positive box. The first 512 are `calib` and the last 256 `heldout`. Setup writes `annotations/instances_train2017_calib768.json`, those images' entries of the official file, and `annotations/calibration_train2017.json`, the manifest in sampled order. It then fetches the images into `train2017_subset/` and checks that each decodes at its annotated size. It reuses existing files, so a prepared root needs no downloads.

`CalibrationSet(coco_root, role='calib'|'heldout', limit=None, cache=True, max_boxes=4)` iterates the images of the root's `annotations/calibration_train2017.json` for one role, in manifest order. The calib role has 512 images and the heldout role 256. A missing manifest or image raises `FileNotFoundError` before any record is built. Images are decoded as RGB without EXIF transposition, as in `models/coco.py`, and preprocessed by the model's own `EfficientViTSam.transform`, the same steps `EfficientViTSamPredictor.set_image` runs. Boxes go through `predictor.apply_boxes_torch`. A test checks both against the predictor with `torch.equal`.

| Record field | Meaning |
| --- | --- |
| `x` | float32 `(1, 3, 512, 512)` network input |
| `original_size`, `input_size`, `resized_size` | raster `(H, W)`; the resized size in the 1024 prompt frame (`predictor.input_size`); the resized size inside the 512 input |
| `boxes`, `boxes_xyxy`, `ann_ids`, `areas` | up to `max_boxes` instances (largest `area` first, ties by id), in the 1024 frame and in pixels |
| `masks` | bool `(B, H, W)` ground truth from `COCO.annToMask` |
| `target`, `valid` | float32 `(B, 1, 256, 256)` low-resolution target and the `(1, 1, 256, 256)` cells inside the image |

The decoder's 256x256 logits cover the padded 1024x1024 prompt frame. Each logit is a 4x4 block of that frame, which is 2x2 pixels of the 512 input. `postprocess_masks` maps the logits back to the image: bilinear to 1024, crop to `input_size`, then bilinear to the original size. The target inverts that chain. The mask is resized bilinearly to `input_size` (antialiased when shrinking), zero-padded at the bottom and right to 1024, then area-averaged over 4x4 blocks. Upsampling the target with `postprocess_masks` and thresholding it at 0.5 recovers each large ground-truth mask with IoU above 0.9 (tested).

`head(n, masks=False)` gives the first `n` records as a view that shares the cache. With `masks=False` the records carry only the image fields. `images()` yields only the inputs. `cache=True` keeps the resized uint8 raster (about 0.5 MiB per image) and the masks as RLE. `fingerprint(masks=None)` identifies the content independently of where the files are stored. It gives `role`, `count` and `images_sha256`, the SHA-256 of the ordered `[id, file sha256]` pairs, hashed from the local files. With masks it adds `max_boxes` and `annotations_sha256`. `describe()` adds the paths, the manifest hash and the first and last ids.

## Importance scores (`importance.py`)

All scores are computed on the unpruned baseline in eval mode. Larger means more important. Each function returns `{path: tensor}`, with one score per channel or head, or a 0-d tensor per unit. `to_json`/`from_json` convert these to and from lists. `score_pass` runs one forward pass, or one forward and backward pass, per image and collects every hook-based criterion at once.

| Kind | Criterion | Definition |
| --- | --- | --- |
| hidden | `act_norm` | Structured Wanda: `||a_j||_2` over all positions times `||W_consumer[:, j]||_2`, where `a` is the activation entering the consumer conv |
| hidden | `act_centered` | The same with `a_j` centered on its calibration mean. The refit intercept absorbs a dropped channel's mean. L0's stage-3/4 hidden activations are nearly constant over positions (variance about 1e-4 of the squared mean), so the uncentered norm mostly measures the mean there. |
| hidden | `taylor` | `sum over images (sum over positions a_j * dL/da_j)^2` |
| hidden | `taylor_centered` | The same with `a_j - mean_j` (calibration mean over the Taylor images): the first-order loss change when the recovery keeps the channel's mean. Computed in the same pass. |
| hidden | `l1` | `sum |W_consumer[:, j]|` (data-free baseline) |
| heads | `taylor` | `E |dL/dgate_h|` for a gate of ones on head h's attention output before `proj` (Michel et al.) |
| heads | `ablation` | Normalized embedding MSE with head h zeroed. Each block's input is cached and 16 heads are batched. |
| units | `block_influence` | `1 - mean cosine(unit input, unit output)` over positions and images |
| units | `ablation` | The unit alone removed: `nmse` (normalized embedding MSE), `task` loss and `task_delta`. Only the unit's stage onward is re-run. With `bn_images` the ablated copy is first BN-recalibrated and then run in full. |

Task loss `L`: `20 * BCE + dice` between the single-mask (token 0) low-res logits of the image's boxes and `target`, over `valid` cells, averaged over boxes. Gradients flow through the frozen prompt encoder and decoder. Parameters are set to `requires_grad=False` during the pass and restored afterwards. In a gradient pass, an image without boxes still runs a no-grad forward for the other criteria and adds nothing to the Taylor scores.

Choosing a criterion:

* **Centered or not.** The refit intercept and the BN recalibration both restore a dropped channel's mean, and L0's stage-3/4 hidden activations are nearly constant over positions. The uncentered `act_norm` and `taylor` therefore mostly rank channels by a mean the recovery puts back. In the review's check, four stage-4 local MBConvs and `stages.3.op_list.2` were halved, with scores from 4 images and a group refit on 8, and NMSE measured on 4 held-out images. `act_centered` gave 0.053, three random selections 0.070 to 0.077, `act_norm` 0.100, `taylor` 0.119 and `l1` 0.173. The build therefore defaults to `act_centered` whenever the refit or the BN recalibration is on, and to `act_norm` otherwise. The sample is small and the metric is NMSE, not mIoU.
* **`taylor_loss`** (`score_pass(..., taylor_loss=...)`, and the recipe's top-level key). The task loss has no upper bound, so with `'task'` (the default) a few boxes the baseline gets confidently wrong against the annotation dominate the gradients. In the review's check, 3 of 12 images held 99.7% or more of the hidden Taylor mass. `'relative'` differentiates `mean_b L_b / stopgrad(L_b)`, the gradient of `mean_b log L_b`, so each box counts by its relative loss change. It applies to every Taylor criterion, hidden and heads. Reported losses stay the plain task loss. On the first 12 calib images, `'relative'` lowered the three top images' share of the score mass from 0.998 or more to between 0.72 and 0.88 in four hidden groups, for both Taylor criteria. For one LiteMLA's heads it fell from 0.96 to 0.52. Squaring the per-image sums keeps the hidden scores heavy-tailed even so.

## Allocation (`allocate.py`)

`mac_costs(model)` runs one 512x512 forward pass and counts convolution MACs (`out_hw * out * in/groups * k^2`) and the LiteMLA attention matmuls. These are the operators fvcore's convolution and matmul handles count. One hidden channel costs its producer output rows plus its consumer input column. One head costs its qkv rows, its aggregation rows, its attention and its `proj` columns. The L0 baseline encoder is 34.775 GMAC. The stage-0 ResBlock channel (37.7 MMAC), the neck and stage-1 body channels (10.5 MMAC) and the heads (23.5 MMAC) are the most expensive per unit.

* `uniform_widths(groups, keep)`: each group keeps `round_width(width * keep)` channels, clamped to its width. `max_prune` is not applied.
* `global_allocation(groups, scores, costs, keep=... | target_macs=..., total_macs=..., normalize='mean', cost_power=1.0)`: scores are divided by their group mean (`normalize='mean'`), by their group sum (`'sum'`), or left raw (`'none'`). Channels are then removed in blocks of `round_to`, taking the block with the lowest mean normalized score per `cost ** cost_power` first. No group goes below `max(min_width, ceil_to(width * (1 - max_prune)))`. `keep` is the kept fraction of the scoped groups' MACs, or of their channels with `measure='channels'`. `target_macs` is the encoder total. The greedy stops at the first block that meets the target, so it overshoots by less than one block. An unreachable target raises `ValueError`. `info` records `floor_groups`, the groups that ended at their lower bound, and `untouched_groups`.
  * **The default is cost-ordered.** Mean normalization gives every group an average channel score of 1, so between groups only the per-channel cost is left. That cost spans 0.26 to 37.7 MMAC in L0 (143x). With `cost_power=1`, the most expensive groups (stage-0 body, stage-1/2, neck) therefore go to their floor first whatever the scores say. In the review's check, `keep: 0.6` with `l1` scores left stages 3 and 4 untouched. Two options keep the scores in play. `normalize='sum'` uses each channel's share of its group, which leaves the groups' total MACs (0.55 to 2.95 GMAC, 5.4x) as the term between groups. `cost_power` below 1 weakens the cost term. `normalize='none'` is for criteria in common units, such as Taylor scores or ablation. Check `floor_groups` in `build.json`.
* `top_indices`, `head_allocation(head_counts, scores, keep)` and `choose_units(scores, count, costs=None)` (lowest score, or lowest score per MAC). With costs, a negative score, meaning removal helps as `task_delta` can say, ranks by `score * cost`. All negative scores then come first, and a larger benefit or a larger saving ranks earlier.
* Scopes: `all`, `backbone`, `neck`, `stage0`..`stage4`, `stage4_local`, `stage4_context`, `entries`, `bodies`, or a list that mixes paths and scope names. A scope that selects no group raises `ValueError`, for example `neck` for heads or `stage4_context` for hidden groups. Pass `allow_empty=True` to get an empty list instead.

## Recovery (`reconstruct.py`)

`refit_consumers(pruned, original, data, groups=None, ...)` refits the consumer of every pruned group. That is the 1x1 `point_conv` of an MBConv or FusedMBConv, the 3x3 `conv2` of a ResBlock (fitted on unfolded patches), the `proj` of a LiteMLA, and the conv of a `LinearUnit`. Each is fitted so that its pre-norm output on the pruned model's actual inputs matches the original model's pre-norm output at the same positions. For a `LinearUnit`, the target is `x + conv(x) = unit(x)`. The normal equations are accumulated in float64 over the images and at most `max_positions_per_image` sampled positions. The fit is a centered ridge solve, with `lambda = ridge * trace(C_zz) / D` and the intercept left unpenalized.

* **Ridge selection.** The default `ridge` is the grid `RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1)`. Every `check_every`-th image (default 4) is held out. Each candidate is solved on the remaining images and scored on the held-out ones. The winner is then re-solved on all images. With `keep_if_worse`, an item is left unchanged when no candidate beats its current weights on the held-out images. Selection matters here. In a check with 16 images, the best fixed ridge differed between groups (1e-1 for a stage-4 LiteMLA and local MBConv, about 1e-2 for a stage-3 body), and the grid matched or beat it on unseen images. The stage-3/4 activations vary little within an image, so the effective sample size is closer to the number of images than to the number of positions.
* **Intercept.** The intercept goes into the conv bias when the conv has one. Otherwise it is folded into the following BatchNorm, using `BN(y + b) == BN'(y)` with `running_mean' = running_mean - b`, which is exact in eval mode. Every L0 consumer is bias-free and followed by a BatchNorm, so the saved architecture is unchanged. Without a norm, a bias is added.
* **Order.** Items are fitted in forward order. With `schedule='group'` (the default), each item is fitted after every item before it, so every fit sees all upstream refits. With `schedule='stage'`, all items of a backbone stage or of the neck share one pass, so a later item is fitted on inputs from earlier items in its stage that are not yet refit. That is clearly worse when many groups are pruned. On a model with every hidden group at half width (8 refit images, 8 held-out images), the held-out normalized embedding MSE against the baseline was:

  | Recovery | NMSE |
  | --- | --- |
  | none | 1.94 |
  | BN recalibration only | 0.35 |
  | `stage` refit | 2.44 |
  | `group` refit | 0.21 |
  | `group` refit then BN (the build's order) | 0.21 |
  | BN, `stage` refit, BN | 1.30 |
  | BN, `group` refit, BN | 0.23 |
* **Cost.** `group` splits the encoder into segments (`encoder_segments`, `run_segment`): each backbone op, the neck input merge, each neck middle op, and the neck output with the norm. For every calibration image it keeps both models' activations at the current segment boundary (the frontier), plus the stage outputs the neck still needs. An item then re-runs only its own segment, truncated after the item, and the frontier advances once per segment. Caching starts at the first boundary where the frontier of all images fits in `cache_mib` (default 1024 MiB). With 128 images that is the input of the stage-1 body (`stages.1.op_list.1`), at 4 MiB per image and model. The frontier never grows after that point. It advances in place, one image at a time, so the cache peaks at `cache_mib` plus one image's pair, 1 GiB + 8 MiB here. The float64 normal equations of the item being fitted, and one image's segment activations, come on top of that. Only the stage-0 body and the stage-1 entry run truncated full forwards. When all 23 groups are pruned, the original model's share is 1.98 full encoder passes per image. Truncated full forwards for every item would take 12.2. The pruned model's share is the same or less, in proportion to its MACs. These figures are MAC counts. `cache_mib=0` turns the cache off and gives the same fits. Accumulating `z z^T` adds `D^2 P` float64 MACs per image and item, where `D` is the number of kept inputs and `P` the number of sampled positions. The largest item is the stage-4 entry at half width: `D = 3072` and `P = 256`, about 2.4 GMAC per image.
* `fit_linear_replacements(pruned, original, data)` fits only the `LinearUnit`s.

`mean_shift(pruned, original, data, n)` is the lightest recovery (recipe key `recovery.mean_shift`, default off; run on `calib_images.mean` = 128 images, before any refit or BN step). Slicing a group removes each dropped channel's input to the consumer conv, including its mean, and L0's GELU activations have large positive means, so a plain cut shifts every downstream feature: at 15% uniform hidden pruning the held-out embedding cosine to the baseline was 0.23. For every pruned hidden group and LiteMLA it averages the original model's consumer input per channel and folds `sum_k W[:, dropped, k] @ mean[dropped]` into the consumer's bias or its BatchNorm's `running_mean`. No weight matrix, variance or shape changes, so speed is unchanged; the same cut then reached cosine 0.96. Removed units get no correction (a units-only recipe with `mean_shift` is refused).

`recalibrate_bn(model, data, n, batch_size=4)` re-estimates the encoder BatchNorm statistics. It resets them, sets `momentum=None` (cumulative average), puts only the BN layers in train mode and runs `no_grad` forwards. Afterwards it restores the momenta and returns the model in eval mode. Only BN buffers change (tested). The fewer-norm blocks (stage-3 bodies and the stage-4 local MBConvs) and LiteMLA have a BatchNorm only on their last conv. The variance is the mean of per-batch variances, so larger batches capture more of the spread between images.

## Build recipes (`build.py`)

```sh
python -m models.efficientvit_sam_l0.pruned.build --name NAME --config CONFIG.json \
    [--coco-root DIR] [--out-root runs/pruning/models] \
    [--scores-dir runs/pruning/scores] [--threads 6] [--recompute-scores] [--quiet]
```

`--config` takes a JSON file, or inline JSON that starts with `{`. The build sets the CPU threads with `build.configure_threads(threads)` (`torch.set_num_threads`, as the benchmark's `--threads` does) and runs these steps in order:

1. Load the baseline.
2. Compute or reuse the importance scores. These are always computed on the unpruned baseline and cached under `--scores-dir` as `<sha16>-<kind>-<criterion>[-calib<n>][-b<boxes>][-bn<k>][-rel]-<digest>-v2.json`, so sweeps share them. The readable parts are for people. The 12-hex digest of `score_identity` is the key. It covers the baseline hash, the criterion and the exact data: the ordered image ids and file SHA-256s (`CalibrationSet.fingerprint`), plus, for box-based criteria (Taylor, unit ablation), the annotation file's SHA-256 and `max_boxes`. Unit ablation with `bn_images` adds its BN images and batch size, and Taylor criteria add `taylor_loss`. A changed manifest or annotation file therefore gets a new file. A cached file whose stored identity does not match its name raises `ValueError`, and `--recompute-scores` overwrites it.
3. Remove or replace units.
4. Prune heads.
5. Allocate and prune hidden widths. `target_gmac` counts the units and heads already removed. If the recipe leaves the model structurally unpruned (no unit removed, every scoped group at full width), the build stops with `ValueError` unless `allow_unpruned` is true. This guards against a scope that matches nothing useful. BN recalibration alone moves the unpruned baseline (held-out NMSE 0.007 to 0.014 in the review), so a silent "pruned" model would be neither baseline nor pruned.
6. Run the least-squares refit.
7. Recalibrate the BatchNorms. The held-out NMSE just before this step is recorded as `diagnostic.embedding_nmse_before_bn`.
8. Compute the held-out diagnostic and the analytic size (parameters and `mac_costs` GMACs).
9. Save the model.

The model directory is assembled as `OUT_ROOT/.NAME.building`, reloaded with `load_pruned_model` and compared on one held-out image, then renamed to `OUT_ROOT/NAME/`. An existing `NAME` is refused.

| Key | Default | Meaning |
| --- | --- | --- |
| `remove` | `null` | `{"units": [paths]}`, or `{"count": k, "score": "block_influence"|"ablation", "metric": "nmse"|"task"|"task_delta", "cost": null|"mac", "scope": "all", "bn_images": 0}`. `cost: "mac"` ranks by score per MAC (negative scores by score times MAC). `metric` other than `nmse` needs `score: "ablation"`. With `bn_images`, unit ablation recalibrates each ablated copy on the first `bn_images` calib images, in batches of `recovery.bn_batch`. |
| `hidden` | `null` | `{"mode": "uniform"|"global", "keep": 0.5 | "target_gmac": x, "scope": "all", "criterion": "act_norm"|"act_centered"|"taylor"|"taylor_centered"|"l1", "max_prune": 0.75, "round_to": 16, "min_width": 16, "measure": "macs"|"channels", "normalize": "mean"|"sum"|"none", "cost_power": 1.0}`. `uniform` needs `keep`; `global` needs exactly one of `keep` (fraction of scoped MACs, or of channels) and `target_gmac` (encoder GMAC). An omitted `criterion` resolves to `act_centered` when `recovery.refit` or `recovery.bn` is on, else to `act_norm`; `resolved_config` in `build.json` records the choice. `normalize` and `cost_power` apply to `global` (see Allocation). |
| `heads` | `null` | `{"keep": 0.5, "scope": "all"|[paths], "criterion": "taylor"|"ablation"}` |
| `recovery` | see right | `{"refit": true, "bn": true, "mean_shift": false, "linear_replace": false, "ridge": [1e-4, 1e-3, 1e-2, 1e-1, 1], "ridge_mode": "mean"|"standardized", "check_every": 4, "keep_if_worse": true, "schedule": "group"|"stage", "cache_mib": 1024, "max_positions": 2048, "bn_batch": 4}`. With `linear_replace`, the removed units become `LinearUnit`s, and they are fitted even when `refit` is false. |
| `calib_images` | `{"scores": 256, "refit": 128, "bn": 512, "ablation": 64, "heldout": 32, "mean": 128}` | First-N calib images per step. Ablation scores use `ablation`. The diagnostic uses the first `heldout` held-out images. |
| `max_boxes`, `seed` | `4`, `0` | Boxes per image for the task loss, and the refit position sampling seed |
| `taylor_loss` | `"task"` | `"task"` or `"relative"`, the objective of every Taylor score (see Importance scores) |
| `allow_unpruned` | `false` | Allow a recipe that leaves the model structurally unpruned, for a recovery-only control |

Example: halve the four stage-4 local MBConvs, drop two units by block influence, and recover.

```json
{"remove": {"count": 2, "score": "block_influence"},
 "hidden": {"mode": "uniform", "keep": 0.5, "scope": "stage4_local", "criterion": "act_centered"},
 "recovery": {"refit": true, "bn": true}}
```

`build.json` extends the surgery sidecar (`format`, `model`, `sha256`, `parameters`, `meta`) with `reload_check` and `wall_s`, the per-step wall time in seconds. Its `meta` holds the following:

* the given and resolved config;
* the baseline sha256;
* the calibration identity (manifest and annotation hashes, image-list hash, image counts);
* the score files used, their identity digests, and whether each was cached;
* the allocation (widths per group as `[kept, original]`, global-allocation info with `floor_groups`);
* the refit report (chosen ridge, in-sample and held-out relative errors, where the intercept went);
* the BN recalibration info;
* a spec summary with total and image-encoder parameters and analytic encoder GMACs, for the pruned model and the baseline;
* the held-out diagnostic (normalized embedding MSE and cosine against the baseline, and the task loss of both, on `heldout` images), with the NMSE before BN recalibration;
* the compute settings, the git HEAD and the torch version.

The held-out diagnostic is an embedding-level check on train2017 images. Accuracy claims come from the COCO benchmark below.

## Evaluation (`sam_pruning_evaluate.py`, `run_design.py`, `sweep.py`)

Pruned models are scored with the shared box-prompted COCO val2017 benchmark in [`../evaluation/`](../evaluation/README.md). It uses the same splits (`legacy100`, `fixed1000`, `full-held-out`), dataset checks, scorer (`sam_coco_evaluate.score_segmenter`) and report format. The pruned numbers are therefore directly comparable with `evaluation.sam_coco_evaluate run` and with the INT8 reference there. `sam_pruning_evaluate.py` adds three things that the benchmark CLI does not do for unregistered checkpoints.

* It loads `model.pt` files directly. `--model` can be repeated, and each model is named after its directory.
* It can reuse a saved baseline score with `--reference QUALITY_JSON`, instead of scoring the baseline again with `--baseline`. Any report with a `baseline` entry works, including one from `evaluation.sam_coco_evaluate run`. Its split, manifest and annotation hashes must match.
* It adds a paired comparison with the baseline to each model's `comparison` field. For each size group, this records the mean per-instance IoU difference in points and its 95% normal-approximation confidence interval.

`run_design.py` builds each recovery row and scores it into `runs/pruning/eval/<design>--<row>--<split>/quality.json`. It scores the baseline once per split into `runs/pruning/eval/baseline--<split>/`. `sweep.py` reads those reports. Its stopping limit is the baseline's measured all-instance mIoU on the split minus `--max-drop` (2 points by default), unless `--limit` is given. Build calibration uses train2017 images and the benchmark uses val2017 images, so the two sets never overlap.

`greedy_units.py` ranks units by embedding error per unit of cost. The cost defaults to each unit's analytic GMACs. Pass `--parts` to use a measured per-unit latency profile instead. This repository has no profiler that writes one.

## Tests

The [dataset tests](../../../tests/test_datasets.py) cover calibration integrity and split selection. The [variant tests](../../../tests/test_variants.py) check that compiled SAM programs match the pruned checkpoint. See the [fine-tuning guide](../finetuning/README.md) for the optional train, export and validation test.

### Additional manual checks

When changing pruning surgery, check the following.

* The architecture equals upstream and the checkpoint keys and shapes.
* Group counts are correct.
* Keep-all slicing of every hidden group and LiteMLA is bit-exact on the encoder output.
* Pruning hidden channels or heads equals zeroing them, both per block and on the encoder. This covers both the linear and the quadratic attention paths.
* Removing units equals skipping them.
* Index lists compose correctly.
* A mixed spec survives an exact save and load round trip.
* The `pruned` variant segments the bus fixture through the predictor.

When changing recovery, use the weights and one to four COCO images to check the following.

* Preprocessing equals the predictor's, and the low-res target aligns with `postprocess_masks`.
* Missing and mismatched images raise.
* Allocation obeys rounding, `max_prune` and the minimum width, and hits its target within one block. The `normalize`/`cost_power` options and the floor report behave as documented, negative unit scores rank correctly with costs, and empty scopes raise.
* The analytic MACs equal fvcore's.
* The hooks give one score per channel, head and unit. Ablation scores equal direct pruning.
* `taylor` and `taylor_centered` equal a direct gradient computation, a boxless image still counts for the other criteria, and `relative` Taylor on one box equals the task Taylor divided by the loss.
* The score cache keys on the data: a changed manifest computes new scores, and a file whose content does not match its name raises.
* The build refuses a scope that selects nothing and a recipe that prunes nothing.
* The refit reduces the consumer output error, both on the fit images and on an unseen one.
* A keep-all refit recovers the original weights.
* Ridge selection keeps better current weights.
* Intercept folding is exact.
* BN recalibration changes only BN buffers.
* A `LinearUnit` replacement beats plain removal and survives save and load.
* The build CLI runs end to end on a tiny recipe.
