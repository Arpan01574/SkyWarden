# How a photo becomes a mask

[Project overview](../../README.md) · [Data preparation](../guides/dataset.md) · [Deployment](../operations/deployment.md)

## One coordinate system

SkyWarden uses the same oriented RGB image for the detector, mask prompts, exports and pixel statistics. The browser may scale a preview to fit the screen. Use the dimensions printed below the photo for measurements.

| Stage | Implementation | Contract |
|---|---|---|
| Decode | [detector.py](../../core/detector.py) | Check the payload and dimensions, apply EXIF orientation, scale 16-bit grayscale, convert to RGB and limit the long edge to 2,048 pixels. |
| Detect | [weights.py](../../core/weights.py) · [detector.py](../../core/detector.py) | Check the detection task and ordered labels. YOLO returns a type, score and pixel bounds per detection. Discard degenerate boxes and sort by score. |
| Classify allegiance | [common.py](../../data/common.py) · [detector.py](../../core/detector.py) | Map each predicted aircraft type to **Friend** (42 types), **Enemy** (35 types) or **Unknown**. `FA18` normalizes to `F18`. |
| Segment | [segmentation.py](../../core/segmentation.py) | Set the RGB image once on a fresh `SamPredictor`. Pass each box as `[left, top, right, bottom]` in pixels. Request a single mask per prompt. |
| Filter | [workspace.py](../../interface/workspace.py) | Apply the same minimum score to each detection, its allegiance alert/counts and its corresponding mask. Because detections are sorted by score, each visible box retains its matching mask. |
| Measure and export | [render.py](../../core/render.py) · [workspace.py](../../interface/workspace.py) | Tint visible masks and draw labeled boxes by allegiance (green = Friend, red = Enemy with priority over overlaps, slate = Unknown), show status alerts and export per-object measurements. |

The [SAM predictor](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/predictor.py) takes the detection rectangle as a prompt. It receives no Friend or Enemy label. The renderer applies color after segmentation.

## How the alert changes

YOLO predicts one of [77 types](../guides/dataset.md#aircraft-class-ids). A [fixed lookup](../guides/dataset.md#friend-and-enemy-categories) assigns a display category to each type. The alert summarizes **only boxes at or above the current score**.

| Visible detections | Result |
| --- | --- |
| At least one Enemy | The red warning lists the counts for every category present, including any Friend boxes. |
| Unknown and no Enemy | The app displays an unclassified warning. Unknown is a fallback for unmapped names. All 77 shipped labels have a category. |
| Friend only | The green banner summarizes the visible Friend boxes. |
| None | The app explains whether the slider hid all boxes or the detector returned none at 25%. It hides the exports. |

The panel shows up to five score bars. Counts, the overlay, the coverage table and the CSV include every visible detection. Raising the cutoff removes lower-scoring rows and their masks together. See the [two-photo example](../guides/walkthrough.md#recorded-results) for the change from two visible detections to one.

## CPU memory use

On CPU, [global attention](../../core/sam_cpu.py) processes one head at a time. Each head still attends to all image tokens using the checkpoint's projections and relative positions. SAM's windowed blocks and CUDA path use the original implementation. The [regression test](../../tests/test_segmentation.py) compares the CPU output with SAM's attention on the same input and weights.

## Why a mask may be unavailable

With no visible box there is no prompt. If the SAM checkpoint cannot load, a mask has the wrong dimensions or a prompt produces an empty mask, the app withholds segmented output for that photo. A labeled box preview and a detection-only CSV remain available for diagnosis. A rectangle never substitutes for a mask.

## Reading the exports

| File | Contents |
|---|---|
| [`skywarden.png`](../assets/exports/skywarden.png) | Oriented RGB image with visible outlines tinted and numbered boxes colored by allegiance (green = Friend, red = Enemy, slate = Unknown). |
| [`skywarden-mask.png`](../assets/exports/skywarden-mask.png) | Single-channel PNG. White (255) marks the union of the selected masks and black (0) marks the background. |
| [`skywarden.csv`](../assets/exports/skywarden.csv) | One row per visible box in display order. Coordinates use the top-left origin. `width_px` and `height_px` describe the image. |
| `skywarden-boxes.png` | Diagnostic preview available when SAM cannot finish. |

The CSV always includes `id`, `type`, `allegiance`, `score`, `left`, `top`, `right`, `bottom`, `width_px` and `height_px`. When SAM completes, the last two fields are `sam_predicted_iou` and `mask_pixels`. The [single Enemy](../assets/exports/enemy/skywarden.csv) and [mixed](../assets/exports/paired/skywarden.csv) downloads use the same schema.

- `score` is the YOLO detection score. The app displays it as a percentage.
- `sam_predicted_iou` is SAM’s raw estimate of mask overlap. It can exceed 1. Measuring overlap requires a reference mask.
- `mask_pixels` counts the selected pixels for this detection, including any shared with other detections.

**Frame coverage** divides the count of white pixels in the exported mask by the image area. Two overlapping masks can each include the same pixel. The combined area counts that pixel once, so summing the per-object column can overestimate coverage.

## Session boundaries

The [session module](../../interface/session.py) and detector cache each model separately by checkpoint path and file metadata. A lock protects each shared model during inference. The SAM predictor and its image embedding belong to a single call.

The uploader starts empty. Each session retains predictions for one photo at a time. Replacing or removing the upload clears the previous prediction and masks before validation. A replacement can send an empty value while the next file is still uploading. The widget keeps the same key so that file reaches the current session. Changing the view or minimum score reuses the current results.

A new photo runs YOLO at the 25% floor. Once a box is visible, SAM encodes the photo once and processes each candidate box in order. Moving the slider can then reveal cached masks without repeating inference.

## Training and evidence

The [converters](../../data/) publish a new dataset only after all three splits and the manifest are complete. The separate [proposal tool](../../data/proposals.py) uses [automatic mask generation](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/automatic_mask_generator.py) on unlabeled training images. A person must inspect these candidates and assign classes before training.

The bundled detector records Ultralytics 8.3.73, a starting file named `best10.pt`, 20 epochs, 20 frozen layers, 640-pixel inputs and a batch size of 16. The original starting checkpoint and partition are unavailable. The [current training commands](../guides/dataset.md#training-commands) start new experiments. The [stored metrics](../../README.md#validation-results) describe the historical run.
