# From a photo to a Friend or Enemy label

[Play in the README](../../README.md#demo-video) · [Chapter player](https://arpan01574.github.io/SkyWarden/) · [Offline player](../assets/demo/index.html) · [Transcript](#transcript)

The 1:48 recording follows one local session with YOLOv8m and SAM ViT-B. The app processes each upload. The edit shortens model waits and adds a highlighted pointer, close-ups, AI narration, music and English captions.

## Follow the recording

Start the [local app](../../README.md#quick-start) or open [Streamlit](https://skywarden.streamlit.app/). Use the three files in the [results table](#recorded-results) in order. Select a time below to open the player at that chapter, then press **Play**.

| Time | Chapter | What to try |
| --- | --- | --- |
| [0:00](https://arpan01574.github.io/SkyWarden/#t=0) | Friend or Enemy? | Watch the red overlay appear on the second sample. |
| [0:03](https://arpan01574.github.io/SkyWarden/#t=3) | Upload a photo | Choose **Upload** and select [be200.jpg](../../samples/be200.jpg). YOLO draws the box while SAM prepares the mask. |
| [0:10](https://arpan01574.github.io/SkyWarden/#t=10) | Read the Friend label | Match the first numbered box with the score in **Aircraft classification**. |
| [0:19](https://arpan01574.github.io/SkyWarden/#t=19) | Compare the outline | Switch between **Original**, **Compare** and **Mask**. Look at the sky above the wing. |
| [0:32](https://arpan01574.github.io/SkyWarden/#t=32) | Measure coverage | Expand **Explore mask coverage**. Compare the white area with the pixel count and percentage. |
| [0:42](https://arpan01574.github.io/SkyWarden/#t=42) | Export PNG and CSV | Expand **Box coordinates**. Save the segmented image, mask and boxes. Use the [check below](#verify-the-pixel-count) to compare the files. |
| [0:51](https://arpan01574.github.io/SkyWarden/#t=51) | See the Enemy alert | Remove the first photo and upload [us2.jpg](../../samples/us2.jpg). Look for the U2 prediction and red banner. |
| [1:04](https://arpan01574.github.io/SkyWarden/#t=64) | Check the label rules | Expand **How to read the scores**. The [class list](dataset.md#friend-and-enemy-categories) controls the label. It cannot establish the operator or intent. |
| [1:12](https://arpan01574.github.io/SkyWarden/#t=72) | Filter by score | Raise **Minimum score** to 95%. No detection remains. Restore 25% to recover the same mask. |
| [1:21](https://arpan01574.github.io/SkyWarden/#t=81) | Compare both labels | Remove the upload and choose [paired.png](../../samples/paired.png). At 80% only the U2 box remains. At 25% both return. |
| [1:38](https://arpan01574.github.io/SkyWarden/#t=98) | Inspect both masks | Open the coverage table and match IDs 1 and 2 with their mask areas. Clear the upload to reset the view. |

## Recorded results

These are outputs from the bundled detector at a 25% cutoff. The examples have no verified type labels or reference masks. The names of the files play no part in the predictions.

| Input | Prediction and lookup | Selected pixels | Downloads |
| --- | --- | ---: | --- |
| [be200.jpg](../../samples/be200.jpg) | An72 · 89.5% · Friend | 31,483 | [Overlay](../assets/exports/skywarden.png) · [Mask](../assets/exports/skywarden-mask.png) · [CSV](../assets/exports/skywarden.csv) |
| [us2.jpg](../../samples/us2.jpg) | U2 · 86.7% · Enemy | 30,907 | [Overlay](../assets/exports/enemy/skywarden.png) · [Mask](../assets/exports/enemy/skywarden-mask.png) · [CSV](../assets/exports/enemy/skywarden.csv) |
| [paired.png](../../samples/paired.png) | U2 · 97.8% · Enemy and F16 · 64.5% · Friend | 19,392 + 40,079 | [Overlay](../assets/exports/paired/skywarden.png) · [Mask](../assets/exports/paired/skywarden-mask.png) · [CSV](../assets/exports/paired/skywarden.csv) |

### Why the same photo gets a different score

The last upload combines [us2.jpg](../../samples/us2.jpg) and [f16.jpg](../../samples/f16.jpg) into one test sheet. The detector processes the whole sheet, so the image dimensions, scale and surrounding pixels differ from a single-photo upload. The two aircraft were photographed separately.

[![The combined sheet with a red U2 box, green F16 box and both counts in the alert](../assets/screenshots/paired.png)](../assets/screenshots/paired.png)

The two masks occupy **59,471 of 394,580 pixels**, or **15.1%** of the sheet. The [left silhouette](../assets/exports/paired/skywarden-mask.png) has gaps. A high score for the aircraft type gives no guarantee that the mask follows its shape.

## Read the side view

In the [export](../assets/exports/skywarden.csv), `score = 0.89514` rounds to the displayed **89.5%**. The filename plays no part in the model’s prediction. See [what the original files contain](dataset.md#source-and-label-provenance).

Open **Box coordinates** on the [side view](../../samples/be200.jpg). The [overlay](../assets/exports/skywarden.png) shows one detection. Its [CSV row](../assets/exports/skywarden.csv) gives the top-left corner as (1, 54) and the bottom-right corner as (511, 228).

| Measurement | Calculation | Share of the frame |
| --- | --- | ---: |
| Prepared photo | 513 × 345 = 176,985 pixels | 100% |
| Detection rectangle | (511 − 1) × (228 − 54) = 88,740 pixels | 50.1% |
| SAM mask | 31,483 white pixels in the exported PNG | 17.8% |

For this one detection, `mask_pixels` matches the white pixel count in the PNG. With multiple overlapping aircraft, individual mask areas may add up to more than the union. Neither percentage measures model accuracy.

[![Pixel count and coverage for the side view](../assets/screenshots/coverage.png)](../assets/screenshots/coverage.png)

See [export formats](../architecture/pipeline.md#reading-the-exports) for the coordinate system and how to interpret the SAM quality column.

## Verify the pixel count

Run this Python snippet from the project root with Pillow installed. It reads the [binary mask](../assets/exports/skywarden-mask.png) and the CSV saved from the app. No model weights are needed.

```python
import csv
from pathlib import Path

from PIL import Image

exports = Path("docs/assets/exports")
with (exports / "skywarden.csv").open(encoding="utf-8", newline="") as stream:
    (detection,) = csv.DictReader(stream)

with Image.open(exports / "skywarden-mask.png") as mask:
    pixels = mask.histogram()[255]
    assert pixels == int(detection["mask_pixels"])
    print(f"{pixels:,} pixels cover {pixels / (mask.width * mask.height):.1%} of the frame")
```

The example prints `31,483 pixels cover 17.8% of the frame`. The single-row check applies to this photo. For overlapping detections, count white pixels in the combined mask to measure total coverage.

## Transcript

The timestamps link to the start of each spoken line, rounded down to the nearest second.

**[0:00](https://arpan01574.github.io/SkyWarden/#t=0)**  What makes SkyWarden flag a photo in red?

**[0:03](https://arpan01574.github.io/SkyWarden/#t=3)**  Let’s start with this side view.

**[0:06](https://arpan01574.github.io/SkyWarden/#t=6)**  As soon as I upload it, YOLO draws a box.

**[0:10](https://arpan01574.github.io/SkyWarden/#t=10)**  It predicts An72 with a score of 89.5%.

**[0:15](https://arpan01574.github.io/SkyWarden/#t=15)**  That type maps to Friend, so the outline turns green.

**[0:19](https://arpan01574.github.io/SkyWarden/#t=19)**  Look at the original. See the sky above the wing?

**[0:23](https://arpan01574.github.io/SkyWarden/#t=23)**  The box includes that sky. Segment Anything traces the plane.

**[0:28](https://arpan01574.github.io/SkyWarden/#t=28)**  Switch to Mask. Only the white pixels count.

**[0:32](https://arpan01574.github.io/SkyWarden/#t=32)**  Let’s open the coverage panel.

**[0:35](https://arpan01574.github.io/SkyWarden/#t=35)**  That’s 31,483 pixels,

**[0:39](https://arpan01574.github.io/SkyWarden/#t=39)**  or 17.8% of the frame.

**[0:42](https://arpan01574.github.io/SkyWarden/#t=42)**  The CSV links that count to the box coordinates.

**[0:46](https://arpan01574.github.io/SkyWarden/#t=46)**  I’ll save the overlay, the mask and the spreadsheet.

**[0:51](https://arpan01574.github.io/SkyWarden/#t=51)**  Now watch the alert when I change photos.

**[0:54](https://arpan01574.github.io/SkyWarden/#t=54)**  This time, YOLO predicts U2 at 86.7%.

**[1:00](https://arpan01574.github.io/SkyWarden/#t=60)**  U2 maps to Enemy. That’s why the banner turns red.

**[1:04](https://arpan01574.github.io/SkyWarden/#t=64)**  These labels come from a fixed list of 77 types.

**[1:08](https://arpan01574.github.io/SkyWarden/#t=68)**  They can’t tell us who operates the aircraft.

**[1:12](https://arpan01574.github.io/SkyWarden/#t=72)**  Raise the cutoff to 95%. The alert and downloads disappear.

**[1:17](https://arpan01574.github.io/SkyWarden/#t=77)**  Lower it, and the same mask comes back.

**[1:21](https://arpan01574.github.io/SkyWarden/#t=81)**  Here’s a test sheet with two photos side by side.

**[1:25](https://arpan01574.github.io/SkyWarden/#t=85)**  One Enemy, one Friend. The red warning takes priority.

**[1:30](https://arpan01574.github.io/SkyWarden/#t=90)**  At 80%, only the higher score clears the cutoff.

**[1:34](https://arpan01574.github.io/SkyWarden/#t=94)**  Back at 25%, both aircraft return.

**[1:38](https://arpan01574.github.io/SkyWarden/#t=98)**  Open the table to check each label against its mask.

**[1:42](https://arpan01574.github.io/SkyWarden/#t=102)**  Clear the upload, and you’re ready for the next photo.
