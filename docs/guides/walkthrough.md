# From a detection to a mask

[Play on GitHub](../../README.md#demo-video) · [Web player](https://arpan01574.github.io/SkyWarden/) · [Offline chapters](../assets/demo/index.html)

The 95-second recording follows two photos through the local app. To repeat the steps, [start SkyWarden](../../README.md#2-quick-start). The recording shortens processing waits. Drag the GitHub player’s timeline to seek. In the local player, use **−10 s**, **+10 s** or the chapter list for smaller jumps.

## Follow the recording

| Time | Action | What to check |
| --- | --- | --- |
| 0:00 | Open **Banking turn**, then **Original** and **Compare**. | The model suggests F16 at 39.3% in this run. The teal overlay shows the mask produced from the box. |
| 0:20 | Move **Minimum score** from 25% to 50% and back. | The prediction falls below the higher cutoff. The underlying photo stays the same. |
| 0:32 | Choose **Mask**. | White marks the selected area. Black marks the remaining pixels. |
| 0:39 | Choose **Upload photo** and select [be200.jpg](../../samples/be200.jpg). | YOLO suggests An72. The difference between the filename and prediction is a reason to inspect the image. |
| 0:52 | Expand **Box coordinates** and download the PNG and CSV. | Match the numbered box to its CSV row. Bounds use pixels in the oriented image. |
| 1:06 | Open **Explore mask coverage**. | Compare the white area in the PNG with the selected pixel count. |
| 1:18 | Open **How to read the scores**. | The saved precision and recall describe the historical detector run. Use **Compare** to return to the current photo. |

[![Banking turn with the YOLO box and SAM mask](../assets/screenshots/explorer.png)](../assets/screenshots/explorer.png)

## Read the side view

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

**0:01**  What makes a detection box disappear, even when the photo stays exactly the same?

**0:06**  In SkyWarden, start with the banking turn. Switch to Original, then Compare.

**0:11**  YOLO predicts an F-16 at 39.3%. That box guides Segment Anything. The teal overlay shows its mask.

**0:20**  Now raise the minimum score to 50%. The box disappears.

**0:24**  The aircraft is still there. We’ve only filtered out a lower score. Slide back to 25% and the box returns.

**0:32**  Choose Mask to see the outline on its own. White marks the selected pixels. Black shows the background.

**0:39**  Let’s try another photo. I’ll upload this side view from the samples folder.

**0:44**  YOLO locates the aircraft. SAM uses the box to trace the wings and the tail. The model suggests an An-72.

**0:52**  Open Box coordinates. These four numbers tell SAM where to look in the displayed image.

**0:58**  Download the mask as a PNG. The CSV includes each box, its score, and the number of pixels in its mask.

**1:06**  How much of the photo does the aircraft fill? Open Explore mask coverage to find out.

**1:11**  Coverage counts the white pixels once, even if two masks overlap. The table breaks down each detection.

**1:18**  For the detector’s saved validation results, open How to read the scores. Precision was about 81%. Recall was 68%.

**1:28**  To review a prediction, go back to Compare. Check the outline against the original photo.
