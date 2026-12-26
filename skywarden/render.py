"""Draw and export the same filtered detections shown in the UI."""

import csv
from io import BytesIO, StringIO

from PIL import ImageDraw, ImageFont


def annotate(image, boxes):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    scale = max(1, max(image.size) // 480)
    font = ImageFont.load_default(size=max(12, round(max(image.size) / 37)))
    ink, accent = "#07253C", "#53FFE1"
    for num, box in reversed(list(enumerate(boxes, 1))):
        left, top, right, bottom = box.xyxy
        rect = (left, top, right, bottom)
        draw.rectangle(rect, outline=ink, width=scale * 3)
        if min(right - left, bottom - top) > scale * 2:
            draw.rectangle(
                (left + scale, top + scale, right - scale, bottom - scale),
                outline=accent,
                width=scale,
            )
        text = f"{num}   {box.label}   {box.score:.1%}"
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
        pad = 3 * scale
        width, height = x1 - x0 + pad * 2, y1 - y0 + pad * 2
        x = max(0, min(left, image.width - width))
        y = top - height if top >= height else max(0, min(top, image.height - height))
        draw.rounded_rectangle((x, y, x + width, y + height), radius=scale * 2, fill=ink)
        draw.text((x + pad - x0, y + pad - y0), text, fill=accent, font=font)
    return canvas


def export_csv(boxes, image_size, segments=None):
    stream = StringIO()
    writer = csv.writer(stream)
    fields = ["id", "type", "score", "left", "top", "right", "bottom", "width_px", "height_px"]
    if segments is not None:
        fields += ["sam_predicted_iou", "mask_pixels"]
    writer.writerow(fields)
    for n, box in enumerate(boxes, 1):
        values = [n, box.label, round(box.score, 6), *box.xyxy, *image_size]
        if segments is not None:
            segment = segments[n - 1]
            values += [round(segment.predicted_iou, 6), segment.pixels]
        writer.writerow(values)
    return stream.getvalue()


def export_png(image):
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()
