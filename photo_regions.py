"""Propose separate parts of a plate and verify them with the food classifier."""

import numpy as np
from PIL import Image
from scipy import ndimage


def bowl_boxes(rgb):
    """Look for circular serving-vessel rims via radial edge voting."""
    h, w = rgb.shape[:2]
    gray = ndimage.gaussian_filter(rgb.mean(axis=2), 1.0)
    gy, gx = np.gradient(gray)
    angles = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    candidates = []
    for fraction in (0.13, 0.21, 0.31):
        radius = max(4, round(min(h, w) * fraction))
        votes = np.zeros((h, w))
        for angle in angles:
            dx, dy = np.cos(angle), np.sin(angle)
            edge = abs(dx * gx + dy * gy)
            votes += np.roll(
                edge, (-round(radius * dy), -round(radius * dx)), axis=(0, 1)
            )
        votes[:radius] = votes[-radius:] = 0
        votes[:, :radius] = votes[:, -radius:] = 0
        for _ in range(2):
            cy, cx = np.unravel_index(votes.argmax(), votes.shape)
            strength = votes[cy, cx] / len(angles)
            if strength < 0.025:
                break
            candidates.append(
                (
                    strength,
                    (
                        (cx - radius) / w,
                        (cy - radius) / h,
                        (cx + radius) / w,
                        (cy + radius) / h,
                    ),
                )
            )
            votes[
                max(0, cy - radius) : cy + radius + 1,
                max(0, cx - radius) : cx + radius + 1,
            ] = 0
    chosen = []
    for _, box in sorted(candidates, reverse=True):
        if all(separate(box, old) for old in chosen):
            chosen.append(box)
    return chosen[:3]


def proposals(image):
    thumb = image.copy()
    thumb.thumbnail((160, 160), Image.Resampling.BILINEAR)
    rgb = np.asarray(thumb, dtype=float) / 255
    h, w = rgb.shape[:2]
    if min(h, w) < 20:
        return []
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(rgb - background, axis=2)
    mask = distance > max(0.18, np.percentile(distance, 40))
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    labels, _ = ndimage.label(ndimage.binary_fill_holes(mask))
    boxes = []
    for ys, xs in ndimage.find_objects(labels):
        area = (ys.stop - ys.start) * (xs.stop - xs.start) / (w * h)
        if (
            0.06 <= area <= 0.65
            and min((ys.stop - ys.start) / h, (xs.stop - xs.start) / w) > 0.16
        ):
            boxes.append(
                (
                    max(0, xs.start / w - 0.025),
                    max(0, ys.start / h - 0.025),
                    min(1, xs.stop / w + 0.025),
                    min(1, ys.stop / h + 0.025),
                )
            )
    boxes = sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:6]
    # Two-way partitions also cover adjacent foods with no visible plate between them.
    return (
        bowl_boxes(rgb)
        + boxes
        + (
            [(0, 0, 0.5, 1), (0.5, 0, 1, 1)]
            if w >= h
            else [(0, 0, 1, 0.5), (0, 0.5, 1, 1)]
        )
    )


def separate(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    smaller = min((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return intersection <= 0.12 * smaller
