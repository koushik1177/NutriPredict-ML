"""Offline inference and exact catalogue reconciliation for reviewed meal photos."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import json
from photo_regions import proposals, separate
from threading import Lock
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scoring import score_breakdown
from model import catalogue, COLS, foods, nutrients, analyze_row, _compute_health_score

WEIGHTS = Path(__file__).with_name("photo_model") / "food_v1.tflite"
MODEL_NAME = "Google AIY Food V1"
# Review thresholds, not a calibrated accuracy estimate.
MIN_SCORE = 0.55
MIN_MARGIN = 0.12
LOCK = Lock()


def decode_image(data):
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Choose a JPEG, PNG or WebP image.")
            if im.width * im.height > 20_000_000:
                raise ValueError("Choose an image of 20 megapixels or less.")
            if getattr(im, "is_animated", False):
                raise ValueError("Choose a still image.")
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(
            "The image could not be decoded. Choose a valid JPEG, PNG or WebP."
        ) from exc


def native_forward(weights, classes):
    from importlib import import_module

    for module in (
        "ai_edge_litert.interpreter",
        "tflite_runtime.interpreter",
        "tensorflow.lite.python.interpreter",
    ):
        try:
            interpreter = import_module(module).Interpreter
            model = interpreter(model_path=str(weights), num_threads=2)
            model.allocate_tensors()
            break
        except (ImportError, OSError, RuntimeError, ValueError):
            continue
    else:
        return None
    inp, out = model.get_input_details()[0], model.get_output_details()[0]
    if tuple(inp["shape"]) != (1, 192, 192, 3) or classes != out["shape"][-1]:
        raise ValueError("The bundled food classifier and labels are incompatible.")

    def forward(pixels):
        model.set_tensor(inp["index"], pixels[None, ...])
        model.invoke()
        scale, zero = out["quantization"]
        return (model.get_tensor(out["index"])[0].astype(float) - zero) * scale

    return forward


@lru_cache(maxsize=1)
def load_classifier():
    from aiy_numpy import load_forward

    with ZipFile(WEIGHTS) as archive:
        labels = archive.read("probability-labels-en.txt").decode().splitlines()
    return native_forward(WEIGHTS, len(labels)) or load_forward(WEIGHTS), labels


def lookup_label(label):
    idx = catalogue.photo_match(label)
    return foods.name.iat[idx] if idx is not None else None


def photo_reference(label, uncertain):
    """Keep confident matches distinct from representative nutrition estimates."""
    if not label:
        return None, None
    reference = lookup_label(label)
    if reference and not uncertain:
        return reference, None
    if reference is None:
        idx = catalogue.photo_product(label)
        reference = foods.name.iat[idx] if idx is not None else None
    return None, reference


@lru_cache(maxsize=1)
def household_measures():
    return json.loads(Path(__file__).with_name("household_portions.json").read_text())


def classify(data, regions):
    image = decode_image(data)
    auto = not regions
    output = []

    from image_model import MODEL_PATH, predict

    custom = MODEL_PATH.is_file()
    whole = (0, 0, 1, 1)
    boxes = regions or [whole]
    if auto and not custom:
        boxes = [whole, *proposals(image)]
    for box in boxes:
        pixels = tuple(
            round(n * size) for n, size in zip(box, (image.width, image.height) * 2)
        )
        if pixels[2] <= pixels[0] or pixels[3] <= pixels[1]:
            raise ValueError("A selected dish region is empty.")
        crop = image.crop(pixels)
        ranked = []
        if custom:
            stream = BytesIO()
            crop.thumbnail((512, 512))
            crop.save(stream, format="PNG")
            result = predict(stream.getvalue())
            label, score = result["predictedFood"], result["confidence"]
            uncertain = score < MIN_SCORE
        else:
            with LOCK:
                forward, labels = load_classifier()
                pixels = np.asarray(
                    crop.resize((192, 192), Image.Resampling.BILINEAR), dtype=np.uint8
                )
                scores = forward(pixels)
                if box == whole or not auto:
                    # Average the whole dish, mirrored view, and a tighter central view.
                    w, h = crop.size
                    inset = crop.crop(
                        (
                            int(0.1 * w),
                            int(0.1 * h),
                            max(1, int(0.9 * w)),
                            max(1, int(0.9 * h)),
                        )
                    )
                    center = np.asarray(
                        inset.resize((192, 192), Image.Resampling.BILINEAR),
                        dtype=np.uint8,
                    )
                    scores = (
                        scores
                        + forward(np.ascontiguousarray(pixels[:, ::-1]))
                        + forward(center)
                    ) / 3
                # Request a second view for plausible but uncertain regional guesses.
                region_agreement = False
                if auto and box != whole and 0.20 <= scores.max() < MIN_SCORE:
                    mirrored = forward(np.ascontiguousarray(pixels[:, ::-1]))
                    region_agreement = (
                        scores.argmax() == mirrored.argmax() and mirrored.max() >= 0.20
                    )
                    scores = (scores + mirrored) / 2
            order = np.argsort(-scores, kind="stable")[:5]
            ranked = [labels[i] for i in order]
            first, second = order[:2]
            label, score = labels[first], float(scores[first])
            uncertain = score < MIN_SCORE or score - scores[second] < MIN_MARGIN
        if label == "__background__" or label.startswith("/"):
            label, uncertain = None, True
        match, estimate = photo_reference(label, uncertain)
        reference_name = match or estimate
        reference = (
            nutrients(foods.iloc[catalogue.exact(reference_name)])
            if reference_name
            else None
        )
        from build_dataset import key

        portion = (
            household_measures().get(key(reference_name)) if reference_name else None
        )
        choices = []
        if label and not reference_name:
            for candidate in dict.fromkeys(ranked[1:]):
                _, food = photo_reference(candidate, True)
                if food and all(c["food"] != food for c in choices):
                    choices.append({"label": candidate, "food": food})
        output.append(
            {
                "label": label,
                "confidence": round(score, 4),
                "topLabels": ranked,
                "choices": choices,
                "uncertain": bool(uncertain),
                "matchedFood": match,
                "estimateFood": estimate,
                "per100g": reference,
                "portion": portion,
                "region": box,
                "consistentRegion": bool(not custom and region_agreement),
            }
        )
    # Preserve the whole-photo prediction separately from its detected parts.
    scene = (
        {
            field: output[0][field]
            for field in ("label", "confidence", "topLabels", "uncertain")
        }
        if auto
        else None
    )
    if auto and len(output) > 1:
        candidates = sorted(output[1:], key=lambda d: -d["confidence"])
        accepted = []
        for d in candidates:
            if (
                d["label"]
                and (not d["uncertain"] or d["consistentRegion"])
                and all(
                    d["label"] != other["label"]
                    and separate(d["region"], other["region"])
                    for other in accepted
                )
            ):
                accepted.append(d)
        output = (
            accepted
            if len(accepted) >= 2 and any(not d["uncertain"] for d in accepted)
            else output[:1]
        )
    for detection in output:
        detection["automaticRegion"] = auto and len(output) > 1
    return {
        "model": "Custom supervised photo classifier" if custom else MODEL_NAME,
        "detections": output,
        "scenePrediction": scene,
        "predictedFood": (scene or output[0])["label"],
        "confidence": (scene or output[0])["confidence"],
    }


def analyze_portions(portions, goal):
    # A reviewed selection must identify an exact row, even when names contain commas.
    grouped = {}
    for item in portions:
        key = catalogue.exact(item.food)
        if key is None:
            raise ValueError(f'Choose a listed nutrition reference for "{item.food}".')
        grouped[key] = grouped.get(key, 0) + item.grams
    items, swaps = [], []
    for key, grams in grouped.items():
        analysis = analyze_row(foods.iloc[key], grams, goal)
        items.extend(analysis["foodItems"])
        swaps.extend(analysis["alternatives"])
    totals = {
        k: round(sum(i["nutrition"][k] for i in items), 1)
        for k in (*COLS, "sodium", "cholesterol")
        if all(k in i["nutrition"] for i in items)
    }
    return {
        "mealName": ", ".join(i["name"] for i in items),
        "mealDescription": "Reference nutrition for the listed foods and portions.",
        "foodItems": items,
        "alternatives": swaps,
        "scoreBreakdown": score_breakdown(totals)["rules"],
        "healthScore": _compute_health_score(totals),
        "totalNutrition": totals,
    }
