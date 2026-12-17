from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query
from fastapi.responses import JSONResponse
from model import normalize_query, partial_foods
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from typing import Annotated
import json
from model import (
    catalogue,
    stats,
    foods,
    match_food,
    analyze,
    alternatives,
    nutrients,
    evaluate,
    make_plan,
)

from enum import Enum
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html

app = FastAPI(title="NutriPredict ML service", docs_url=None, redoc_url=None)
from plan_pdf import router as pdf_router
app.include_router(pdf_router)
app.mount(
    "/doc-assets",
    StaticFiles(directory=Path(__file__).parent / "static" / "swagger"),
    name="doc-assets",
)


@app.get("/docs", include_in_schema=False)
def local_docs():
    """Serve the ML service reference with bundled Swagger UI assets."""
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="NutriPredict ML API",
        swagger_js_url="/doc-assets/swagger-ui-bundle.js",
        swagger_css_url="/doc-assets/swagger-ui.css",
        swagger_favicon_url="/doc-assets/favicon-32x32.png",
        swagger_ui_parameters={"validatorUrl": None},
    )


class Goal(str, Enum):
    balanced = "balanced"
    maintenance = "maintenance"
    general_health = "general_health"
    weight_loss = "weight_loss"
    weight_gain = "weight_gain"
    muscle_gain = "muscle_gain"


class AnalyzeRequest(BaseModel):
    food: str = Field(min_length=1, max_length=1024)
    grams: float = Field(default=100, gt=0, le=2000)
    goal: Goal = Goal.balanced


class MacroShares(BaseModel):
    protein: float = Field(gt=0, lt=100)
    carbs: float = Field(gt=0, lt=100)


class PlanRequest(BaseModel):
    macro_shares: MacroShares | None = None
    duration: int = Field(default=7, ge=1, le=14)
    goal: Goal = Goal.balanced
    exclusions: list[str] = Field(default_factory=list)
    target_calories: float = Field(default=2000, ge=1000, le=4000)


@app.get("/health")
def health():
    return {"status": "ok", "model": "scikit-learn KNN + KMeans", **stats}


@app.get("/foods")
def list_foods(
    q: str = Query("", max_length=1024),
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    if q.strip():
        if offset:
            raise HTTPException(422, "Use offset only when browsing the catalogue.")
        indices = catalogue.search(q, limit) or catalogue.search(
            normalize_query(q), limit
        )
        names = [foods.name.iat[i] for i in indices]
    else:
        names = foods.name.iloc[offset : offset + limit].tolist()
    return {"foods": names, "total": len(foods), "offset": offset, "limit": limit}


@app.get("/dataset-stats")
def dataset_stats():
    return stats


@app.post("/analyze")
def analyze_food(req: AnalyzeRequest):
    try:
        return analyze(req.food, req.grams, req.goal)
    except ValueError as e:
        return JSONResponse(
            status_code=404,
            content={"detail": str(e), "suggestions": partial_foods(req.food)},
        )


@app.post("/swaps")
def swaps(req: AnalyzeRequest):
    row = match_food(req.food)
    if row is None:
        raise HTTPException(status_code=404, detail="Unknown food")
    return {
        "originalFood": row["name"],
        "swaps": alternatives(row, req.goal, grams=req.grams),
    }


@app.get("/evaluation")
def evaluation():
    return evaluate()


@app.post("/plan")
def plan(req: PlanRequest):
    try:
        return make_plan(req.duration, req.goal, req.exclusions, req.target_calories,
                         req.macro_shares.model_dump() if req.macro_shares else None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class PhotoPortion(BaseModel):
    food: str = Field(min_length=1, max_length=1024)
    grams: float = Field(gt=0, le=2000, allow_inf_nan=False)


class PhotoMeal(BaseModel):
    items: list[PhotoPortion] = Field(min_length=1, max_length=12)
    goal: Goal = Goal.balanced


Coordinate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
RegionList = Annotated[
    list[tuple[Coordinate, Coordinate, Coordinate, Coordinate]], Field(max_length=12)
]


@app.get("/image-status")
def image_status(verify: bool = False):
    from image_model import MODEL_PATH
    from photo_recognition import WEIGHTS, MODEL_NAME

    if verify and not MODEL_PATH.is_file():
        from photo_recognition import load_classifier

        try:
            import numpy as np
            from photo_recognition import LOCK

            with LOCK:
                forward, labels = load_classifier()
                scores = forward(np.zeros((192, 192, 3), dtype=np.uint8))
                if len(scores) != len(labels):
                    raise ValueError("Photo output and labels are incompatible.")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(503, str(exc))
    return {
        "trained": MODEL_PATH.is_file() or WEIGHTS.is_file(),
        "requires_labeled_images": False,
        "model": "Custom supervised photo classifier"
        if MODEL_PATH.is_file()
        else MODEL_NAME,
    }


@app.post("/classify-image")
def classify_image(image: UploadFile = File(...), regions: str = Form("[]")):
    from photo_recognition import classify

    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Choose a JPEG, PNG or WebP image.")
    data = image.file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 5 MB.")
    try:
        boxes = TypeAdapter(RegionList).validate_python(json.loads(regions))
        if any(x1 >= x2 or y1 >= y2 for x1, y1, x2, y2 in boxes):
            raise ValueError("Invalid region.")
    except (ValidationError, ValueError):
        raise HTTPException(422, "Choose up to 12 valid dish regions inside the image.")
    try:
        return classify(data, boxes)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(503, str(exc))


@app.post("/photo-nutrition")
def photo_nutrition(req: PhotoMeal):
    from photo_recognition import analyze_portions

    try:
        return analyze_portions(req.items, req.goal)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
