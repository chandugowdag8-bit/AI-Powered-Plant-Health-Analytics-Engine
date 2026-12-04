
import io
import json
import os
import time
import logging
import threading
from pathlib import Path

import numpy as np
import tensorflow as tf
import edge_tts

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field


# ==========================================
# CONFIGURATION
# ==========================================

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("plant-ai")

BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "plant_disease_model.keras"
LABELS_PATH = BASE / "class_names.json"

IMG_SIZE = (224, 224)
MAX_IMAGE_BYTES = 5 * 1024 * 1024

CONFIDENCE_THRESHOLD = float(
    os.getenv("CONFIDENCE_THRESHOLD", "0.60")
)

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}


# ==========================================
# KANNADA TEXT-TO-SPEECH REQUEST MODEL
# ==========================================

class SpeechRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=2000
    )


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AI-Powered Plant Health Analytics API",
    description="MobileNetV2 based multi-class plant disease screening API with Kannada text-to-speech",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)


# ==========================================
# GLOBAL MODEL
# ==========================================

model = None
class_names = []

# Prevent simultaneous model inference calls.
prediction_lock = threading.Lock()


# ==========================================
# LOAD MODEL AT STARTUP
# ==========================================

@app.on_event("startup")
def load_model():

    global model, class_names

    logger.info("Starting Plant AI model loading...")

    if not MODEL_PATH.exists():
        logger.error("Model file not found: %s", MODEL_PATH)
        return

    if not LABELS_PATH.exists():
        logger.error("Class labels file not found: %s", LABELS_PATH)
        return

    try:

        class_names = json.loads(
            LABELS_PATH.read_text(encoding="utf-8")
        )

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        # Warm up model once.
        dummy = tf.zeros(
            (1, 224, 224, 3),
            dtype=tf.float32
        )

        model(dummy, training=False)

        if len(class_names) != int(model.output_shape[-1]):
            raise ValueError(
                "Model output count does not match class labels."
            )

        logger.info(
            "Plant model ready: %s classes",
            len(class_names)
        )

    except Exception:

        model = None
        class_names = []

        logger.exception("Model loading failed.")


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def root():

    return {
        "message": "AI-Powered Plant Health Analytics API",
        "version": "2.1.0",
        "model_loaded": model is not None,
        "classes": len(class_names),
        "kannada_voice": True
    }


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok" if model is not None else "error",
        "model_loaded": model is not None,
        "classes": len(class_names),
        "model": "MobileNetV2"
    }


# ==========================================
# PLANT HEALTH ASSESSMENT
# ==========================================

def health_assessment(class_name, confidence):

    healthy = "healthy" in class_name.lower()

    if healthy:

        score = round(80 + 20 * confidence)

        condition = (
            "Healthy"
            if score >= 90
            else "Generally healthy"
        )

        severity = "None detected"

    else:

        score = round(
            max(10, min(75, 75 - confidence * 35))
        )

        condition = (
            "Needs attention"
            if score >= 45
            else "Poor condition"
        )

        severity = (
            "Potential disease detected; "
            "confirm severity in the field"
        )

    return {
        "plant_health_score": int(
            max(0, min(100, score))
        ),
        "health_condition": condition,
        "severity": severity,
        "score_note": (
            "Estimated screening score based on the predicted "
            "class and model confidence; not a measured "
            "plant-health percentage."
        )
    }


# ==========================================
# IMAGE VALIDATION
# ==========================================

async def read_and_prepare_image(file):

    if file.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, PNG or WEBP image."
        )

    raw = await file.read(MAX_IMAGE_BYTES + 1)

    if not raw:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(raw) > MAX_IMAGE_BYTES:

        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 5 MB."
        )

    try:

        with Image.open(io.BytesIO(raw)) as source:

            source.verify()

        with Image.open(io.BytesIO(raw)) as source:

            image = source.convert("RGB").resize(
                IMG_SIZE,
                Image.Resampling.BILINEAR
            )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    # Keep pixel values in the same range as the
    # original training pipeline.
    arr = np.asarray(
        image,
        dtype=np.float32
    )

    batch = np.expand_dims(arr, axis=0)

    return batch


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="AI model is not loaded. Check Render logs."
        )

    request_started = time.perf_counter()

    # Validate and prepare image.
    batch = await read_and_prepare_image(file)

    # Measure actual model inference separately.
    inference_started = time.perf_counter()

    try:

        with prediction_lock:

            probs = model(
                batch,
                training=False
            ).numpy()[0]

    except Exception:

        logger.exception("AI inference failed.")

        raise HTTPException(
            status_code=500,
            detail="AI prediction failed. Check server logs."
        )

    inference_ms = round(
        (time.perf_counter() - inference_started) * 1000,
        2
    )

    total_ms = round(
        (time.perf_counter() - request_started) * 1000,
        2
    )

    # Get highest probability class.
    idx = int(np.argmax(probs))

    confidence = float(probs[idx])

    if not np.isfinite(confidence):

        raise HTTPException(
            status_code=500,
            detail="Model returned an invalid prediction."
        )

    top_class = (
        class_names[idx]
        if idx < len(class_names)
        else f"class_{idx}"
    )

    # Detect known background class.
    if top_class.lower() == "background_without_leaves":

        return {
            "prediction": (
                "No plant leaf detected. "
                "Please upload a clear leaf photo."
            ),
            "top_class": top_class,
            "confidence": confidence,
            "confidence_percent": round(
                confidence * 100, 2
            ),
            "status": "no_leaf",
            "model": "MobileNetV2",
            "processing_time_ms": inference_ms,
            "total_time_ms": total_ms
        }

    # Confidence check.
    uncertain = (
        confidence < CONFIDENCE_THRESHOLD
    )

    assessment = health_assessment(
        top_class,
        confidence
    )

    result = {
        "prediction": (
            top_class
            if not uncertain
            else "Unable to identify"
        ),

        "top_class": top_class,

        "confidence": confidence,

        "confidence_percent": round(
            confidence * 100, 2
        ),

        "status": (
            "uncertain"
            if uncertain
            else "prediction"
        ),

        "threshold": CONFIDENCE_THRESHOLD,

        "model": "MobileNetV2 fine-tuned on PlantVillage",

        "processing_time_ms": inference_ms,

        "total_time_ms": total_ms,

        **assessment
    }

    logger.info(
        "Prediction completed | class=%s | confidence=%.4f | inference=%.2f ms | total=%.2f ms",
        top_class,
        confidence,
        inference_ms,
        total_ms
    )

    return result


# ==========================================
# SERVER INFORMATION
# ==========================================

@app.get("/model-info")
def model_info():

    return {
        "model_loaded": model is not None,
        "model_name": "MobileNetV2",
        "input_size": "224x224",
        "number_of_classes": len(class_names),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "maximum_image_size_mb": 5
    }


# ==========================================
# KANNADA TEXT-TO-SPEECH API
# ==========================================

@app.post("/speak")
async def speak_kannada(request: SpeechRequest):

    text = request.text.strip()

    if not text:

        raise HTTPException(
            status_code=400,
            detail="Speech text cannot be empty."
        )

    try:

        audio_buffer = io.BytesIO()

        communicate = edge_tts.Communicate(
            text,
            "kn-IN-SapnaNeural"
        )

        async for chunk in communicate.stream():

            if chunk["type"] == "audio":

                audio_buffer.write(chunk["data"])

        audio_data = audio_buffer.getvalue()

        if not audio_data:

            raise HTTPException(
                status_code=502,
                detail="Kannada audio generation failed."
            )

        logger.info(
            "Kannada speech generated successfully."
        )

        return Response(
            content=audio_data,
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "no-store"
            }
        )

    except HTTPException:

        raise

    except Exception:

        logger.exception(
            "Kannada speech generation failed."
        )

        raise HTTPException(
            status_code=502,
            detail="Kannada speech service is temporarily unavailable."
        )
