"""
FastAPI Server - Serving Component

Exposes the document understanding pipeline as a REST API.
"""

import io
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from src.pipeline import process_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Abwab STR Document Extraction API",
    description="Extract structured data from receipt images using Spatial Text Rendering + LLM",
    version="1.0.0",
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/tiff", "image/bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    """
    Extract structured fields from a receipt image.

    Upload a receipt image (JPEG, PNG, TIFF, BMP) and receive
    extracted fields: company, address, date, total.
    """
    # Validate file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}. Use JPEG, PNG, TIFF, or BMP.")

    # Read and validate size
    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(400, f"File too large ({len(content)} bytes). Max: {MAX_FILE_SIZE} bytes.")

    # Load image
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image file: {e}")

    # Run pipeline
    result = process_image(image)

    if not result.success:
        raise HTTPException(500, f"Pipeline error: {result.error}")

    return {
        "fields": result.fields,
        "str_output": result.str_output,
    }
