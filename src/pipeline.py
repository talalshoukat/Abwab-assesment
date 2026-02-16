"""
Pipeline - Component C

End-to-end orchestration: Image → STR → LLM → Structured JSON.
"""

import logging
from dataclasses import dataclass, field

from PIL import Image

from src.str_renderer import render_spatial_text
from src.llm_extractor import extract_fields

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Full result from the pipeline, including intermediates for debugging."""
    fields: dict = field(default_factory=dict)
    str_output: str = ""
    error: str | None = None
    success: bool = True


def process_image(
    image: Image.Image | str,
    target_width: int = 100,
    model: str | None = None,
    api_key: str | None = None,
) -> PipelineResult:
    """
    Run the full extraction pipeline on a receipt image.

    Args:
        image: PIL Image or path to image file
        target_width: STR grid width in characters
        model: OpenAI model override
        api_key: OpenAI API key override

    Returns:
        PipelineResult with extracted fields, STR output, and error info
    """
    result = PipelineResult()

    # Load image if path provided
    if isinstance(image, str):
        try:
            image = Image.open(image).convert("RGB")
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            result.error = f"Image loading failed: {e}"
            result.success = False
            return result

    # Stage 1: STR rendering
    try:
        result.str_output = render_spatial_text(image, target_width=target_width)
        if not result.str_output.strip():
            result.error = "STR produced empty output (OCR found no text)"
            result.success = False
            return result
    except Exception as e:
        logger.error(f"STR rendering failed: {e}")
        result.error = f"STR rendering failed: {e}"
        result.success = False
        return result

    # Stage 2: LLM extraction
    try:
        result.fields = extract_fields(result.str_output, model=model, api_key=api_key)
    except Exception as e:
        logger.error(f"LLM extraction failed: {e}")
        result.error = f"LLM extraction failed: {e}"
        result.success = False
        return result

    return result
