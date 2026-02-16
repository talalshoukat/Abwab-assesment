"""
Spatial Text Rendering (STR) - Component A

Converts document images into spatially-aware text representations that preserve
the original layout. Uses Tesseract OCR to extract text with bounding boxes,
then rasterizes onto a monospace character grid.

Algorithm:
1. Run Tesseract OCR to get word-level bounding boxes
2. Compute scaling factor to map image coordinates to grid coordinates
3. Create a 2D character grid
4. Place each word at its scaled grid position
5. Compact the grid by removing empty rows/columns while preserving structure
"""

import logging
import os
from dataclasses import dataclass

import pytesseract
from PIL import Image

# Auto-detect/fix Tesseract data path
_tessdata_candidates = ["/opt/homebrew/share/tessdata", "/usr/share/tesseract-ocr/5/tessdata"]
_current = os.environ.get("TESSDATA_PREFIX", "")
# Check if current TESSDATA_PREFIX actually works (has eng.traineddata)
if not os.path.isfile(os.path.join(_current, "eng.traineddata")):
    for candidate in _tessdata_candidates:
        if os.path.isfile(os.path.join(candidate, "eng.traineddata")):
            os.environ["TESSDATA_PREFIX"] = candidate
            break

logger = logging.getLogger(__name__)


@dataclass
class OcrWord:
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float


def extract_ocr_words(image: Image.Image, tesseract_config: str = "--oem 3 --psm 6") -> list[OcrWord]:
    """Extract words with bounding boxes from an image using Tesseract."""
    data = pytesseract.image_to_data(image, config=tesseract_config, output_type=pytesseract.Output.DICT)

    words = []
    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        conf = int(data["conf"][i])
        if not text or conf < 0:
            continue
        words.append(OcrWord(
            text=text,
            left=data["left"][i],
            top=data["top"][i],
            width=data["width"][i],
            height=data["height"][i],
            confidence=conf,
        ))

    logger.info(f"OCR extracted {len(words)} words")
    return words


def render_spatial_text(
    image: Image.Image,
    target_width: int = 100,
    tesseract_config: str = "--oem 3 --psm 6",
) -> str:
    """
    Convert a document image to a spatial text representation.

    Args:
        image: PIL Image of the document
        target_width: Target width of the text grid in characters
        tesseract_config: Tesseract OCR configuration string

    Returns:
        String with spatial layout preserved using monospace characters
    """
    words = extract_ocr_words(image, tesseract_config)
    if not words:
        logger.warning("No words extracted from image")
        return ""

    img_width, img_height = image.size
    scale_x = target_width / img_width
    scale_y = scale_x  # Uniform scaling to preserve aspect ratio

    grid_height = int(img_height * scale_y) + 1
    grid_width = target_width + 20  # Extra buffer for text overflow

    # Initialize grid with spaces
    grid = [[" "] * grid_width for _ in range(grid_height)]

    # Place each word on the grid
    for word in words:
        col = int(word.left * scale_x)
        row = int(word.top * scale_y)

        # Clamp to grid bounds
        row = max(0, min(row, grid_height - 1))
        col = max(0, min(col, grid_width - 1))

        # Place each character of the word
        for i, char in enumerate(word.text):
            c = col + i
            if c >= grid_width:
                break
            # Only overwrite spaces to avoid clobbering existing text
            if grid[row][c] == " ":
                grid[row][c] = char
            else:
                # Shift to next available position
                for c2 in range(c, min(c + 5, grid_width)):
                    if grid[row][c2] == " ":
                        grid[row][c2] = char
                        break

    # Convert grid to string, strip trailing whitespace per line
    lines = ["".join(row).rstrip() for row in grid]

    # Remove leading and trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    # Compact: remove consecutive empty lines (keep at most 1)
    compacted = []
    prev_empty = False
    for line in lines:
        is_empty = not line.strip()
        if is_empty and prev_empty:
            continue
        compacted.append(line)
        prev_empty = is_empty

    result = "\n".join(compacted)
    logger.info(f"STR output: {len(compacted)} lines, ~{len(result)} chars")
    return result


def render_from_path(image_path: str, target_width: int = 100) -> str:
    """Convenience wrapper that accepts an image file path."""
    image = Image.open(image_path).convert("RGB")
    return render_spatial_text(image, target_width=target_width)
