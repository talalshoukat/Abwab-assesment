# Receipt Document Understanding Pipeline

End-to-end pipeline for extracting structured data from receipt images using **Spatial Text Rendering (STR)** and **OpenAI LLM**.

```
Receipt Image → OCR + Spatial Text Rendering → OpenAI LLM → Structured JSON
```

## Architecture

### Component A: Spatial Text Rendering (`src/str_renderer.py`)
Converts receipt images into spatially-aware text that preserves the original document layout:
1. **OCR**: Tesseract extracts text with word-level bounding boxes
2. **Grid creation**: A 2D character grid is created with uniform scaling from image coordinates
3. **Rasterization**: Each word is placed at its scaled grid position, preserving spatial relationships
4. **Compaction**: Empty rows and trailing whitespace are stripped for token efficiency

The STR output is a monospace text representation where characters appear in positions corresponding to their physical location on the receipt. This lets text-only LLMs "see" the document layout.

### Component B: LLM Extraction (`src/llm_extractor.py`)
Uses OpenAI's API (default: `gpt-4o-mini`) with structured JSON output to extract:
- **company**: Business/store name
- **address**: Physical address
- **date**: Transaction date
- **total**: Total amount paid

### Component C: Pipeline (`src/pipeline.py`)
Orchestrates the full flow with error handling at each stage. Returns both the extracted fields and the intermediate STR output for debugging.

## Setup

### Prerequisites
- Python 3.11+
- Tesseract OCR installed (`brew install tesseract` on macOS, `apt install tesseract-ocr` on Ubuntu)
- OpenAI API key

### Local Setup
```bash
# Clone and setup
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Download dataset
python scripts/download_dataset.py
```

### Docker Setup
```bash
# Build and run
docker compose up --build

# Or manually
docker build -t abwab-str .
docker run -p 8000:8000 -e OPENAI_API_KEY=your-key abwab-str
```

## Usage

### API Server
```bash
# Start server
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Extract from a receipt image
curl -X POST -F "file=@data/images/test_0.jpg" http://localhost:8000/extract

# Health check
curl http://localhost:8000/health
```

### Evaluation
```bash
# Run on first 10 samples
python scripts/evaluate.py --limit 10

# Run on all samples
python scripts/evaluate.py

# Results are saved to data/results.json
```

### Interactive Viewer
Debug which fields are correct/wrong for any sample:
```bash
# View a specific sample from saved results
python scripts/viewer.py --index 0

# Run pipeline live on a sample (useful for debugging)
python scripts/viewer.py --live --index 5

# Browse all results interactively
python scripts/viewer.py --browse

# Hide STR output (show only field comparison)
python scripts/viewer.py --index 0 --no-str
```

## Repository Structure
```
├── src/
│   ├── str_renderer.py     # Component A: Spatial Text Rendering
│   ├── llm_extractor.py    # Component B: OpenAI LLM extraction
│   ├── pipeline.py         # Component C: Pipeline orchestration
│   └── api.py              # FastAPI REST server
├── scripts/
│   ├── download_dataset.py # Download SROIE from HuggingFace
│   ├── evaluate.py         # Batch evaluation with metrics
│   └── viewer.py           # Interactive result debugger
├── tests/
│   └── test_pipeline.py    # Unit tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Approach & Methodology

### STR Implementation
The core insight from Abwab's STR paper is that LLMs already understand spatial text layouts from their training data (code, tables, ASCII art). STR leverages this by:
- Using Tesseract's word-level bounding boxes to get precise spatial coordinates
- Mapping image coordinates to a monospace character grid using uniform scaling
- Preserving relative positions so column alignment, left-right layout, and vertical grouping are intact

**Key design decision**: Target grid width of 100 characters provides a good balance between layout fidelity and token efficiency. The uniform scaling preserves aspect ratio so spatial relationships remain accurate.

### LLM Prompt Design
The prompt explicitly tells the model what STR format is and how to interpret spatial positioning. Using `response_format={"type": "json_object"}` ensures reliable structured output. Temperature is set to 0 for deterministic extraction.

## Assumptions & Limitations

1. **OCR quality**: Tesseract's accuracy varies with receipt quality, fonts, and resolution. Low-quality scans may produce poor OCR, leading to bad STR output regardless of the rendering quality.

2. **Monospace approximation**: Real receipts use variable-width fonts. Mapping to a monospace grid introduces minor spatial distortions, but these are acceptable for receipt understanding since the relative positioning is preserved.

3. **No structural line detection**: Unlike the full STR paper which detects table borders and renders them with `|`, `-`, `+` characters, this implementation focuses on text placement only. For receipts (which rarely have complex table structures), this is sufficient.

4. **Single-language focus**: Tested primarily on English receipts from SROIE. Arabic/RTL support would require additional handling.

5. **API dependency**: Requires OpenAI API access. Could be extended to support local models via Ollama.

## Discussion Points

- **What works well**: The STR approach preserves enough spatial context for the LLM to reliably identify company names (top of receipt), addresses (below company), dates, and totals. The pipeline is simple and easy to debug via the viewer.

- **Main failure modes**: (1) OCR errors on low-quality images, (2) unusual receipt layouts where the total isn't labeled clearly, (3) date format variations.

- **Scaling for production**: Add caching for OCR results, batch processing, async API calls, and consider fine-tuning a smaller model on STR+receipt data to reduce API costs.
