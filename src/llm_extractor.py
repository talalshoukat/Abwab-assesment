"""
LLM Extractor - Component B

Uses OpenAI to extract structured receipt fields from STR output.
Extracts: company, address, date, total.
"""

import json
import logging
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a document extraction assistant. You will receive a spatial text rendering (STR) of a scanned receipt. The STR preserves the original spatial layout using monospace text - characters are positioned to reflect their location on the physical document.

IMPORTANT: The STR format uses extra whitespace to preserve spatial positioning. When extracting text, collapse multiple spaces into single spaces. Text that appears on separate lines but belongs together (e.g., a company name split across lines) should be joined.

Your task: Extract the following fields from the receipt and return them as JSON.

Fields to extract:
- "company": The full name of the business or store (usually at the top of the receipt). Join text across lines if the name spans multiple lines.
- "address": The physical address of the store (usually below the company name). Collapse extra spaces. Join multiple address lines with ", ".
- "date": The transaction date. Look for date patterns like DD/MM/YYYY, DD-MM-YYYY, or similar near labels like "Date:" or "Date". Return the date as-is from the receipt.
- "total": The final total amount paid (numeric string, e.g. "12.50"). Look for the line with "Total" that represents the grand total (inclusive of tax/GST), NOT subtotal or tax amount.

Rules:
- Return ONLY valid JSON with exactly these 4 keys
- If a field cannot be found, use an empty string ""
- Collapse extra whitespace in all extracted values (no multiple consecutive spaces)
- For "total", return just the numeric value (e.g. "101.75" not "RM 101.75")"""

USER_PROMPT_TEMPLATE = """Extract the receipt information from this spatial text rendering:

```
{str_text}
```

Return JSON with keys: company, address, date, total"""


def extract_fields(str_text: str, model: str | None = None, api_key: str | None = None) -> dict:
    """
    Extract structured fields from STR text using OpenAI.

    Args:
        str_text: Spatial text rendering of the receipt
        model: OpenAI model to use (default from env or gpt-4o-mini)
        api_key: OpenAI API key (default from env)

    Returns:
        Dict with keys: company, address, date, total
    """
    if not str_text.strip():
        logger.warning("Empty STR text provided")
        return {"company": "", "address": "", "date": "", "total": ""}

    model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    logger.info(f"Calling OpenAI ({model}) for field extraction...")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(str_text=str_text)},
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=500,
    )

    raw = response.choices[0].message.content
    logger.info(f"LLM response: {raw}")

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON response: {e}")
        return {"company": "", "address": "", "date": "", "total": ""}

    # Ensure all expected keys exist
    fields = {
        "company": str(result.get("company", "")),
        "address": str(result.get("address", "")),
        "date": str(result.get("date", "")),
        "total": str(result.get("total", "")),
    }
    return fields
