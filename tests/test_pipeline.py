"""Basic tests for the pipeline components."""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from src.str_renderer import render_spatial_text, extract_ocr_words
from src.llm_extractor import extract_fields
from src.pipeline import process_image


class TestSTRRenderer(unittest.TestCase):
    def test_empty_image(self):
        """STR should handle an image with no text gracefully."""
        img = Image.new("RGB", (200, 200), color="white")
        result = render_spatial_text(img)
        # Should return empty or near-empty string
        self.assertIsInstance(result, str)

    def test_render_returns_string(self):
        """STR output should always be a string."""
        img = Image.new("RGB", (100, 50), color="white")
        result = render_spatial_text(img)
        self.assertIsInstance(result, str)


class TestLLMExtractor(unittest.TestCase):
    @patch("src.llm_extractor.OpenAI")
    def test_extract_fields_returns_dict(self, mock_openai_cls):
        """Extractor should return a dict with all 4 fields."""
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(
                content='{"company": "Test Co", "address": "123 St", "date": "01/01/2024", "total": "10.00"}'
            ))]
        )

        result = extract_fields("SOME STR TEXT", api_key="test-key")
        self.assertEqual(result["company"], "Test Co")
        self.assertEqual(result["total"], "10.00")
        self.assertIn("address", result)
        self.assertIn("date", result)

    def test_empty_input(self):
        """Empty STR text should return empty fields without calling API."""
        result = extract_fields("")
        self.assertEqual(result, {"company": "", "address": "", "date": "", "total": ""})


class TestPipeline(unittest.TestCase):
    def test_invalid_image_path(self):
        """Pipeline should handle invalid image path gracefully."""
        result = process_image("/nonexistent/path.jpg")
        self.assertFalse(result.success)
        self.assertIn("Image loading failed", result.error)


if __name__ == "__main__":
    unittest.main()
