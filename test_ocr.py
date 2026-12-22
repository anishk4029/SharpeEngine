import shutil
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from ocr import parse_lines, scan_upload


class ScanTests(unittest.TestCase):
    def test_share_formats(self):
        raw = "NVDA $110\n0.593853 shares\nAMD 1 share\nAMD\n1,000.5 shares\nBRK.B\n2 shares"
        self.assertEqual(parse_lines(raw), {"NVDA": 0.593853, "AMD": 1001.5, "BRK-B": 2})

    def test_no_stale_ticker_or_partial_quantity(self):
        self.assertFalse(parse_lines("XYZ\n$45\n2 shares\nAMD\n1,2 shares"))

    @patch("ocr.extract_shares_from_image", return_value=({}, "slow"))
    @patch("ocr.fast_scan", return_value=({}, "fast"))
    def test_session_cache(self, fast, slow):
        state = {}
        self.assertFalse(scan_upload(state, b"a")[-1])
        self.assertTrue(scan_upload(state, b"a")[-1])
        self.assertEqual(scan_upload(state, b"a", True)[1], "slow")
        self.assertTrue(scan_upload(state, b"a")[-1])
        scan_upload(state, b"b")
        scan_upload({}, b"b")
        self.assertEqual(fast.call_count, 3)
        self.assertEqual(slow.call_count, 1)

    @unittest.skipUnless(shutil.which("tesseract"), "requires Tesseract and English data")
    def test_screenshots(self):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 42)
        except OSError:
            self.skipTest("requires DejaVu Sans")
        for bg, fg in [(255, 0), (0, 255)]:
            image = Image.new("L", (1170, 2532), bg)
            draw = ImageDraw.Draw(image)
            expected = dict(NVDA=0.593853, AMD=12, VOO=2.5, MSFT=1, AAPL=9.75)
            for i, (symbol, shares) in enumerate(expected.items()):
                y = 300 + i * 300
                draw.text((50, y), symbol, fg, font)
                draw.text((900, y), "$120.10", fg, font)
                draw.text((50, y+65), f"{shares} shares", fg, font)
            data = BytesIO()
            image.save(data, "PNG")
            positions, raw, elapsed, _ = scan_upload({}, data.getvalue())
            print(f"Background {bg}: {elapsed:.3f}s")
            self.assertEqual(positions, expected, raw)
