"""The scored text must depend on the hint alone. A PNG must be known by its pixels."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

from aoa import prepare as p


class ScoredText(unittest.TestCase):
    def test_article_rule(self):
        cases = {
            "the left": "left",
            "A chair": "chair",
            "an  apple": "apple",
            "the the cat": "the cat",
            "theater": "theater",
            "the": "the",
            "a ": "a ",
        }
        for hint, text in cases.items():
            self.assertEqual(p.scored("mixed", hint), text)
            self.assertEqual(p.scored("colour", hint), hint)

    def rows(self, y, wrong):
        sample = dict(id="q", question="Which side?", y=y, wrong=wrong, file="x.jpg")
        spec = dict(dataset="mixed", paired=True, queries=2, identity="", content="")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "mixed").mkdir()
            (Path(tmp) / "mixed" / "x.jpg").write_bytes(b"image")
            with (
                mock.patch.object(p, "PRIVATE", Path(tmp)),
                mock.patch.dict(p.SETTINGS, {"toy": spec}),
                mock.patch.dict(p.N, {"mixed": 1}),
                mock.patch.object(p, "signature", lambda rows: ""),
            ):
                return list(p.prepare("toy", [sample]))

    def test_swapped_label_keeps_model_input(self):
        seen = []
        for y, wrong in (("left", "the right"), ("the right", "left")):
            rows = self.rows(y, wrong)
            self.assertEqual({r[1]: r[7] for r in rows}, {0: wrong, 1: y})
            seen.append({r[7]: (r[2], r[3], r[6]) for r in rows})
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0]["the right"][2], "right")

    def test_blank_hint_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Empty hint"):
            self.rows("left", "  ")


@unittest.skipUnless(find_spec("PIL"), "needs Pillow")
class PngInput(unittest.TestCase):
    def test_pixels_identify_a_png(self):
        from PIL import Image

        image = Image.new("RGB", (64, 64), "red")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.png"
            with mock.patch.dict(p.PNG["files"], {p.pixels(image): "archived"}):
                files = set()
                for level in (0, 9):
                    image.save(path, compress_level=level)
                    files.add(path.read_bytes())
                    self.assertEqual(p.digest(path), "archived")
                self.assertEqual(len(files), 2)
                image.putpixel((0, 0), (254, 0, 0))
                image.save(path)
                self.assertEqual(p.digest(path), "unknown image")


if __name__ == "__main__":
    unittest.main()
