import importlib.util
import sys
from pathlib import Path
import unittest


SOURCE = Path(__file__).resolve().parents[1]


def module():
    path = SOURCE / "list_chinese_tts_models.py"
    spec = importlib.util.spec_from_file_location("list_chinese_tts_models", path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


class ChineseTTSModelListTests(unittest.TestCase):
    def test_select_groups_aliases_and_skips_invalid_rows(self):
        listing = module()
        rows = [
        {
            "task": "tts",
            "lang": "zh",
            "name": "author/csmsc_vits",
            "url": "https://zenodo.org/vits.zip",
            "fs": "22050",
            "valid": "true",
        },
        {
            "task": "tts",
            "lang": "zh",
            "name": "author/csmsc_tts_train_vits",
            "url": "https://zenodo.org/vits.zip",
            "fs": "22050",
            "valid": "true",
        },
        {
            "task": "tts",
            "lang": "en",
            "name": "author/ljspeech_vits",
            "url": "https://zenodo.org/en.zip",
            "fs": "22050",
            "valid": "true",
        },
        {
            "task": "asr",
            "lang": "zh",
            "name": "author/aishell",
            "url": "https://zenodo.org/asr.zip",
            "fs": "16000",
            "valid": "true",
        },
        {
            "task": "tts",
            "lang": "zh",
            "name": "author/old_vits",
            "url": "https://zenodo.org/old.zip",
            "fs": "22050",
            "valid": "false",
        },
        ]

        selected = listing.select_models(rows)

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["model_tag"], "author/csmsc_vits")
        self.assertEqual(
            selected[0]["aliases"],
            ["author/csmsc_vits", "author/csmsc_tts_train_vits"],
        )
        self.assertEqual(selected[0]["fs"], "22050")

    def test_include_invalid_keeps_invalid_checkpoint_visible(self):
        listing = module()
        rows = [
        {
            "task": "tts",
            "lang": "zh",
            "name": "author/old_vits",
            "url": "https://zenodo.org/old.zip",
            "fs": "22050",
            "valid": "false",
        }
        ]

        selected = listing.select_models(rows, include_invalid=True)

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["valid"], "false")


if __name__ == "__main__":
    unittest.main()
