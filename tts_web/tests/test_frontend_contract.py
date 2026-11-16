from pathlib import Path
import unittest


class FrontendContractTests(unittest.TestCase):
    def test_compact_directory_tool_can_export_and_select_comparison(self):
        root=Path(__file__).resolve().parents[1]/'web'
        page=(root/'index.html').read_text();script=(root/'app.js').read_text()
        for identifier in ('compact-form','compact-path','compact-id','compact-output','compact-submit','compact-use-a','compact-status'):
            self.assertIn(f'id="{identifier}"',page)
        self.assertIn('/api/compact',script)
        self.assertIn('data.comparison',script)
    def test_listening_page_contains_ab_audio_metadata_and_history_controls(self):
        root = Path(__file__).resolve().parents[1] / "web"
        page = (root / "index.html").read_text()
        script = (root / "app.js").read_text()
        self.assertIn('id="version-a"', page)
        self.assertIn('id="version-b"', page)
        self.assertIn('id="compare"', page)
        self.assertIn('id="history-table"', page)
        self.assertIn("/api/synthesize", script)
        self.assertIn("metadata_url", script)
        self.assertIn("audio_url", script)
        self.assertTrue((root / "style.css").is_file())

    def test_frontend_uses_six_registered_versions_through_api_not_hardcoded_ids(self):
        script = (Path(__file__).resolve().parents[1] / "web" / "app.js").read_text()
        self.assertIn("/api/models?experiment=", script)
        self.assertNotIn("jsut-573k", script)

    def test_directory_loading_and_independent_experiment_selectors_are_available(self):
        root=Path(__file__).resolve().parents[1]/'web'
        page=(root/'index.html').read_text()
        script=(root/'app.js').read_text()
        for identifier in ('experiment-a','experiment-b','directory-path','load-directory'):
            self.assertIn(f'id="{identifier}"',page)
        self.assertIn('/api/experiments',script)
        self.assertIn('experiment: selections[slot].experiment',script)


if __name__ == "__main__":
    unittest.main()
