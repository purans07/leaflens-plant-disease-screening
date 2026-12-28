from __future__ import annotations

import unittest
from pathlib import Path

from app.streamlit_app import PUBLIC_CLASS_REGISTER, UI_CSS


class PresentationLayerTests(unittest.TestCase):
    def test_theme_is_local_and_responsive(self):
        self.assertTrue(UI_CSS.is_file())
        css = UI_CSS.read_text(encoding="utf-8")
        for token in (
            "--teal-deep",
            "--cream",
            "--paper",
            ".st-key-botanical_header",
            ".st-key-mobile_header_actions",
            ".header-section",
            ".header-meta",
            ".botanical-intro",
            ".feature-strip",
            ".evidence-panel",
            ".st-key-mobile_nav",
            "@media (max-width:900px)",
            "flex-direction:column",
            "width:100% !important",
        ):
            self.assertIn(token, css)
        self.assertNotIn("http://", css)
        self.assertNotIn("https://", css)

    def test_light_theme_has_no_dark_mode_or_header_overlap_rules(self):
        css = UI_CSS.read_text(encoding="utf-8").lower()
        for token in ("prefers-color-scheme", 'data-theme="dark"', "position: fixed", "margin-top:-"):
            self.assertNotIn(token, css)
        self.assertIn("color-scheme: light", css)
        self.assertIn("padding: 1.7rem 1.35rem 5rem", css)

    def test_header_has_original_leaf_mark_and_status_content(self):
        source = (Path(__file__).resolve().parents[1] / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertIn("def leaf_icon", source)
        self.assertIn("def render_header(predictor: PlantDiseasePredictor | None)", source)
        self.assertIn("SCREENING WORKSPACE", source)
        self.assertIn("Model ready", source)
        self.assertIn("classes", source)
        self.assertIn("mobile_header_guide", source)
        self.assertIn("mobile_header_classes", source)

    def test_public_model_unavailable_mode_is_complete_and_honest(self):
        source = (Path(__file__).resolve().parents[1] / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertEqual(len(PUBLIC_CLASS_REGISTER), 15)
        self.assertIn("Model unavailable", source)
        self.assertIn("public demo interface is available", source)
        self.assertIn("No prediction is being generated", source)
        self.assertIn("render_model_unavailable_panel", source)
        self.assertIn("Preview only — no screening performed", source)
        self.assertNotIn("checkpoint={CHECKPOINT}", source)

    def test_branding_has_no_sparkle_or_external_logo(self):
        source = (Path(__file__).resolve().parents[1] / "streamlit_app.py").read_text(encoding="utf-8")
        css = UI_CSS.read_text(encoding="utf-8")
        for text in ("✦", "sparkle", "starburst", "auto_awesome"):
            self.assertNotIn(text, source)
            self.assertNotIn(text, css)
        self.assertIn("def leaf_icon", source)

    def test_ui_file_is_in_expected_app_boundary(self):
        self.assertEqual(UI_CSS.parent, Path(__file__).resolve().parents[1] / "ui")


if __name__ == "__main__":
    unittest.main()
