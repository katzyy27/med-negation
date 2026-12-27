"""Streamlit AppTest tests for Med-Negation COCO Retrieval Application."""

import sys
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval_engine import RetrievalMode

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class TestAppStartup:
    """Tests for application startup and basic functionality."""

    def test_app_loads_without_errors(self):
        """App should load without import or runtime errors."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        # Check no exceptions
        assert not at.exception

        # Check main header renders - look for h1 in markdown
        markdowns = at.get("markdown")
        found_header = False
        for m in markdowns:
            if "Med-Negation" in m.value and "COCO" in m.value:
                found_header = True
                break
        assert found_header, "Main header not found"

    def test_sidebar_elements_present(self):
        """Sidebar should have all configuration elements."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        # Check sidebar elements - count selectbox widgets
        sidebar_selectboxes = at.sidebar.selectbox
        assert len(sidebar_selectboxes) >= 3  # device, source, mode

        # Check text input
        sidebar_text_inputs = at.sidebar.text_input
        assert len(sidebar_text_inputs) >= 2  # calibration grids, results paths

    def test_search_input_present(self):
        """Sidebar should have search input."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        sidebar_text_inputs = at.sidebar.text_input
        search_inputs = [inp for inp in sidebar_text_inputs if "Natural Language Query" in inp.label or "Exclusion Query" in inp.label]
        # Multiple tabs now have search inputs; check at least one exists in main sidebar
        assert len(search_inputs) >= 1


class TestParsedQueryDisplay:
    """Tests for parsed query visualization - tests run on initial render only."""

    def test_exclusion_query_parsing(self):
        """Exclusion query should be parsed and displayed correctly on initial render."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        # Set search query (this should trigger query parsing on render)
        search_input = at.sidebar.text_input[0]
        search_input.set_value("no dog").run(timeout=10)

        # Check parsed query tags - look in markdown for the formatted tags
        markdowns = at.get("markdown")
        found_exclusion_tag = False
        for m in markdowns:
            if "tag-exclusion" in m.value or "exclude: dog" in m.value:
                found_exclusion_tag = True
                break

        assert found_exclusion_tag, "Exclusion query tag not found in markdown"

    def test_multiple_exclusion_parsing(self):
        """Multiple exclusion concepts should be parsed."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        # Find the main search input (not in comparison/inspector tabs)
        search_inputs = [inp for inp in at.sidebar.text_input if inp.label == "Natural Language Query" and not inp.key]
        assert len(search_inputs) >= 1, "Main search input not found"
        search_input = search_inputs[0]
        search_input.set_value("no dog and no bus").run(timeout=10)

        # Check no error on query input
        alerts = at.get("error")
        assert len(alerts) == 0, f"Unexpected error: {alerts[0].value if alerts else 'none'}"

    def test_positive_query_parsing(self):
        """Positive queries should be parsed."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        search_input = at.sidebar.text_input[0]
        search_input.set_value("with dog").run(timeout=10)

        markdowns = at.get("markdown")
        found_positive_tag = False
        for m in markdowns:
            if "tag-positive" in m.value or "include: dog" in m.value:
                found_positive_tag = True
                break

        assert found_positive_tag, "Positive query tag not found"

    def test_ambiguous_query_rejected(self):
        """Ambiguous queries should be rejected."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        search_input = at.sidebar.text_input[0]
        search_input.set_value("no dog with cat").run(timeout=10)

        # Should show error - check alerts or markdown for error message
        alerts = at.get("error")
        markdowns = at.get("markdown")

        found_error = False
        if alerts and len(alerts) > 0:
            if "ambiguous" in alerts[0].value.lower() or "both" in alerts[0].value.lower():
                found_error = True

        if not found_error:
            for m in markdowns:
                if "ambiguous" in m.value.lower() or "both" in m.value.lower():
                    found_error = True
                    break

        assert found_error, "Ambiguous query error not displayed"

    def test_unsupported_concept_rejected(self):
        """Unsupported concepts should be rejected."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        search_input = at.sidebar.text_input[0]
        search_input.set_value("no cat").run(timeout=10)

        alerts = at.get("error")
        markdowns = at.get("markdown")

        found_error = False
        if alerts and len(alerts) > 0:
            if "supported" in alerts[0].value.lower():
                found_error = True

        if not found_error:
            for m in markdowns:
                if "supported" in m.value.lower():
                    found_error = True
                    break

        assert found_error, "Unsupported concept error not displayed"


class TestRetrievalMode:
    """Tests for conventional vs calibrated retrieval."""

    def test_conventional_mode_initial_state(self):
        """Conventional retrieval initial state should be accessible."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        # Set query and mode - find the correct selectbox
        at.sidebar.text_input[0].set_value("no dog").run(timeout=10)

        # Find the retrieval mode selectbox (label contains "Retrieval Mode")
        mode_select = None
        for sb in at.sidebar.selectbox:
            if "Retrieval Mode" in sb.label:
                mode_select = sb
                break

        if mode_select:
            mode_select.select("1. Conventional CLIP").run(timeout=10)

        # Should be able to interact without errors
        assert not at.exception

    def test_calibrated_mode_initial_state(self):
        """Calibrated mode initial state should be accessible."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        at.sidebar.text_input[0].set_value("no dog").run(timeout=10)

        # Find the retrieval mode selectbox
        mode_select = None
        for sb in at.sidebar.selectbox:
            if "Retrieval Mode" in sb.label:
                mode_select = sb
                break

        if mode_select:
            mode_select.select("3. Calibrated Exclusion").run(timeout=10)

        # Find the alpha slider
        alpha_slider = None
        for ss in at.sidebar.select_slider:
            if "Risk Target" in ss.label or "α" in ss.label:
                alpha_slider = ss
                break

        if alpha_slider:
            alpha_slider.set_value(0.10).run(timeout=5)

        # Should be able to interact without errors
        assert not at.exception


class TestImageRendering:
    """Tests for image gallery rendering."""

    def test_app_handles_empty_results(self):
        """App should handle empty results gracefully."""
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=120)

        at.sidebar.text_input[0].set_value("no dog").run(timeout=10)

        # Find the retrieval mode selectbox by label
        mode_select = None
        for sb in at.sidebar.selectbox:
            if "Retrieval Mode" in sb.label:
                mode_select = sb
                break

        if mode_select:
            mode_select.select("3. Calibrated Exclusion").run(timeout=10)

        # Find the alpha slider
        alpha_slider = None
        for ss in at.sidebar.select_slider:
            if "Risk Target" in ss.label or "α" in ss.label:
                alpha_slider = ss
                break

        if alpha_slider:
            alpha_slider.set_value(0.01).run(timeout=5)

        # In bare mode, we can't fully test retrieval, but verify no exceptions on setup
        assert not at.exception


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])