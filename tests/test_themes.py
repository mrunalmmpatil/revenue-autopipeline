"""Theme registry tests: structure, schema sync, color completeness, and the
rule-based fallback picker."""

import re
from typing import get_args

import pytest
from pydantic import ValidationError

from autopipeline.reporting.themes import (
    CATEGORICAL,
    DEFAULT_THEME,
    SEQUENTIAL,
    THEME_NAMES,
    THEMES,
    select_theme_rules,
    theme_colors,
)
from autopipeline.schemas import BusinessReport, ReportTheme

HEX = re.compile(r"^#[0-9a-f]{6}$")

CHART_KEYS = {
    "series", "emphasis", "surface", "ink", "ink_secondary", "muted", "grid",
    "baseline", "diverging_neg", "diverging_mid", "diverging_pos",
}
DECOR_KEYS = {"page", "tint", "deep"}


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def wcag_contrast(a: str, b: str) -> float:
    hi, lo = sorted([_luminance(a), _luminance(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class TestRegistry:
    def test_default_theme_exists(self):
        assert DEFAULT_THEME in THEMES

    def test_schema_literal_matches_registry(self):
        # The LLM chooses from ReportTheme; every member must be renderable.
        assert set(get_args(ReportTheme)) == set(THEME_NAMES)

    @pytest.mark.parametrize("theme", THEME_NAMES)
    @pytest.mark.parametrize("mode", ["light", "dark"])
    def test_theme_colors_complete(self, theme, mode):
        colors = theme_colors(theme, mode)
        missing = CHART_KEYS - set(colors)
        assert not missing, f"{theme}/{mode} missing chart keys: {missing}"
        assert colors["accent"] == colors["series"]
        assert HEX.match(colors["series"]) and HEX.match(colors["emphasis"])

    def test_marks_differ_between_modes_or_stay_in_band(self):
        # Every theme defines explicit marks per mode (no accidental sharing of
        # a dict object — mutation of one mode must not leak into the other).
        for theme in THEME_NAMES:
            assert THEMES[theme]["light"] is not THEMES[theme]["dark"]

    def test_diverging_pair_fixed_across_themes(self):
        # Correlation polarity must always read the same.
        for mode in ("light", "dark"):
            poles = {
                (theme_colors(t, mode)["diverging_neg"], theme_colors(t, mode)["diverging_pos"])
                for t in THEME_NAMES
            }
            assert len(poles) == 1

    @pytest.mark.parametrize("theme", THEME_NAMES)
    @pytest.mark.parametrize("mode", ["light", "dark"])
    def test_decorative_tokens_present(self, theme, mode):
        colors = theme_colors(theme, mode)
        assert DECOR_KEYS <= set(colors)
        for key in DECOR_KEYS:
            assert HEX.match(colors[key]), f"{theme}/{mode} {key} not a hex color"

    @pytest.mark.parametrize("theme", THEME_NAMES)
    @pytest.mark.parametrize("mode", ["light", "dark"])
    def test_text_on_color_contrast(self, theme, mode):
        """UI text-on-color pairings must clear WCAG AA for normal text.
        White text sits on emphasis (active pill) and deep (hero gradient);
        the mode's ink sits on the tinted page and chips; deep is used as
        text on the light tint."""
        colors = theme_colors(theme, mode)
        white = "#ffffff"
        assert wcag_contrast(white, colors["emphasis"]) >= 4.5
        assert wcag_contrast(white, colors["deep"]) >= 4.5
        assert wcag_contrast(colors["ink"], colors["page"]) >= 4.5
        assert wcag_contrast(colors["ink"], colors["tint"]) >= 4.5
        if mode == "light":
            assert wcag_contrast(colors["deep"], colors["tint"]) >= 4.5

    def test_business_report_accepts_every_theme(self):
        payload = {
            "headline": "h",
            "kpis": [{"fact_id": f"f{i}", "label": "l"} for i in range(3)],
            "findings": [
                {"title": "t", "body": "b", "supporting_fact_ids": ["f0"]}
                for _ in range(3)
            ],
            "recommendations": ["a", "b", "c"],
        }
        for theme in THEME_NAMES:
            assert BusinessReport.model_validate({**payload, "theme": theme}).theme == theme
        assert BusinessReport.model_validate(payload).theme == DEFAULT_THEME
        with pytest.raises(ValidationError):
            BusinessReport.model_validate({**payload, "theme": "neon"})


class TestChartDataColors:
    @pytest.mark.parametrize("mode", ["light", "dark"])
    def test_categorical_slots(self, mode):
        slots = CATEGORICAL[mode]
        assert len(slots) == 8
        assert len(set(slots)) == 8  # never repeated
        assert all(HEX.match(c) for c in slots)

    def test_categorical_is_theme_independent(self):
        # An entity's color must not change when the report theme changes:
        # the slots live outside THEMES entirely.
        for theme in THEME_NAMES:
            for mode in ("light", "dark"):
                marks = set(THEMES[theme][mode].values())
                assert not marks & set(CATEGORICAL[mode][1:])  # slot 1 may equal series

    @pytest.mark.parametrize("theme", THEME_NAMES)
    @pytest.mark.parametrize("mode", ["light", "dark"])
    def test_sequential_ramps_monotone_light_to_dark(self, theme, mode):
        ramp = SEQUENTIAL[theme][mode]
        assert len(ramp) == 5
        assert all(HEX.match(c) for c in ramp)
        lums = [_luminance(c) for c in ramp]
        assert lums == sorted(lums, reverse=True), f"{theme}/{mode} ramp not light->dark"


class TestSelectThemeRules:
    def test_grocery_context_picks_forest(self):
        assert select_theme_rules("Grocery chain with organic produce") == "forest"

    def test_retail_context_picks_ember(self):
        assert select_theme_rules("A retail company with 40 shops") == "ember"

    def test_column_names_alone_can_hint(self):
        assert select_theme_rules(None, ("coffee_sales", "month")) == "ember"

    def test_no_signal_defaults_to_classic(self):
        assert select_theme_rules(None) == DEFAULT_THEME
        assert select_theme_rules("industrial equipment telemetry") == DEFAULT_THEME

    def test_forest_wins_over_ember_on_mixed_signal(self):
        # Deterministic order: forest keywords are checked first.
        assert select_theme_rules("retail store selling groceries") == "forest"

    def test_case_insensitive(self):
        assert select_theme_rules("RETAIL Store") == "ember"
