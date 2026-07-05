"""Validated report themes: the LLM (or the rule fallback) picks WHICH theme,
never raw colors — the same bounded-menu principle as every other plan type.

Every (series, emphasis) chart pair below was run through the dataviz palette
validator (OKLCH lightness band, chroma floor, Machado-2009 CVD separation,
WCAG contrast vs the mode's surface) on 2026-07-03 and passes. Remaining
WARN-band results (CVD in the 8-12 floor band, contrast in the sub-3:1 relief
band) are legal because every bar chart ships direct value labels — the
documented relief. The red↔blue diverging pair for the correlation heatmap is
deliberately FIXED across themes: polarity must always read the same.
"""

from __future__ import annotations

DEFAULT_THEME = "classic"

# Neutrals are shared by all themes; a theme recolors marks and accent only.
_NEUTRALS = {
    "light": {
        "page": "#f9f9f7",
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink_secondary": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "border": "rgba(11, 11, 11, 0.10)",
        "baseline": "#c3c2b7",
        "good": "#0ca30c",
        "bad": "#e34948",
        "diverging_neg": "#e34948",
        "diverging_mid": "#f0efec",
        "diverging_pos": "#1c5cab",
    },
    "dark": {
        "page": "#131311",
        "surface": "#1c1c1a",
        "ink": "#f2f1ec",
        "ink_secondary": "#c9c7bf",
        "muted": "#8f8d85",
        "grid": "#33322e",
        "border": "rgba(242, 241, 236, 0.14)",
        "baseline": "#4a4944",
        "good": "#0ca30c",
        "bad": "#e66767",
        "diverging_neg": "#e66767",
        "diverging_mid": "#383835",
        "diverging_pos": "#3987e5",
    },
}

# Decorative tokens per theme (page = hue-tinted page background; tint = chip
# and icon-badge fill; deep = darkest tone, used with the emphasis for the hero
# gradient and for text on light tints). Every text-on-color pairing (white on
# emphasis/deep, ink on tint/page, deep on light tint) was WCAG-checked at
# >= 4.5:1 on 2026-07-04; test_themes.py re-verifies on every run. Chart
# surfaces stay the shared neutrals so the chart-palette validation holds.
THEMES: dict[str, dict] = {
    "classic": {
        "label": "Classic blue",
        "light": {
            "series": "#2a78d6", "emphasis": "#1c5cab",
            "page": "#eff4fb", "tint": "#e3edfa", "deep": "#143f7a",
        },
        "dark": {
            "series": "#3987e5", "emphasis": "#256abf",
            "page": "#101419", "tint": "#1a2c47", "deep": "#143f7a",
        },
    },
    "forest": {
        "label": "Forest green",
        "light": {
            "series": "#1baf7a", "emphasis": "#0d7a4e",
            "page": "#edf7f1", "tint": "#def2e8", "deep": "#0a5c3b",
        },
        "dark": {
            "series": "#1baf7a", "emphasis": "#0f7c55",
            "page": "#0f1512", "tint": "#12322a", "deep": "#0a5c3b",
        },
    },
    "ember": {
        "label": "Warm ember",
        "light": {
            "series": "#eb6834", "emphasis": "#b84a1a",
            "page": "#faf2ec", "tint": "#fbe8dd", "deep": "#8a3610",
        },
        "dark": {
            "series": "#e0682f", "emphasis": "#a8431d",
            "page": "#16110d", "tint": "#3a2013", "deep": "#8a3610",
        },
    },
}

THEME_NAMES = tuple(THEMES)

# ---------------------------------------------------------------------------
# Chart data colors (validated 2026-07-04 via the dataviz palette validator)
# ---------------------------------------------------------------------------

# Categorical slots — for NOMINAL entities (category levels, models). These are
# theme-INDEPENDENT: an entity keeps its color when the report theme changes
# (color follows the entity, never the skin). The slot ORDER is the
# CVD-safety mechanism — never reorder or cycle. Light = pastel set (worst
# adjacent CVD dE 19.6, PASS); several light slots sit in the sub-3:1 contrast
# relief band, which is legal because every bar chart ships direct value
# labels. Dark = the reference dark-surface steps (validated as a set).
CATEGORICAL = {
    "light": [
        "#5598e7", "#45c495", "#eda100", "#3ba13b",
        "#7b6ed0", "#ea6d6c", "#e87ba4", "#f0885a",
    ],
    "dark": [
        "#3987e5", "#199e70", "#c98500", "#008300",
        "#9085e9", "#e66767", "#d55181", "#d95926",
    ],
}

# Sequential ramp anchors — for ORDERED magnitude (feature importances, and
# categorical dimensions with more levels than slots). One hue per theme,
# light -> dark; every ramp passes the ordinal checks (monotone L, visible
# step gaps, light-end >= 2:1 on its surface, single hue).
SEQUENTIAL = {
    "classic": {
        "light": ["#86b6ef", "#4f94e5", "#2a78d6", "#1a55a0", "#104281"],
        "dark": ["#6da7ec", "#4390e2", "#2a78d6", "#2063b6", "#184f95"],
    },
    "forest": {
        "light": ["#6cc39a", "#3fae7f", "#1f9463", "#12794f", "#0c6343"],
        "dark": ["#7cc9a4", "#4bb583", "#2b9c6c", "#188055", "#0d6440"],
    },
    "ember": {
        "light": ["#ec9660", "#d97038", "#c05a20", "#a5470f", "#833508"],
        "dark": ["#f0a476", "#e07a41", "#c95d26", "#ab471c", "#8f3a16"],
    },
}


def theme_colors(theme: str, mode: str) -> dict[str, str]:
    """Complete color dict for one theme+mode: shared neutrals + the theme's
    validated marks. ``accent`` (UI chrome: tab underline, insight border)
    follows the series hue. Carries ``theme``/``mode`` so chart code can look
    up the categorical slots and the theme's sequential ramp."""
    colors = dict(_NEUTRALS[mode])
    colors.update(THEMES[theme][mode])
    colors["accent"] = colors["series"]
    colors["theme"] = theme
    colors["mode"] = mode
    return colors


# Rule fallback: keyword hints from the business context and column names.
# Checked in order; first hit wins (deterministic).
_THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "forest": (
        "grocer", "farm", "agri", "organic", "garden", "produce", "food",
        "health", "pharma", "eco", "sustain", "nature", "outdoor",
    ),
    "ember": (
        "retail", "store", "shop", "restaurant", "cafe", "coffee", "bakery",
        "hospitality", "hotel", "fashion", "beverage", "consumer", "cruise",
    ),
}


def select_theme_rules(
    business_context: str | None, column_names: tuple[str, ...] | list[str] = ()
) -> str:
    """Deterministic theme pick for when there is no LLM choice."""
    text = " ".join([business_context or "", *map(str, column_names)]).lower()
    for theme, keywords in _THEME_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return theme
    return DEFAULT_THEME
