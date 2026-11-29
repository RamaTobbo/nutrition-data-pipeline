"""Every colour of the dashboard, in one place (pastel "lavender" page, soft pastel charts).

Python code imports from here; dashboard/assets/style.css repeats the same values as CSS
variables in :root (css_variables() lists them). tests/test_dashboard_queries.py checks that the
two agree and that no other dashboard file hard-codes a hex colour.

Accessibility (checked with a colour-vision-deficiency validator, CIE L* and WCAG contrast):
* Countries: bars are pastel fills with a 2 px outline in the card's icon colour.
    Lebanon fill #FFA8C8 (L* 78.1), outline #FF5C9A (L* 62.7)
    France  fill #8CC4F5 (L* 77.1), outline #3B9BEA (L* 61.9)
  In grayscale the two are almost the same (fills 1.0 L* apart, outlines 0.8 apart): a grayscale
  print cannot tell them apart by colour. Colour-blind separation: fills delta E 6.5 (protan, the
  weakest; tritan 20.9, normal vision 16.7), outlines delta E 12.6 (protan; tritan 33.1, normal 29.7).
  Lebanon and France are therefore never told apart by colour alone: every bar has a value label,
  the 2 px coloured outline, the legend names both, and Lebanon is always the left bar of a pair.
* USA diamond #5B4BC4 (L* 40) vs the France fill: delta E 31.7; it also has a 2 px white outline.
* Nutri-Score pastels A-E: B/C are practically identical for protan readers (delta E 2.5) and C/D
  are close even for normal vision (7.1), so the letter on every segment carries the meaning.
  Dark labels (#2E2A47) have a contrast of 6.9:1 or more on all five.
* Donut lavender vs peach: delta E 19.7. History lavender vs apricot: delta E 25.9.
* Glows are drop-shadows below the marks; value labels and axes are drawn without any filter.
"""
from __future__ import annotations

# ---- data colours (same in every chart, legend and callout) ----
COLORS = {
    "lebanon":       "#FFA8C8",   # pastel pink bar fill
    "lebanon-line":  "#FF5C9A",   # its 2 px outline and glow (the pink tile's icon colour)
    "france":        "#8CC4F5",   # pastel blue bar fill
    "france-line":   "#3B9BEA",   # its 2 px outline and glow
    "usa":           "#5B4BC4",   # diamond, 2 px white outline
    "threshold":     "#C9C3E0",   # dashed "minimum 30" line
    "grid":          "#F0EDF8",
    "missing":       "#E7E4F0",   # no category / no score
    "text":          "#2E2A47",
    "muted":         "#7A7594",   # axis text
    "accent":        "#7C5CFF",   # buttons, selected states, focus, callout borders
    "history":       "#9B87F5",   # products loaded per run (line)
    "history-fill":  "#B9A7F2",   # its area, at 0.25 opacity
    "quarantine":    "#FFB27A",   # rows quarantined (line)
    "compared":      "#B9A7F2",   # donut: in the 6 compared categories
    "tagged":        "#FFC48A",   # donut: tagged, outside the 6
    "donut-centre":  "#5B4BC4",   # donut centre number
    "rules":         "#B9A7F2",   # "Why rows were quarantined" bars (pastel lavender)
    "rules-line":    "#9B87F5",   # their 2 px outline and glow
}


def rgba(hex_color: str, alpha: float) -> str:
    """'#B9A7F2', 0.25 -> 'rgba(185,167,242,0.25)'."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# ---- KPI tile pastels: background / icon circle / number colour (fixed values, not data colours) ----
TILES = {
    "lavender": {"bg": "#ECE7FD", "icon": "#7C5CFF", "number": "#5B4BC4"},
    "pink":     {"bg": "#FDE7EE", "icon": "#FF5C9A", "number": "#C2416E"},
    "peach":    {"bg": "#FFF0DC", "icon": "#FF9F43", "number": "#B86A1D"},
    "sky":      {"bg": "#E3F2FD", "icon": "#2F8FEA", "number": "#2B7BB4"},
}

# ---- soft glows (CSS drop-shadows on the Plotly SVG marks), in each series' outline colour ----
GLOW = {
    "lebanon":    rgba(COLORS["lebanon-line"], 0.35),
    "france":     rgba(COLORS["france-line"], 0.35),
    "usa":        rgba(COLORS["usa"], 0.35),
    "nutriscore": rgba(COLORS["accent"], 0.18),   # shared, softer glow under the Nutri-Score bars
    "donut":      rgba(COLORS["compared"], 0.35),
    "history":    rgba(COLORS["history"], 0.35),
    "quarantine": rgba(COLORS["quarantine"], 0.35),
    "rules":      rgba(COLORS["rules-line"], 0.30),
    "lavender":   rgba(TILES["lavender"]["icon"], 0.40),   # sparkline in the lavender tile
    "sky":        rgba(TILES["sky"]["icon"], 0.40),        # sparkline in the sky tile
}
HISTORY_FILL = rgba(COLORS["history-fill"], 0.25)

# ---- page chrome ----
UI = {
    "surface":        "#FFFFFF",   # cards, tooltips, outlines around marks
    "surface-tint":   "#FBF9FF",   # chart panels and cards inside tiles
    "panel-border":   "#EFEAFB",   # 1 px inner border of the chart panels
    "page-bg":        "#F4F1FB",
    "sidebar-from":   "#B9A7F2",
    "sidebar-to":     "#9B87F5",
    "banner-from":    "#E9E3FD",
    "banner-to":      "#FBE4EE",
    "callout-bg":     "#F3EFFE",
    "control-border": "#E3DFF2",
    "footer-bg":      "#ECE7FD",
    "error":          "#B00020",   # "warehouse not found"
}

# Nutri-Score: pastel versions in the official order and meaning (A best ... E worst);
# products with no score use the "missing" grey (striped).
NUTRISCORE = {"a": "#7ED6A6", "b": "#C2E59C", "c": "#FFE08A", "d": "#FFC48A", "e": "#FF9E9E",
              "unknown": COLORS["missing"]}
NUTRISCORE_TEXT = {g: COLORS["text"] for g in NUTRISCORE}       # dark labels on every segment

STATUS = {"success": NUTRISCORE["a"], "failed": NUTRISCORE["e"]}   # footer run-status dot

# Semantic aliases used by the figures
COUNTRY = {"Lebanon": COLORS["lebanon"], "France": COLORS["france"], "USA": COLORS["usa"]}
COUNTRY_LINE = {"Lebanon": COLORS["lebanon-line"], "France": COLORS["france-line"]}
DONUT = {"compared": COLORS["compared"], "tagged_other": COLORS["tagged"], "no_tags": COLORS["missing"],
         "outside": COLORS["missing"]}
TRANSPARENT = "rgba(0,0,0,0)"


def css_variables() -> dict[str, str]:
    """The CSS variables style.css must define in :root, e.g. {'--lebanon': '#FFA8C8', ...}."""
    out = {f"--{k}": v for k, v in COLORS.items()}
    out.update({f"--{k}": v for k, v in UI.items()})
    out.update({f"--status-{k}": v for k, v in STATUS.items()})
    out.update({f"--tile-{name}-{part}": v for name, tile in TILES.items() for part, v in tile.items()})
    out.update({f"--glow-{k}": v for k, v in GLOW.items()})
    return out
