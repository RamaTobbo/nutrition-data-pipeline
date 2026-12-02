"""Dashboard: how do packaged foods sold in Lebanon compare with France?

    python -m dashboard.app     then open http://127.0.0.1:8050

Reads the warehouse read-only through dashboard/queries.py. This file only builds the
layout and the figures; every number comes from a function in queries.py.
Page styles: dashboard/assets/style.css (Dash serves the assets folder automatically).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from dashboard import queries as q
from dashboard import theme as t
from dashboard.queries import label

# ---------- colours: all from dashboard/theme.py ----------
COLORS = t.COUNTRY                       # Lebanon peach-orange, France lavender-purple, USA navy
# Brighter Nutri-Score colours (official order and meaning). Some pairs are close for colour-blind
# readers (B/C, D/E), so every segment carries its letter and segments are separated by white gaps.
GRADE_COLORS, GRADE_TEXT = t.NUTRISCORE, t.NUTRISCORE_TEXT
INK, MUTED, GRID = t.COLORS["text"], t.COLORS["muted"], t.COLORS["grid"]
WHITE, CLEAR = t.UI["surface"], t.TRANSPARENT
HISTORY_COLOR, QUARANTINE_COLOR = t.COLORS["history"], t.COLORS["quarantine"]
METRIC_LABEL = {"sugar": "Sugar", "salt": "Salt"}
STAT_LABEL = {"median": "Median", "mean": "Mean"}

# Poppins / Nunito when installed, else the system UI font (no web-font download)
FONT_FAMILY = 'Poppins, Nunito, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'

# ---------- one Plotly template for every figure ----------
_axis = dict(showline=False, zeroline=False, gridcolor=GRID, linecolor=GRID, ticks="",
             tickfont=dict(size=13, color=MUTED), title=dict(font=dict(size=13, color=MUTED), standoff=8),
             automargin=True)
pio.templates["nutrition"] = go.layout.Template(layout=dict(
    font=dict(family=FONT_FAMILY, size=13, color=INK),
    paper_bgcolor=CLEAR, plot_bgcolor=CLEAR,
    xaxis={**_axis, "showgrid": False}, yaxis=_axis,
    legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", title_text="",
                font=dict(size=13, color=INK), itemclick="toggle"),
    margin=dict(l=8, r=8, t=36, b=8),
    hoverlabel=dict(font=dict(family=FONT_FAMILY, size=13, color=INK), bgcolor=WHITE,
                    bordercolor=t.UI["control-border"]),
    bargap=0.35, bargroupgap=0.08, barcornerradius=10,    # rounded, flat bars everywhere
))
# Figure heights (px). Each dcc.Graph gets style height = its figure height, so its panel knows how
# tall the chart is and the chart can never spill over the next card.
HEIGHT = {"comparison": 420, "nutriscore": 250, "counts": 380, "donut": 200, "glance": 380}
HISTORY_HEIGHT = 280
# Bar charts animate between states (Median/Mean, nutrient, category)
TRANSITION = {"duration": 500, "easing": "cubic-in-out"}
# Value labels on the bars: dark, bold, 13 px. Drawn as SVG text with no filter, so the glow never blurs them.
VALUE_FONT = dict(size=13, color=INK, weight="bold")


def bar_marker(country: str) -> dict:
    """Pastel fill with a 2 px outline in the country's line colour (the glow uses that colour too)."""
    return dict(color=COLORS[country], line=dict(color=t.COUNTRY_LINE[country], width=2))


def tooltip(color: str) -> dict:
    """White tooltip with a border in the series colour."""
    return dict(bgcolor=WHITE, bordercolor=color, font=dict(family=FONT_FAMILY, size=13, color=INK))
TEMPLATE = "nutrition"

# only the download button stays; the modebar shows on hover (Plotly's default)
GRAPH_CONFIG = {"displaylogo": False, "responsive": True,
                "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
                                           "autoScale2d", "resetScale2d", "hoverClosestCartesian",
                                           "hoverCompareCartesian", "toggleSpikelines", "toggleHover",
                                           "resetViews", "sendDataToCloud",
                                           "sendChartToCloud"]}     # 'Share chart...' (uploads to Plotly Cloud)


def styled(fig: go.Figure, height: int, **kw) -> go.Figure:
    fig.update_layout(template=TEMPLATE, height=height, **kw)
    return fig


def tick_text(cat: str, n: dict) -> str:
    return (f"{label(cat)}<br><span style='font-size:11px;color:{MUTED}'>n: LB {n.get('Lebanon', 0):,}"
            f" · FR {n.get('France', 0):,}</span>")


def callout(text: str):
    """Takeaway sentence; only the key number (first % or 'N of M') in bold."""
    m = re.search(r"\d[\d,.]*%|\d+ of \d+", text)
    if not m:
        return [text]
    return [text[:m.start()], html.B(m.group()), text[m.end():]]


def howto(*paragraphs):
    return html.Details([html.Summary("How to read this chart"), *[html.P(p) for p in paragraphs]],
                        className="howto")


# ---------- section 1 ----------
def comparison_figure(stats: pd.DataFrame, usda: pd.DataFrame, metric: str, statistic: str,
                      order: list[str]) -> go.Figure:
    """stats: apply_min_rule(summarise(...)); usda: usda_reference(...)."""
    name, stat = METRIC_LABEL[metric], STAT_LABEL[statistic]
    shown = [c for c in order if c in set(stats.loc[stats["comparable"], "study_category"])]
    df = stats[stats["study_category"].isin(shown)]
    ticks = {label(c): tick_text(c, dict(zip(part["country"], part["n"])))
             for c in shown for part in [df[df["study_category"] == c]]}
    fig = go.Figure()
    label_bars = []        # added after both real bars, so the bar trace order stays Lebanon, France
    for country in q.COUNTRIES:
        part = df[df["country"] == country].set_index("study_category").reindex(shown).reset_index()
        x = [label(c) for c in part["study_category"]]
        hover = (f"<b>{country}</b> · %{{x}}<br>{stat} {name.lower()}: %{{y:.2f}} g per 100 g"
                 "<br>n = %{customdata[0]:,} products with a value")
        error = None
        if statistic == "mean":
            hover += "<br>95% CI of the mean: %{customdata[1]:.2f} – %{customdata[2]:.2f}"
            error = dict(type="data", array=part["ci_high"] - part["mean"], arrayminus=part["mean"] - part["ci_low"],
                         color=INK, thickness=1.2, width=4)
        fig.add_bar(name=country, x=x, y=part[statistic], offsetgroup=country, error_y=error,
                    marker=bar_marker(country), hoverlabel=tooltip(t.COUNTRY_LINE[country]),
                    # value on top of the bar; with error bars it goes above the whisker (label bars below)
                    text=None if error else [f"{v:.1f}" for v in part[statistic]],
                    textposition="outside", cliponaxis=False, textfont=VALUE_FONT,
                    customdata=part[["n", "ci_low", "ci_high"]], hovertemplate=hover + "<extra></extra>")
        if error:
            # transparent bar in the same slot, reaching the top of the whisker: its outside label
            # sits just above the error bar instead of on it
            label_bars.append(dict(x=x, y=part["ci_high"], offsetgroup=country, showlegend=False,
                                   hoverinfo="skip", marker=dict(color=CLEAR, line=dict(width=0)),
                                   text=[f"{v:.1f}" for v in part["mean"]], textposition="outside",
                                   cliponaxis=False, textfont=VALUE_FONT))
    for bar in label_bars:
        fig.add_bar(**bar)
    us = usda.set_index("study_category").reindex(shown).dropna(subset=[statistic]).reset_index()
    if not us.empty:
        fig.add_scatter(name="USA (USDA)", x=[label(c) for c in us["study_category"]], y=us[statistic],
                        mode="markers", customdata=us[["n"]],
                        marker=dict(symbol="diamond", size=14, color=COLORS["USA"], line=dict(color=WHITE, width=2)),
                        hoverlabel=tooltip(COLORS["USA"]),
                        hovertemplate=f"<b>USA (USDA)</b> · %{{x}}<br>{stat} {name.lower()}: %{{y:.2f}} g per 100 g"
                                      "<br>n = %{customdata[0]:,} US branded foods<extra></extra>")
    fig.update_xaxes(tickmode="array", tickvals=list(ticks), ticktext=list(ticks.values()),
                     categoryorder="array", categoryarray=list(ticks))
    fig.update_yaxes(title_text=f"{stat} {name.lower()} (g per 100 g)", rangemode="tozero")
    return styled(fig, HEIGHT["comparison"], barmode="group", transition=TRANSITION)


def not_compared_note(comparison: pd.DataFrame, metric: str, order: list[str]):
    df = q.not_compared_from(comparison, metric, order)
    if df.empty:
        return html.P(f"All 6 categories have enough {metric} values to compare.", className="note")
    items = [html.Li(f"{label(r.study_category)}: {r.reason} (Lebanon {r.n_lebanon:,}, France {r.n_france:,})")
             for r in df.itertuples()]
    return html.Div([f"Not compared for {metric} (need at least {q.MIN_COMPARABLE} products with a value "
                     "in each country):", html.Ul(items)], className="note")


# ---------- section 2 ----------
def nutriscore_figure(dist: pd.DataFrame, category: str, include_unknown: bool) -> go.Figure:
    df = q.nutriscore_shares(dist, include_unknown)
    n = df.groupby("country")["n_total"].first().to_dict()
    ylab = {c: f"{c} (n={n.get(c, 0):,})" for c in q.COUNTRIES}
    df["y"] = df["country"].map(ylab)
    fig = go.Figure()
    for grade in (q.GRADES if include_unknown else q.GRADES[:5]):
        part = df[df["grade"] == grade]
        unknown = grade == "unknown"
        short = "No score" if unknown else grade.upper()
        fig.add_bar(
            name="No Nutri-Score" if unknown else grade.upper(), y=part["y"], x=part["pct"],
            orientation="h", customdata=part[["n_products"]], hoverlabel=tooltip(GRADE_COLORS[grade]),
            marker=dict(color=GRADE_COLORS[grade], line=dict(color=WHITE, width=2),
                        pattern=dict(shape="/" if unknown else "", fgcolor=MUTED)),
            # letter on every segment >= 2.5% (colour is never the only cue), % when there is room
            text=[(f"{short} {p:.0f}%" if p >= 9 else (short if p >= 2.5 and not unknown else ""))
                  for p in part["pct"]],
            textposition="inside", insidetextanchor="middle", textangle=0,
            textfont=dict(size=13, color=GRADE_TEXT[grade], weight="bold"),
            hovertemplate="<b>%{y}</b><br>" + ("No Nutri-Score" if unknown else f"Grade {grade.upper()}")
                          + ": %{x:.1f}% (%{customdata[0]:,} products)<extra></extra>")
    what = "all products" if include_unknown else "graded products (A–E)"
    fig.update_xaxes(title_text=f"Share of {what} in {label(category).lower()} (%)", range=[0, 100],
                     ticksuffix="%", showgrid=True)
    fig.update_yaxes(title_text="", categoryorder="array", showgrid=False,
                     categoryarray=[ylab[c] for c in reversed(q.COUNTRIES)], tickfont=dict(size=13))
    # Animated only without the striped "no score" part: Plotly crashes when it animates a bar that has a
    # pattern fill ("e.classed is not a function" in its pattern code), so that view switches instantly.
    motion = {} if include_unknown else {"transition": TRANSITION}
    return styled(fig, HEIGHT["nutriscore"], barmode="stack", legend=dict(traceorder="normal"), **motion)


# ---------- section 3 ----------
def counts_figure(stats: pd.DataFrame, metric: str, order: list[str]) -> go.Figure:
    name = METRIC_LABEL[metric].lower()
    fig = go.Figure()
    for country in q.COUNTRIES:
        part = stats[stats["country"] == country].set_index("study_category")["n"].reindex(order).fillna(0)
        # a label just above a bar that stops below the dashed line would sit on the line: put it inside
        inside = [5 <= v < q.MIN_COMPARABLE for v in part]
        fig.add_bar(name=country, x=[label(c) for c in order], y=part.where(part > 0),
                    marker=bar_marker(country), hoverlabel=tooltip(t.COUNTRY_LINE[country]),
                    text=[f"{int(v):,}" for v in part], cliponaxis=False,
                    textposition=["inside" if i else "outside" for i in inside], insidetextanchor="end",
                    insidetextfont=VALUE_FONT,                   # dark labels: the pastel fills are light
                    outsidetextfont=VALUE_FONT,
                    hovertemplate=f"<b>{country}</b><br>%{{x}}: %{{y:,}} products with a {name} value<extra></extra>")
    fig.add_hline(y=q.MIN_COMPARABLE, line_dash="dash", line_color=t.COLORS["threshold"], line_width=1.2)
    # the line is named in the legend: a text label on it would be hidden behind the bars
    fig.add_scatter(x=[None], y=[None], mode="lines", line=dict(dash="dash", color=t.COLORS["threshold"], width=1.2),
                    name=f"Minimum {q.MIN_COMPARABLE} per country to compare", hoverinfo="skip")
    # Log-axis ranges are in log10 units: [0, log10(max) + 0.3] = from 1 to ~2x the largest bar.
    top = max(float(stats["n"].max()) if len(stats) else 1.0, q.MIN_COMPARABLE)
    fig.update_xaxes(categoryorder="array", categoryarray=[label(c) for c in order])
    fig.update_yaxes(title_text=f"Products with a {name} value (log)", type="log",
                     range=[0, math.log10(top) + 0.3], dtick=1)
    return styled(fig, HEIGHT["counts"], barmode="group", transition=TRANSITION)


def data_gaps_note(k: dict):
    cov = k["coverage"]
    if cov["pct_no_tags"] is None:
        tags = "Open Food Facts category tags are not available (staging file not found)"
    else:
        tags = (f"{cov['pct_no_tags']:.1f}% of Lebanese products ({cov['no_tags']:,} of {cov['total']:,}) "
                "have no category in Open Food Facts")
    return html.P([html.B("Data gaps: ", style={"color": INK}),
                   f"{tags}, only {cov['pct_in_study']:.1f}% ({cov['in_study']:,}) fall in the 6 compared "
                   f"categories, and {k['pct_lebanon_no_score']:.1f}% have no Nutri-Score. The Lebanese results "
                   "therefore describe a small part of the Lebanese products in Open Food Facts."],
                  className="note")


# ---------- donut: where are the Lebanese products? ----------
# Lavender / sky blue: white 3 px gaps between slices and a labelled legend.
DONUT = {s: (name, t.DONUT[s]) for s, name in [("compared", "In the 6 compared categories"),
                                               ("tagged_other", "Tagged, outside the 6"),
                                               ("no_tags", "No category tags"),
                                               ("outside", "Outside the 6 categories")]}


def donut_figure(shares: pd.DataFrame) -> go.Figure:
    names = [DONUT[s][0] for s in shares["slice"]]
    fig = go.Figure(go.Pie(labels=names, values=shares["n"], hole=0.68, sort=False, direction="clockwise",
                           marker=dict(colors=[DONUT[s][1] for s in shares["slice"]], line=dict(color=WHITE, width=3)),
                           textinfo="none", customdata=shares["pct"], hoverlabel=tooltip(t.COLORS["compared"]),
                           hovertemplate="%{label}<br>%{value:,} products (%{customdata:.1f}%)<extra></extra>"))
    compared = shares.loc[shares["slice"] == "compared", "pct"].iloc[0]
    fig.add_annotation(text=f"<b style='font-size:30px;color:{t.COLORS['donut-centre']}'>{compared:.1f}%</b><br>"
                            f"<span style='color:{MUTED}'>compared</span>", showarrow=False, x=0.5, y=0.5,
                       font=dict(size=13, color=INK))
    return styled(fig, HEIGHT["donut"], showlegend=False, margin=dict(l=0, r=0, t=0, b=0))


def donut_legend(shares: pd.DataFrame):
    return html.Ul([html.Li([html.Span(className="swatch", style={"background": DONUT[r.slice][1]}),
                             html.Span(DONUT[r.slice][0], className="legend-name"),
                             html.Span(f"{r.n:,} · {r.pct:.1f}%", className="legend-value")])
                    for r in shares.itertuples()], className="donut-legend")


# ---------- "At a glance": % difference Lebanon vs France ----------
def glance_figure(glance: dict, statistic: str, order: list[str]) -> go.Figure:
    """Diverging dot chart: one row per category, panels Sugar | Salt, x = (LB - FR) / FR * 100.

    In each panel the traces are always, in this order: Lebanon higher, France higher, not
    comparable (empty ones get a single blank point) - style.css glows them by position."""
    stat = STAT_LABEL[statistic]
    labels = [label(c) for c in order]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.07,
                        subplot_titles=[METRIC_LABEL[m] for m in q.METRICS])
    groups = [("Lebanon higher", "Lebanon"), ("France higher", "France")]
    for col, metric in enumerate(q.METRICS, start=1):
        df = glance[metric].set_index("study_category").reindex(order).dropna(subset=["n_lb"]).reset_index()
        df["y"] = df["study_category"].map(label)
        ok = df[df["comparable"]]
        for (name, country), part in zip(groups, [ok[ok["pct"] > 0], ok[ok["pct"] <= 0]]):
            data = part if len(part) else pd.DataFrame({c: [None] for c in df.columns})
            fig.add_scatter(
                x=data["pct"], y=data["y"], mode="markers", name=name, legendgroup=name, showlegend=col == 1,
                marker=dict(size=13, color=COLORS[country], line=dict(color=t.COUNTRY_LINE[country], width=2)),
                error_x=dict(type="data", array=data["ci_high"] - data["pct"], arrayminus=data["pct"] - data["ci_low"],
                             color=t.COUNTRY_LINE[country], thickness=1.5, width=5),
                hoverlabel=tooltip(t.COUNTRY_LINE[country]),
                customdata=data[["lb", "fr", "ci_low", "ci_high", "n_lb", "n_fr"]],
                hovertemplate=(f"<b>%{{y}}</b> · {METRIC_LABEL[metric].lower()} ({stat.lower()})<br>"
                               "Lebanon: %{customdata[0]:.2f} g · France: %{customdata[1]:.2f} g per 100 g<br>"
                               "Difference: %{x:+.0f}% (95% CI %{customdata[2]:+.0f}% to %{customdata[3]:+.0f}%)<br>"
                               "n: Lebanon %{customdata[4]:,} · France %{customdata[5]:,}<extra></extra>"),
                row=1, col=col)
        bad = df[~df["comparable"]]
        bad = bad if len(bad) else pd.DataFrame({c: [None] for c in df.columns})
        fig.add_scatter(
            x=[0 if r is not None else None for r in bad["reason"]], y=bad["y"], mode="markers+text",
            name="Not comparable", legendgroup="nc", showlegend=col == 1,
            marker=dict(symbol="circle-open", size=12, color=MUTED, line=dict(width=2)),
            text=[f"not comparable ({r})" if r else "" for r in bad["reason"]], textposition="middle right",
            textfont=dict(size=12, color=MUTED), cliponaxis=False, hoverlabel=tooltip(MUTED),
            customdata=bad[["n_lb", "n_fr", "reason"]],
            hovertemplate=("<b>%{y}</b> · not comparable<br>%{customdata[2]} (need at least "
                           f"{q.MIN_COMPARABLE} per country)<br>"
                           "n: Lebanon %{customdata[0]} · France %{customdata[1]:,}<extra></extra>"),
            row=1, col=col)
        fig.add_vline(x=0, line=dict(color=t.COLORS["threshold"], width=1.5, dash="dash"), row=1, col=col)
        fig.add_annotation(x=0, y=1, xref=f"x{'' if col == 1 else col}", yref="paper", yanchor="bottom",
                           text="same as France", showarrow=False, font=dict(size=11, color=MUTED))
        fig.update_xaxes(ticksuffix="%", zeroline=False, showgrid=True, row=1, col=col,
                         title_text=f"% difference, Lebanon vs France ({stat.lower()})")
    # panel titles on the left, so they never collide with the "same as France" label at x = 0
    for ann, domain in zip(fig.layout.annotations[:2], (fig.layout.xaxis.domain, fig.layout.xaxis2.domain)):
        ann.update(x=domain[0], xanchor="left", y=1.08, font=dict(size=14, color=INK))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)), showgrid=False)
    return styled(fig, HEIGHT["glance"], margin=dict(t=70), transition=TRANSITION,
                  legend=dict(orientation="h", x=0, y=-0.22, yanchor="top"))


def rules_figure(rules: pd.DataFrame) -> go.Figure:
    """'Why rows were quarantined': one horizontal bar per rule, largest on top."""
    names = [rule_label(r) for r in rules["rule"]]
    fig = go.Figure(go.Bar(
        x=rules["n"], y=names, orientation="h", name="Rows failing the rule",
        marker=dict(color=t.COLORS["rules"], line=dict(color=t.COLORS["rules-line"], width=2)),
        text=[f"{n:,}" for n in rules["n"]], textposition="outside", cliponaxis=False, textfont=VALUE_FONT,
        hoverlabel=tooltip(t.COLORS["rules-line"]), customdata=rules[["description"]],
        hovertemplate="<b>%{y}</b><br>%{x:,} product rows<br>%{customdata[0]}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(names)), showgrid=False)
    fig.update_xaxes(title_text="Product rows failing the rule", showgrid=True,
                     range=[0, max(rules["n"].max(), 1) * 1.18])
    return styled(fig, rules_height(rules), showlegend=False, bargap=0.35, margin=dict(t=10, r=20))


def rule_label(check_name: str) -> str:
    """'sugars_le_carbohydrates' -> 'sugars ≤ carbohydrates', 'barcode_format' -> 'barcode format'."""
    return check_name.replace("_le_", " ≤ ").replace("_", " ")


def rules_height(rules: pd.DataFrame) -> int:
    return 90 + 42 * max(len(rules), 1)


def rules_block(qr: dict, kpis: dict):
    """Section 4 sub-block: the rule bars and, beside them, the latest run's warning checks."""
    rules, warn = qr["rules"], qr["warn"]
    rows = qr["rows"] or kpis.get("quarantined_products") or 0
    if rules.empty:
        chart = html.P("No product rows were quarantined in the latest quality run.", className="note")
    else:
        chart = html.Div([dcc.Graph(figure=rules_figure(rules), config=GRAPH_CONFIG, className="graph chart-rules",
                                    style={"height": f"{rules_height(rules)}px"})], className="chart-panel")
    # n_failed counts rows for most checks but categories for min_products_per_category: say "failed"
    items = [html.Li([html.B(rule_label(r.check_name)), f": {int(r.n_failed):,} failed" if not r.passed else ": passed",
                      html.Span(r.detail or r.description, className="warn-detail")])
             for r in warn.itertuples()]
    aside = html.Div([html.H4("Warning checks (rows are kept)"),
                      html.Ul(items) if items else html.P("No warning checks in the latest run.")],
                     className="warn-list")
    return html.Div(id="quarantine-rules", className="rules-block", children=[
        html.H3("Why rows were quarantined"),
        html.Div([chart, aside], className="rules-row"),
        html.P(f"A row can fail several rules, so the bars add up to more than the {rows:,} quarantined rows "
               "(latest quality run).", className="note"),
    ])


# ---------- section 4: pipeline history ----------


def _fmt_ts(ts, fmt="%Y-%m-%d %H:%M") -> str:
    return "—" if ts is None or pd.isna(ts) else pd.Timestamp(ts).strftime(fmt)


def _num(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{int(v):,}"


# Spline, with a low smoothing: Plotly's spline overshoots after a big jump, i.e. it draws values that
# never existed. Measured in the browser on the products chart (overshoot beyond the data, in px of a
# ~245 px plot): smoothing 1.0 -> 29 px (12%), 0.6 -> 17 px, 0.3 -> 9 px, 0.1 -> 3 px (about the line's
# own 3 px width), 0 -> straight lines. 0.1 keeps the curve honest.
HISTORY_LINE_SHAPE = "spline"
HISTORY_SMOOTHING = 0.1

def _headroom(values) -> list:
    top = max([float(v) for v in values if pd.notna(v)] or [1.0])
    return [0, top * 1.15]


def _run_axis(fig: go.Figure, labels: list[str]) -> None:
    """Category x-axis with one tick per run: only days that have a run, no empty stretches between.
    Half a slot of padding on each side keeps the first and last markers whole; the time (when a day
    has several runs) goes on a second line so the labels stay horizontal."""
    def two_lines(label: str) -> str:
        parts = label.split(" ")
        return " ".join(parts[:2]) + ("<br>" + " ".join(parts[2:]) if len(parts) > 2 else "")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, showgrid=False,
                     tickmode="array", tickvals=labels, ticktext=[two_lines(lb) for lb in labels], tickangle=0,
                     range=[-0.5, len(labels) - 0.5])


def history_figure(loads: pd.DataFrame) -> go.Figure:
    labels = q.run_labels(loads["at"])
    fig = go.Figure(go.Scatter(
        x=labels, y=loads["products_loaded"], mode="lines+markers", name="Products loaded",
        line=dict(color=HISTORY_COLOR, width=3, shape=HISTORY_LINE_SHAPE, smoothing=HISTORY_SMOOTHING),
        marker=dict(size=9, color=HISTORY_COLOR, line=dict(color=WHITE, width=2)),
        fill="tozeroy", fillcolor=t.HISTORY_FILL, hoverlabel=tooltip(HISTORY_COLOR),
        customdata=list(zip([_fmt_ts(a) for a in loads["at"]], loads["status"],
                            [_num(v) for v in loads["quarantined"]])),
        hovertemplate="<b>%{customdata[0]}</b> UTC<br>Status: %{customdata[1]}<br>"
                      "Products loaded: %{y:,}<br>Quarantined: %{customdata[2]}<extra></extra>"))
    fig.update_yaxes(title_text="Products loaded", range=_headroom(loads["products_loaded"]), tickformat="~s")
    _run_axis(fig, labels)
    return styled(fig, HISTORY_HEIGHT, showlegend=False, margin=dict(t=12))


def quarantine_figure(quarantine: pd.DataFrame) -> go.Figure:
    labels = q.run_labels(quarantine["at"])
    fig = go.Figure(go.Scatter(
        x=labels, y=quarantine["quarantined"], mode="lines+markers", name="Rows quarantined",
        line=dict(color=QUARANTINE_COLOR, width=3, shape=HISTORY_LINE_SHAPE, smoothing=HISTORY_SMOOTHING),
        marker=dict(size=8, color=QUARANTINE_COLOR, line=dict(color=WHITE, width=2)), hoverlabel=tooltip(QUARANTINE_COLOR),
        customdata=[_fmt_ts(a) for a in quarantine["at"]],
        hovertemplate="<b>%{customdata}</b><br>Rows quarantined: %{y:,}<extra></extra>"))
    fig.update_yaxes(title_text="Rows quarantined", range=_headroom(quarantine["quarantined"]), tickformat="~s")
    _run_axis(fig, labels)
    return styled(fig, HISTORY_HEIGHT, showlegend=False, margin=dict(t=12))


def sparkline(x, y, color: str):
    """Tiny line for a KPI tile: no axes, no grid, 40 px. y starts at 0 so small changes look small."""
    fig = go.Figure(go.Scatter(x=list(x), y=list(y), mode="lines+markers", line=dict(color=color, width=2),
                               marker=dict(size=[0] * (len(y) - 1) + [5], color=color), hoverinfo="skip"))
    top = max([v for v in y if pd.notna(v)] or [1])
    fig.update_layout(template=TEMPLATE, height=40, margin=dict(l=0, r=0, t=2, b=2), showlegend=False,
                      xaxis=dict(visible=False), yaxis=dict(visible=False, range=[0, top * 1.1]))
    return dcc.Graph(figure=fig, config={"staticPlot": True}, className="sparkline", style={"height": "40px"})


# ---------- header, KPIs, footer ----------

# ---------- icons: plain text symbols (dash-iconify is not installed), drawn in white ----------
NAV = [("overview", "Overview", "▦"), ("glance", "At a glance", "◑"), ("sugar-salt", "Sugar & salt", "◔"),
       ("nutri-score", "Nutri-Score", "★"), ("coverage", "Data coverage", "◕"),
       ("pipeline", "Pipeline", "↻"), ("quarantine-rules", "Quarantine rules", "⚑\uFE0E")]
NAV_ICON = {key: glyph for key, _, glyph in NAV}
SECTION_TONE = {"glance": "pink", "sugar-salt": "peach", "nutri-score": "pink", "coverage": "sky",
                "pipeline": "lavender"}


def _tile(tone: str, icon: str, title: str, value: str, caption: str, spark_xy=None):
    """Pastel KPI tile: round icon, label, big number in the tile's number colour, caption, sparkline."""
    spark = None
    if spark_xy is not None and len(spark_xy[0]):
        spark = sparkline(*spark_xy, t.TILES[tone]["icon"])
    return html.Div([html.Span(icon, className="kpi-icon"),
                     html.Div(title, className="kpi-label"), html.Div(value, className="kpi-value"),
                     html.Div(caption, className="kpi-caption", title=caption),
                     *([spark] if spark is not None else [])], className=f"kpi tone-{tone}")


def kpi_row(k: dict, history: dict):
    p, cov = k["products"], k["coverage"]
    leb, qua = history["lebanon"], q.visible_history(history, hide_tests=True)["quarantine"]
    if cov["pct_no_tags"] is None:
        no_cat = _tile("pink", "?", "Lebanon: no category", "—", "categories_tags not available")
    else:
        no_cat = _tile("pink", "?", "Lebanon: no category", f"{cov['pct_no_tags']:.1f}%",
                       f"only {cov['pct_in_study']:.1f}% ({cov['in_study']:,} products) in the 6 compared categories")
    usda = "" if k["quarantined_usda"] is None else f"+ {k['quarantined_usda']:,} USDA rows"
    return html.Div([
        _tile("lavender", "▤", "Lebanese products", f"{p['Lebanon']:,}", f"France: {p['France']:,}",
              (leb["at"], leb["products"])),
        no_cat,
        _tile("peach", "★", "Lebanon: no Nutri-Score", f"{k['pct_lebanon_no_score']:.1f}%",
              f"{k['lebanon_no_score']:,} of {k['lebanon_total']:,}"),
        _tile("sky", "⚑︎", "Quarantined (latest run)",
              "—" if k["quarantined_products"] is None else f"{k['quarantined_products']:,}", usda,
              (qua["at"], qua["quarantined"])),
    ], className="kpis")


def sidebar():
    """Fixed lavender sidebar; links scroll to the sections (assets/nav.js highlights the active one)."""
    links = [html.A([html.Span(glyph, className="nav-icon"), text], href=f"#{key}",
                    className="nav-link active" if i == 0 else "nav-link")
             for i, (key, text, glyph) in enumerate(NAV)]
    return html.Nav([html.Div([html.Span("\U0001F957", className="brand-icon"), "Food Compare"], className="brand"),
                     html.Div(links, className="nav")], className="sidebar")


def topbar(k: dict):
    source = {"run_log": "latest successful pipeline run", "load_log": "latest warehouse load"}.get(
        k["last_updated_source"], "")
    pill = html.Div(["Last updated ", html.B(_fmt_ts(k["last_updated"], "%Y-%m-%d"))], className="pill",
                    title=f"{_fmt_ts(k['last_updated'])} UTC, {source}" if source else "")
    return html.Div([html.H1("Packaged foods dashboard"), pill], className="topbar")


def banner():
    return html.Div([
        html.Div([html.H2("Lebanon vs France: packaged foods"),
                  html.P("How do packaged foods sold in Lebanon compare with France in sugar, salt and "
                         "Nutri-Score, by food category?", className="question"),
                  html.P("Data: Open Food Facts · USDA", className="banner-note")], className="banner-text"),
        html.Div("\U0001F957 \U0001F36B \U0001F9C3", className="banner-art", **{"aria-hidden": "true"}),
    ], className="banner")


def section_title(key: str, text: str):
    return html.H2([html.Span(NAV_ICON[key], className=f"section-icon tone-{SECTION_TONE[key]}"), text])


def status_text(status: dict) -> list:
    """The pipeline status line, used by the footer and section 4 (same source: queries.pipeline_status)."""
    if status["source"] == "run_log":
        failed = f" ({status['failed_steps']})" if status["failed_steps"] else ""
        return [html.Span(className=f"status-dot {status['status']}"),
                f"Latest run: {status['status']}{failed}, {_fmt_ts(status['at'])} UTC"]
    if status["source"] == "load_log":
        return [html.Span(className="status-dot"), f"Latest load: {_fmt_ts(status['at'], '%Y-%m-%d')} (no run_log entry)"]
    return [html.Span(className="status-dot"), "No runs recorded yet"]


def footer(status: dict):
    return html.Footer([
        html.Span(["Data: ", html.A("Open Food Facts", href="https://world.openfoodfacts.org", target="_blank"),
                   " · ", html.A("USDA FoodData Central", href="https://fdc.nal.usda.gov", target="_blank")]),
        html.Span("Pipeline runs daily on GitHub Actions"),
        html.Span(status_text(status), id="footer-status"),
    ], className="footer")


# ---------- page ----------
def missing_page():
    return html.Div([sidebar(), html.Main([html.Div([html.H2("Lebanon vs France: packaged foods"),
                                                     html.P("Warehouse not found. Run: python run_pipeline.py",
                                                            className="error")], className="card")],
                                          className="main"), *version_watch(None)], className="shell")


VERSION_POLL_MS = 10_000      # how often the page checks for a new load (only a file stat when nothing changed)


def version_watch(version):
    """The data version the page was built with, and a timer that checks for a newer one.
    When the warehouse changes (a new load), the page reloads itself, so every section is rebuilt
    from the same load: sections built before and after a load are never shown together."""
    return [dcc.Store(id="page-version", data=version), dcc.Store(id="new-version"),
            dcc.Store(id="reload-sink"), dcc.Interval(id="version-poll", interval=VERSION_POLL_MS)]


def history_section(hist: dict, rules=None):
    """Layout of section 4; the charts and summary are filled by update_history (toggle below)."""
    if hist["loads"].empty:
        body = [html.P("No runs recorded yet in run_log or load_log.", className="note")]
    else:
        body = [
            html.Div(dcc.Checklist(id="hide-test-runs", value=["yes"], className="check",
                                   options=[{"label": "Hide test/demo runs", "value": "yes"}]),
                     className="history-controls"),
            html.P(id="history-summary", className="callout"),
            html.Div(className="history-row", children=[
                html.Div([html.H3("Products loaded per successful run"),
                          dcc.Graph(id="history-products", config=GRAPH_CONFIG, className="graph chart-history",
                                    style={"height": f"{HISTORY_HEIGHT}px"})], className="chart-panel"),
                html.Div([html.H3("Rows quarantined per quality run"),
                          dcc.Graph(id="history-quarantine", config=GRAPH_CONFIG,
                                    className="graph chart-quarantine", style={"height": f"{HISTORY_HEIGHT}px"})],
                         className="chart-panel"),
            ]),
            html.P(id="history-note", className="note"),
        ]
    if rules is not None:
        body.append(rules)
    source = {"run_log": "run_log (successful runs)",
              "load_log": "load_log, because run_log has no successful run yet"}.get(hist["source"], "—")
    body.append(howto(
        f"Source: {source}. Each marker is one run, and the x-axis only has the days with a run. Hover for "
        "the exact time, status, products loaded and rows quarantined.",
        "Test/demo runs (hidden by default): runs marked as demo (run_log steps \"_mode\": \"demo\" or a "
        "DEMO MODE pipeline log), and loads made before the first full load that a pipeline log shows with "
        "France restricted to the 6 study categories (earlier loads used all of France, ~1.3M products). "
        "Quality runs on the same input as a hidden load are hidden too. No data is deleted.",
        "When the history comes from load_log, quarantined rows come from quality_log: a load is matched to the "
        "quality run whose 'passed' count equals the rows loaded, and shows '—' when none matches. "
        "quality_log times are the pipeline machine's local time, load times are UTC.",
        "Two charts instead of one chart with two y-axes: the counts differ by a factor of about 100.",
        "Why rows were quarantined: rules from quarantine_products.quarantine_reason (split on ';') of the "
        "latest quality run, or quality_log n_failed when that table is missing. Warning checks only flag rows; "
        "those rows are still loaded."))
    return html.Section(id="pipeline", className="card",
                        children=[section_title("pipeline", "4. Pipeline history"), *body])


def history_summary(view: dict, status: dict) -> list:
    loads = view["loads"]
    head = status_text(status)[1:]          # same words as the footer (without the dot)
    if loads.empty:
        return [*head, ". No runs to show."]
    n = len(loads)
    last = loads.iloc[-1]
    hidden = f"; {view['hidden_loads']} test load{'s' if view['hidden_loads'] != 1 else ''} hidden" \
        if view["hidden_loads"] else ""
    return [*head, ". It loaded ", html.B(f"{int(last['products_loaded']):,}"),
            f" products ({n} load{'s' if n != 1 else ''} shown{hidden})."]


def _control(text: str, html_for: str, control):
    return html.Div([html.Label(text, htmlFor=html_for, className="control-label"), control], className="control")


def serve_layout():
    """Built on every page load, so the page notices when the warehouse appears or is rebuilt."""
    if not q.warehouse_exists():
        return missing_page()
    version, data = q.load_with_version()
    k, hist = data["kpis"], data["history"]
    order = q.category_order(data["comparison"])
    shares = q.donut_shares(k["coverage"])
    return html.Div(className="shell", children=[
        *version_watch(version),
        sidebar(),
        html.Main(className="main", children=[
            topbar(k),
            html.Div(id="overview", className="overview", children=[banner(), kpi_row(k, hist)]),

            html.Section(id="glance", className="card", children=[
                section_title("glance", "At a glance: Lebanon vs France"),
                html.P(id="takeaway-glance", className="callout"),
                html.Div(dcc.Graph(id="glance-chart", config=GRAPH_CONFIG, className="graph chart-glance",
                                   style={"height": f"{HEIGHT['glance']}px"}), className="chart-panel"),
                howto("Each dot is Lebanon's value compared with France's in one category: (Lebanon - France) / "
                      "France x 100. Right of the dashed line (pink): Lebanon is higher; left (blue): France is "
                      "higher. Uses the statistic chosen in section 1 (Median / Mean).",
                      "Bars: 95% bootstrap interval of the % difference (both countries resampled, 2,000 times, "
                      "fixed seed; for groups over 10,000 products the large-sample form of the bootstrap). "
                      f"Grey hollow dot: fewer than {q.MIN_COMPARABLE} products with a value in a country, so "
                      "the category is not compared.",
                      "Percentages on very small amounts can be large (e.g. salt in beverages: 0.00 vs 0.01 g); "
                      "hover a dot for the values in g per 100 g."),
            ]),

            html.Section(id="sugar-salt", className="card", children=[
                section_title("sugar-salt", "1. Sugar and salt per category"),
                html.Div(className="controls", children=[
                    _control("Nutrient", "metric",
                             dcc.Dropdown(id="metric",
                                          options=[{"label": v, "value": k_} for k_, v in METRIC_LABEL.items()],
                                          value="sugar", clearable=False, searchable=False, className="dropdown")),
                    _control("Statistic", "statistic",
                             dcc.RadioItems(id="statistic", value="median", className="segmented",
                                            options=[{"label": STAT_LABEL[s], "value": s} for s in q.STATISTICS])),
                ]),
                html.P(id="takeaway-comparison", className="callout"),
                html.Div(dcc.Graph(id="comparison", config=GRAPH_CONFIG, className="graph chart-countries",
                                   style={"height": f"{HEIGHT['comparison']}px"}), className="chart-panel"),
                html.Div(id="not-compared"),
                howto("Only products that have a value are counted; n (under each category) is the number of those "
                      "products. A category is compared only when both countries have at least "
                      f"{q.MIN_COMPARABLE} products with a value.",
                      "The median is less affected by a few extreme products, which matters for the small Lebanese "
                      "groups. With Mean, error bars show the 95% confidence interval of the mean: bootstrap for "
                      f"groups up to {q.BOOTSTRAP_MAX_N:,} products (all Lebanese and US groups), t-interval for "
                      "the large French groups.",
                      "USA (USDA), navy diamond: branded US foods from USDA FoodData Central, mapped to the same "
                      "categories. A reference point only, not a sample of the same kind as Open Food Facts."),
            ]),

            html.Section(id="nutri-score", className="card", children=[
                section_title("nutri-score", "2. Nutri-Score grades"),
                html.Div(className="controls", children=[
                    _control("Category", "category",
                             dcc.Dropdown(id="category", options=[{"label": label(c), "value": c} for c in order],
                                          value=order[0], clearable=False, searchable=False, className="dropdown")),
                    dcc.Checklist(id="include-unknown", value=[], className="check",
                                  options=[{"label": "Include products with no Nutri-Score", "value": "yes"}]),
                ]),
                html.P(id="takeaway-nutriscore", className="callout"),
                html.Div(dcc.Graph(id="nutriscore", config=GRAPH_CONFIG, className="graph chart-nutriscore",
                                   style={"height": f"{HEIGHT['nutriscore']}px"}), className="chart-panel"),
                howto("By default the shares are among graded products only, so A–E add up to 100%. Tick the "
                      "box to show products with no Nutri-Score as a grey striped part; many Lebanese products "
                      "have none.",
                      "n next to each country is the number of products in the bar. A difference is described only "
                      f"when both countries have at least {q.MIN_COMPARABLE} graded products."),
            ]),

            html.Section(id="coverage", className="card", children=[
                section_title("coverage", "3. Is there enough data?"),
                html.Div(className="donut-row", children=[
                    html.Div(className="donut-block chart-panel", children=[
                        html.H3("Where are the Lebanese products?"),
                        dcc.Graph(figure=donut_figure(shares), config={"displayModeBar": False, "responsive": True},
                                  className="donut chart-donut", style={"height": f"{HEIGHT['donut']}px"}),
                        donut_legend(shares),
                    ]),
                    html.Div(className="donut-text", children=[data_gaps_note(k)]),
                ]),
                html.P(id="takeaway-counts", className="callout"),
                html.Div(dcc.Graph(id="counts", config=GRAPH_CONFIG, className="graph chart-countries",
                                   style={"height": f"{HEIGHT['counts']}px"}), className="chart-panel"),
                howto("Donut: Lebanese products on the latest load. 'No category tags' means categories_tags is "
                      "empty in Open Food Facts (read from the staging file, as the warehouse does not store the "
                      "tags).",
                      "Log scale: each gridline is 10 times the one below. France has tens of thousands of "
                      "products per category, Lebanon only tens.",
                      "Counts follow the nutrient chosen in section 1. Categories are in the same order in every "
                      "chart: by number of French products."),
            ]),

            history_section(hist, rules_block(data["quarantine_rules"], k)),
            footer(q.pipeline_status(k, hist)),
        ]),
    ])


app = Dash(__name__, title="Lebanon vs France: packaged foods", suppress_callback_exceptions=True,
           assets_folder=str(Path(__file__).resolve().parent / "assets"))
app.layout = serve_layout


def _data_for(page_version):
    """load_all() data, but only if it is still the load the page was built with. Otherwise a new
    load arrived since the page was built: don't mix it in, the page reloads within seconds."""
    version, data = q.load_with_version()
    if version != page_version:
        raise PreventUpdate
    return data


@app.callback(Output("new-version", "data"), Input("version-poll", "n_intervals"),
              State("page-version", "data"), prevent_initial_call=True)
def check_version(_, page_version):               # every VERSION_POLL_MS: has a new load arrived?
    try:
        current = q.data_version() if q.warehouse_exists() else None
    except Exception:                             # e.g. the pipeline is writing right now: try again later
        raise PreventUpdate
    if current is None or current == page_version:
        raise PreventUpdate
    return current


app.clientside_callback(                          # a newer version: reload, so every section is rebuilt
    "function(v) { if (v) { window.location.reload(); } return null; }",
    Output("reload-sink", "data"), Input("new-version", "data"), prevent_initial_call=True)


@app.callback(Output("comparison", "figure"), Output("not-compared", "children"),
              Output("takeaway-comparison", "children"), Output("counts", "figure"),
              Output("takeaway-counts", "children"),
              Input("metric", "value"), Input("statistic", "value"), State("page-version", "data"))
def update_comparison(metric, statistic, page_version):          # callback 1: sections 1 and 3
    data = _data_for(page_version)
    order = q.category_order(data["comparison"])
    stats = q.apply_min_rule(q.summarise(data["values"], metric))
    usda = q.usda_reference(data["usda"], metric)
    return (comparison_figure(stats, usda, metric, statistic, order),
            not_compared_note(data["comparison"], metric, order),
            callout(q.comparison_takeaway(stats, metric, statistic)),
            counts_figure(stats, metric, order),
            callout(q.counts_takeaway(stats, metric, order)))


@app.callback(Output("glance-chart", "figure"), Output("takeaway-glance", "children"),
              Input("statistic", "value"), State("page-version", "data"))
def update_glance(statistic, page_version):       # callback: "At a glance" follows the Median/Mean control
    version, data, g = q.glance_with_version(statistic)
    if version != page_version:
        raise PreventUpdate                       # a new load arrived: the page is about to reload
    order = q.category_order(data["comparison"])
    return glance_figure(g, statistic, order), callout(q.glance_takeaway(g["sugar"], g["salt"], statistic))


@app.callback(Output("nutriscore", "figure"), Output("takeaway-nutriscore", "children"),
              Input("category", "value"), Input("include-unknown", "value"), State("page-version", "data"))
def update_nutriscore(category, include, page_version):          # callback 2: section 2
    dist = _data_for(page_version)["nutriscore"]
    dist = dist[dist["study_category"] == category]
    return nutriscore_figure(dist, category, bool(include)), callout(q.nutriscore_takeaway(dist, category))


@app.callback(Output("history-products", "figure"), Output("history-quarantine", "figure"),
              Output("history-summary", "children"), Output("history-note", "children"),
              Input("hide-test-runs", "value"), State("page-version", "data"))
def update_history(hide, page_version):           # callback 3: section 4
    data = _data_for(page_version)
    hist = data["history"]
    view = q.visible_history(hist, hide_tests=bool(hide))
    note = "History grows with each daily run." if len(view["loads"]) < 3 else ""
    if view["hidden_quality"]:
        note = (note + " " if note else "") + (f"{view['hidden_quality']} quality run"
                                               f"{'s' if view['hidden_quality'] != 1 else ''} on test input hidden.")
    return (history_figure(view["loads"]), quarantine_figure(view["quarantine"]),
            history_summary(view, q.pipeline_status(data["kpis"], hist)), note)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
