"""Dashboard: how do packaged foods sold in Lebanon compare with France?

    python -m dashboard.app     then open http://127.0.0.1:8050

Reads only the warehouse views (read-only), through dashboard/queries.py.
"""
from __future__ import annotations

import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from dashboard import queries as q

COLORS = {"Lebanon": "#E69F00", "France": "#0072B2"}     # Okabe-Ito orange and blue (colorblind-safe)
GRADE_COLORS = {"a": "#038141", "b": "#85BB2F", "c": "#FECB02", "d": "#EE8100", "e": "#E63E11",
                "unknown": "#BDBDBD"}                    # official Nutri-Score colors; letters shown on bars
METRIC_LABEL = {"sugar": "Sugar", "salt": "Salt"}
FONT = dict(family="Segoe UI, Arial, sans-serif", size=15, color="#222")
PAGE = {"maxWidth": "1100px", "margin": "0 auto", "padding": "16px", "fontFamily": FONT["family"],
        "color": FONT["color"], "backgroundColor": "white"}
NOTE = {"fontSize": "14px", "color": "#555"}


def label(category: str) -> str:
    return category.replace("-", " ").capitalize()


def base_layout(fig: go.Figure, title: str, **kw) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=19)), font=FONT,
                      plot_bgcolor="white", paper_bgcolor="white", legend_title_text="",
                      margin=dict(l=70, r=20, t=70, b=70), **kw)
    fig.update_xaxes(showline=True, linecolor="#888")
    fig.update_yaxes(gridcolor="#e5e5e5", zeroline=False)
    return fig


# ---------- charts ----------
def comparison_figure(metric: str) -> go.Figure:
    df = q.category_comparison(metric)
    name = METRIC_LABEL[metric]
    fig = go.Figure()
    ticks = {}
    for cat, part in df.groupby("study_category", sort=False):
        n = dict(zip(part["country"], part["n"]))
        ticks[cat] = f"{label(cat)}<br><span style='font-size:12px'>n: LB {n.get('Lebanon', 0):,} · " \
                     f"FR {n.get('France', 0):,}</span>"
    for country in q.COUNTRIES:
        part = df[df["country"] == country]
        fig.add_bar(name=country, x=part["study_category"], y=part["avg_100g"], marker_color=COLORS[country],
                    customdata=part[["n"]], text=[f"n={n:,}" for n in part["n"]], textposition="inside",
                    insidetextanchor="start", textfont=dict(size=11, color="white"),
                    hovertemplate=f"<b>{country}</b><br>%{{x}}<br>{name}: %{{y:.2f}} g per 100 g"
                                  "<br>n = %{customdata[0]:,} products with a value<extra></extra>")
    fig.update_xaxes(title_text="Food category", tickmode="array",
                     tickvals=list(ticks), ticktext=list(ticks.values()))
    fig.update_yaxes(title_text=f"Average {name.lower()} (g per 100 g)")
    return base_layout(fig, f"Average {name.lower()} per 100 g: Lebanon vs France", barmode="group",
                       height=480)


def not_compared_note(metric: str):
    df = q.not_compared(metric)
    if df.empty:
        return html.P(f"All 6 categories have enough {metric} values to compare.", style=NOTE)
    items = [html.Li(f"{label(r.study_category)}: {r.reason} (Lebanon {r.n_lebanon}, France {r.n_france:,})")
             for r in df.itertuples()]
    return html.Div([html.P(f"Not compared for {metric} (need at least {q.MIN_COMPARABLE} products "
                            "with a value in each country):", style={**NOTE, "marginBottom": "4px"}),
                     html.Ul(items, style={**NOTE, "marginTop": 0})])


def nutriscore_figure(category: str) -> go.Figure:
    df = q.nutriscore_distribution(category)
    fig = go.Figure()
    for grade in q.GRADES:
        part = df[df["grade"] == grade]
        unknown = grade == "unknown"
        fig.add_bar(
            name="No Nutri-Score" if unknown else grade.upper(), y=part["country"], x=part["pct"],
            orientation="h", customdata=part[["n_products"]],
            marker=dict(color=GRADE_COLORS[grade], line=dict(color="white", width=1),
                        pattern=dict(shape="/" if unknown else "", fgcolor="#777")),
            text=[(f"No score {p:.0f}%" if unknown else f"{grade.upper()} {p:.0f}%") if p >= 6 else ""
                  for p in part["pct"]],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(size=13, color="black" if grade in ("b", "c", "unknown") else "white"),
            hovertemplate="<b>%{y}</b><br>" + ("No Nutri-Score" if unknown else f"Grade {grade.upper()}")
                          + ": %{x:.1f}% (%{customdata[0]:,} products)<extra></extra>")
    fig.update_xaxes(title_text="Share of products in the category (%)", range=[0, 100], ticksuffix="%")
    fig.update_yaxes(title_text="", categoryorder="array", categoryarray=list(reversed(q.COUNTRIES)))
    return base_layout(fig, f"Nutri-Score grades in {label(category).lower()}", barmode="stack",
                       height=330, legend=dict(orientation="h", y=-0.35, traceorder="normal"))


def counts_figure() -> go.Figure:
    df = q.category_counts()
    fig = go.Figure()
    for country in q.COUNTRIES:
        part = df[df["country"] == country]
        fig.add_bar(name=country, x=[label(c) for c in part["study_category"]], y=part["n"],
                    marker_color=COLORS[country], text=[f"{n:,}" for n in part["n"]], textposition="outside",
                    hovertemplate=f"<b>{country}</b><br>%{{x}}: %{{y:,}} products with a sugar value"
                                  "<extra></extra>")
    fig.add_hline(y=q.MIN_COMPARABLE, line_dash="dash", line_color="#333",
                  annotation_text=f"minimum {q.MIN_COMPARABLE} per country to compare",
                  annotation_position="top left", annotation_font_size=13)
    fig.update_xaxes(title_text="Food category")
    fig.update_yaxes(title_text="Products with a sugar value (log scale)", type="log")
    return base_layout(fig, "How many products have a sugar value?", barmode="group", height=450)


# ---------- page ----------
def missing_page():
    return html.Div([html.H1("Lebanon vs France: packaged foods"),
                     html.P("Warehouse not found. Run: python run_pipeline.py",
                            style={"fontSize": "18px", "color": "#B00020", "fontWeight": "bold"})], style=PAGE)


def footnote():
    t = q.totals()
    p = t["products"]
    return html.P([f"Products loaded (latest load): Lebanon {p['Lebanon']:,}, France {p['France']:,}. ",
                   f"{t['lebanon_other']:,} Lebanese products have no study category ('other') and are not "
                   "in the charts. France includes only the 6 study categories."], style=NOTE)


def serve_layout():
    """Built on every page load, so the page notices when the warehouse appears or is rebuilt."""
    if not q.warehouse_exists():
        return missing_page()
    dropdown = {"width": "260px", "fontSize": "15px"}
    return html.Div(style=PAGE, children=[
        html.H1("Lebanon vs France: packaged foods", style={"marginBottom": "4px"}),
        html.P("How do packaged foods sold in Lebanon compare with France in sugar, salt and Nutri-Score, "
               "by food category? Data: Open Food Facts.", style={"fontSize": "17px", "marginTop": 0}),

        html.H2("1. Sugar and salt per category", style={"fontSize": "21px", "marginTop": "28px"}),
        html.Label("Nutrient", htmlFor="metric"),
        dcc.Dropdown(id="metric", options=[{"label": v, "value": k} for k, v in METRIC_LABEL.items()],
                     value="sugar", clearable=False, style=dropdown),
        dcc.Graph(id="comparison"),
        html.P("Averages only count products that have a value. n = number of those products.", style=NOTE),
        html.Div(id="not-compared"),

        html.H2("2. Nutri-Score grades", style={"fontSize": "21px", "marginTop": "28px"}),
        html.Label("Category", htmlFor="category"),
        dcc.Dropdown(id="category", options=[{"label": label(c), "value": c} for c in q.STUDY_CATEGORIES],
                     value=q.STUDY_CATEGORIES[0], clearable=False, style=dropdown),
        dcc.Graph(id="nutriscore"),
        html.P("Grey striped part: products with no Nutri-Score. Many Lebanese products have none, "
               "so compare the graded parts with care.", style=NOTE),

        html.H2("3. Is there enough data?", style={"fontSize": "21px", "marginTop": "28px"}),
        dcc.Graph(figure=counts_figure()),
        html.P("Log scale: France has thousands of products per category, Lebanon only tens.", style=NOTE),

        html.Hr(),
        footnote(),
    ])


app = Dash(__name__, title="Lebanon vs France: packaged foods", suppress_callback_exceptions=True)
app.layout = serve_layout


@app.callback(Output("comparison", "figure"), Output("not-compared", "children"), Input("metric", "value"))
def update_comparison(metric):           # callback 1
    return comparison_figure(metric), not_compared_note(metric)


@app.callback(Output("nutriscore", "figure"), Input("category", "value"))
def update_nutriscore(category):         # callback 2
    return nutriscore_figure(category)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
