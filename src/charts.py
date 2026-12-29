from __future__ import annotations

from typing import Any
import plotly.graph_objects as go

try:
    from src.prediction import (
        LR_BORDERLINE_HIGH,
        LR_BORDERLINE_LOW,
        PA_BORDERLINE_MARGIN,
    )
except ImportError:
    from prediction import (
        LR_BORDERLINE_HIGH,
        LR_BORDERLINE_LOW,
        PA_BORDERLINE_MARGIN,
    )

# Shared dark-mode colors
TEXT = "#D1D5DB"
MUTED = "#9CA3AF"
GRID = "rgba(255, 255, 255, 0.08)"
COLOR_FAKE = "#E06363"
COLOR_REAL = "#34B38A"
COLOR_BLUE = "#3B82F6"
COLOR_SLATE = "#64748B"


def _base_layout(height: int, margin: dict[str, int]) -> dict[str, Any]:
    """Transparent dark-mode styling reused across every chart."""
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, size=12),
        height=height,
        margin=margin,
    )


def make_score_scale(primary: dict[str, Any]) -> go.Figure:
    """Horizontal Fake <-> Real track matching the model's real score scale."""
    if primary["score_type"] == "probability":
        lo, hi, mid = 0.0, 100.0, 50.0
        b_lo, b_hi = LR_BORDERLINE_LOW * 100, LR_BORDERLINE_HIGH * 100
        raw_x = (primary["prob_real"] or 0.5) * 100
        marker_x = max(lo, min(hi, raw_x))
        label = f"This article ({primary['predicted_class']}: {primary['score_value'] * 100:.0f}%)"
        ticks = ([10, 50, 90], ["Fake style", "Close call", "Real style"])
        hover = f"Real-class probability: {raw_x:.1f}%<extra></extra>"
    else:
        lo, hi, mid = -3.0, 3.0, 0.0
        b_lo, b_hi = -PA_BORDERLINE_MARGIN, PA_BORDERLINE_MARGIN
        raw_x = float(primary["score_value"])
        marker_x = max(lo + 0.08, min(hi - 0.08, raw_x))
        tag = " (off scale)" if abs(raw_x) > 3.0 else ""
        label = f"This article ({raw_x:+.2f}{tag})"
        ticks = ([-2.2, 0.0, 2.2], ["Fake side", "Close call (0)", "Real side"])
        hover = f"Decision margin: {raw_x:+.3f} (not a %)<extra></extra>"

    fig = go.Figure()
    zones = [
        (lo, b_lo, "rgba(224, 99, 99, 0.28)"),
        (b_lo, b_hi, "rgba(148, 163, 184, 0.24)"),
        (b_hi, hi, "rgba(52, 179, 138, 0.28)"),
    ]
    for x0, x1, color in zones:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0.32, y1=0.68, fillcolor=color, line_width=0)

    fig.add_shape(
        type="line", x0=mid, x1=mid, y0=0.25, y1=0.75,
        line=dict(color="rgba(255,255,255,0.45)", width=1.5, dash="dot"),
    )
    fig.add_trace(
        go.Scatter(
            x=[marker_x], y=[0.5], mode="markers+text",
            text=[label], textposition="top center", textfont=dict(color="#F9FAFB", size=12),
            marker=dict(size=16, color="#F9FAFB", line=dict(color="#0E1117", width=2.5)),
            hovertemplate=hover, showlegend=False,
        )
    )
    fig.update_layout(
        **_base_layout(105, dict(l=16, r=16, t=28, b=28)),
        xaxis=dict(range=[lo, hi], tickvals=ticks[0], ticktext=ticks[1],
                   tickfont=dict(color=MUTED, size=12), showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[0, 1.05], visible=False, fixedrange=True),
    )
    return fig


def make_word_impact_chart(primary: dict[str, Any]) -> go.Figure | None:
    """Diverging bar chart of words pushing this article toward Fake or Real."""
    items = (
        primary["contributions"].get("fake_signals", [])[:6]
        + primary["contributions"].get("real_signals", [])[:6]
    )
    if not items:
        return None

    items.sort(key=lambda x: x["contribution"])
    values = [x["contribution"] for x in items]
    pad = (max(abs(v) for v in values) or 0.1) * 1.32

    fig = go.Figure(
        go.Bar(
            x=values,
            y=[x["term"] for x in items],
            orientation="h",
            marker_color=[COLOR_FAKE if v < 0 else COLOR_REAL for v in values],
            text=[f"{v:+.2f}" for v in values],
            textposition="outside",
            textfont=dict(color=MUTED, size=11),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Impact: %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="rgba(255,255,255,0.28)")
    fig.add_annotation(x=-pad * 0.55, y=1.07, xref="x", yref="paper",
                       text="← Pushed toward Fake", showarrow=False, font=dict(color=COLOR_FAKE, size=12))
    fig.add_annotation(x=pad * 0.55, y=1.07, xref="x", yref="paper",
                       text="Pushed toward Real →", showarrow=False, font=dict(color=COLOR_REAL, size=12))

    fig.update_layout(
        **_base_layout(max(260, 34 * len(items) + 84), dict(l=12, r=24, t=40, b=28)),
        bargap=0.34,
        xaxis=dict(range=[-pad, pad], gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED, size=11), fixedrange=True),
        yaxis=dict(automargin=True, tickfont=dict(color=TEXT, size=13), fixedrange=True),
        showlegend=False,
    )
    return fig


def make_model_comparison_chart(metrics: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing Passive Aggressive vs Logistic Regression."""
    labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
    pa = metrics["models"]["passive_aggressive"]
    lr = metrics["models"]["logistic_regression"]

    series = [
        ("Passive Aggressive", pa, COLOR_BLUE),
        ("Logistic Regression", lr, COLOR_SLATE),
    ]
    all_vals: list[float] = []
    fig = go.Figure()

    for name, model_data, color in series:
        vals = [
            model_data["accuracy"] * 100,
            model_data["precision_macro"] * 100,
            model_data["recall_macro"] * 100,
            model_data["f1_macro"] * 100,
        ]
        all_vals.extend(vals)
        fig.add_trace(
            go.Bar(
                name=name, x=labels, y=vals, marker_color=color,
                text=[f"{v:.2f}%" for v in vals], textposition="outside",
                textfont=dict(color=TEXT, size=11),
                hovertemplate=f"{name}<br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            )
        )

    y_floor = max(0, int(min(all_vals)) - 2)
    fig.update_layout(
        **_base_layout(300, dict(l=12, r=12, t=42, b=24)),
        barmode="group", bargap=0.28, bargroupgap=0.1,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        yaxis=dict(range=[y_floor, 100.5], ticksuffix="%", gridcolor=GRID, tickfont=dict(color=MUTED), fixedrange=True),
        xaxis=dict(tickfont=dict(color=TEXT, size=13), fixedrange=True),
    )
    return fig


def make_confusion_matrix_chart(cm: list[list[int]], title: str) -> go.Figure:
    """2x2 dark tile grid (teal = correct predictions, dark red = mistakes)."""
    total = sum(sum(r) for r in cm) or 1
    x_labels = ["Predicted Fake", "Predicted Real"]
    y_labels = ["Actual Fake", "Actual Real"]

    fig = go.Figure(
        go.Heatmap(
            z=[[1, 0], [0, 1]], x=x_labels, y=y_labels,
            xgap=8, ygap=8, zmin=0, zmax=1,
            colorscale=[[0.0, "#462229"], [1.0, "#15473C"]],
            showscale=False, customdata=cm,
            hovertemplate="%{y} | %{x}<br>Articles: %{customdata:,}<extra></extra>",
        )
    )

    cells = [
        (0, 0, cm[0][0], "Correct · Fake"),
        (1, 0, cm[0][1], "Wrong · Missed Fake"),
        (0, 1, cm[1][0], "Wrong · Missed Real"),
        (1, 1, cm[1][1], "Correct · Real"),
    ]
    for col, row, count, desc in cells:
        fig.add_annotation(
            x=x_labels[col], y=y_labels[row], showarrow=False, font=dict(color="#F9FAFB"),
            text=f"<b style='font-size:19px'>{count:,}</b><br><span style='font-size:11px; color:#D1D5DB'>{desc} ({count / total * 100:.1f}%)</span>",
        )

    fig.update_layout(
        **_base_layout(275, dict(l=16, r=16, t=54, b=16)),
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0.02),
        xaxis=dict(tickfont=dict(color=MUTED, size=12), showgrid=False, fixedrange=True),
        yaxis=dict(autorange="reversed", tickfont=dict(color=MUTED, size=12), showgrid=False, fixedrange=True),
    )
    return fig


def make_top_words_chart(items: list[dict[str, Any]], title: str, color: str) -> go.Figure:
    """Horizontal bar chart showing the top 10 learned indicator words."""
    top = items[:10]
    vals = [abs(float(x["weight"])) for x in top]
    max_val = max(vals) if vals else 1.0

    fig = go.Figure(
        go.Bar(
            x=vals, y=[x["term"] for x in top], orientation="h",
            marker_color=color, text=[f"{v:.1f}" for v in vals],
            textposition="outside", textfont=dict(color=MUTED, size=11),
            cliponaxis=False, hovertemplate="<b>%{y}</b><br>Strength: %{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(340, dict(l=10, r=38, t=42, b=20)),
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0.02),
        bargap=0.32,
        xaxis=dict(range=[0, max_val * 1.24], gridcolor=GRID, tickfont=dict(color=MUTED, size=11), fixedrange=True),
        yaxis=dict(autorange="reversed", tickfont=dict(color=TEXT, size=13), automargin=True, fixedrange=True),
        showlegend=False,
    )
    return fig
