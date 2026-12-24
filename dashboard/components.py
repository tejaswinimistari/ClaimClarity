"""Shared ClaimClarity typography, navigation artwork and chart styling."""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).parent / "assets"
FONT_STACK = "'Space Grotesk', 'Segoe UI', sans-serif"


@lru_cache(maxsize=3)
def asset_uri(filename: str) -> str:
    mime = "font/ttf" if filename.endswith(".ttf") else "image/svg+xml"
    return f"data:{mime};base64," + base64.b64encode((ASSETS / filename).read_bytes()).decode("ascii")


def inject_css():
    css = (ASSETS.parent / "theme.css").read_text(encoding="utf8")
    css = css.replace("FONT_FILE", asset_uri("SpaceGrotesk.ttf")).replace("BRAND_MARK", asset_uri("clarity.svg"))
    st.html("<style>" + css.replace("CONTOUR_ART", contour_art()) + "</style>")


@lru_cache(maxsize=1)
def contour_art():
    # Decorative contours only; no simulated data points on the landing page.
    contours = "".join(
        f'<path d="M0 {104+i} C105 {102-i*3} 166 {15+i*5} 244 {57+i*2} '
        f'S390 {147-i*5} 500 {12+i*3}"/>'
        for i in range(24)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 150" preserveAspectRatio="none">
        <defs><linearGradient id="contour"><stop stop-color="#60e7c2" stop-opacity="0"/>
          <stop offset=".49" stop-color="#60e7c2"/><stop offset=".84" stop-color="#75baff"/>
          <stop offset="1" stop-color="#75baff" stop-opacity="0"/></linearGradient></defs>
        <g fill="none" stroke="url(#contour)" stroke-width="1">{contours}</g>
      </svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode("ascii")


def home_header(meta):
    status = "Analysis open" if meta else "Ready for upload"
    text = ("Continue with " + html.escape(meta["name"]) + " or start a new upload." if meta else
            "Choose a file to get started. Available tools adjust to your data.")
    st.html(f"""
    <div class="cc-mast">
      <div class="cc-name"><strong>Claim</strong>Clarity</div>
      <div class="cc-status">{status}</div>
    </div>
    <div class="cc-welcome">
      <div><small>Insurance analytics</small><h1>Your workspace</h1><p>{text}</p></div>
    </div>""")


def page_header(title, subtitle, eyebrow="", chips=None):
    from dashboard import data as D
    meta = D.active_meta()
    context = html.escape(meta.get("name", "Insurance analytics"))
    if meta.get("period"):
        context += " · " + html.escape(D.period_range(meta))
    st.html(f'<div class="case-head"><small>{context}</small><h1>{html.escape(title)}</h1>'
            f'<p>{html.escape(subtitle)}</p></div>')


def section(title, subtitle=None):
    sub = f'<div class="cs-sec-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.html(f'<div class="cs-sec">{html.escape(title)}</div>{sub}')


def kpi_row(items):
    cards = []
    for item in items:
        sub = html.escape(str(item.get("sub") or ""))
        cards.append(f'<div class="cs-kpi {item.get("tone", "teal")}">'
                     f'<div class="k-label">{html.escape(str(item["label"]))}</div>'
                     f'<div class="k-value">{html.escape(str(item["value"]))}</div>'
                     f'<div class="k-sub">{sub}</div></div>')
    st.markdown(f'<div class="cs-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def callout(html: str, kind: str = "teal", title: str | None = None):
    head = f'<strong class="cs-callout-title">{title}</strong>' if title else ""
    st.markdown(f'<div class="cs-callout {kind}">{head}{html}</div>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height=340, title=None, legend=False, top=None):
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_STACK, size=12.5, color="#e2edf1"),
        margin=dict(l=8, r=10, t=top or (42 if title else 14), b=10), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=11.5, color="#c0cdd3"), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#213543", font=dict(color="#fff", family=FONT_STACK, size=12), bordercolor="#405461"),
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=14.5, color="#edf5f6", family=FONT_STACK),
                                     x=0, xanchor="left", y=.97, yanchor="top", pad=dict(t=2)))
    axis = dict(gridcolor="#26363f", zeroline=False, linecolor="#38505b", tickfont=dict(color="#afc0ca", size=11.5),
                title_font=dict(color="#c0d0d9", size=12), automargin=True, ticks="outside", tickcolor="#38505b")
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


# Existing medical views use semantic series colours from the offline report theme.
SERIES = {"#0E7C7B":"#5ce1bf", "#0B1F3A":"#81baff", "#E67E22":"#ffad74", "#2E8B57":"#4dc89e",
          "#B83227":"#ff7785", "#E0B417":"#efca72", "#5B4B8A":"#b69bff", "#19A7A0":"#60dac5",
          "#365CE7":"#5ce1bf", "#385CE7":"#5ce1bf", "#008F91":"#81baff", "#F07348":"#ffad74"}


def show_fig(fig, key=None):
    def tint(value):
        return SERIES.get(value.upper(), value) if isinstance(value, str) else value

    for trace in fig.data:
        if trace.type == "pie":
            trace.marker.colors = [tint(c) for c in trace.marker.colors]
            trace.insidetextfont.color = "#091016"
        if trace.type == "waterfall":
            trace.increasing.marker.color = "#ff7785"
            trace.decreasing.marker.color = "#5ce1bf"
            trace.totals.marker.color = "#81baff"
        if trace.type == "heatmap":
            trace.colorscale = [[0, "#192832"], [.45, "#24585d"], [1, "#237665"]]
        if hasattr(trace, "textfont") and trace.type != "pie":
            trace.textfont.color = "#e2edf1"
        for prop in ("marker", "line"):
            obj = getattr(trace, prop, None)
            color = getattr(obj, "color", None)
            if isinstance(color, str):
                obj.color = tint(color)
            elif isinstance(color, (list, tuple)) and all(isinstance(c, str) for c in color):
                obj.color = [tint(c) for c in color]
        if hasattr(trace, "marker") and hasattr(trace.marker, "line") and trace.marker.line.color in ("#fff","#FFFFFF"):
            trace.marker.line.color = "#111d25"
    for annotation in fig.layout.annotations:
        annotation.font.color = "#cedee8"
        annotation.text = (annotation.text or "").replace("#0B1F3A", "#edf5f6").replace("#66758C", "#aec1cc")
    for shape in fig.layout.shapes:
        if shape.line.color:
            shape.line.color = tint(shape.line.color)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar":False, "responsive":True}, key=key)


def download(label, data, file_name, mime="text/csv", key=None, icon=":material/download:", width=None):
    """Download button that confirms the title and file name after a click."""
    def _note():
        st.session_state["_download_note"] = f"{label} · {file_name}"
    extra = {"width": width} if width else {}
    st.download_button(label, data, file_name, mime, key=key, icon=icon, on_click=_note, **extra)
    note = st.session_state.pop("_download_note", None)
    if note:
        st.toast(note)
