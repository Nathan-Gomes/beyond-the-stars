"""Small server-side SVG charts for the Streamlit app.

The same drawing rules as the interactive simulator on the portfolio case study, rendered as inline SVG so the
page needs no charting library and every chart arrives with the HTML of the rerun. Hover text uses <title>.
"""

from __future__ import annotations

import html
import math

INK, BODY, MUTED, LINE, GRID = "#16181a", "#3d4145", "#686c71", "#e6e2db", "#efece6"
MEETS, MEETS_TINT, MISS, MISS_TINT, GRAY = "#1a6f57", "#edf3f0", "#b8541a", "#fbefe7", "#a8a29a"


def esc(x) -> str:
    return html.escape(str(x))


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    step0 = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(step0))
    step = next(s for s in (m * mag for m in (1, 2, 2.5, 5, 10)) if s >= step0)
    out, v = [], math.ceil(lo / step) * step
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


class Frame:
    """Axes, grid lines and labels; sx/sy map data to pixels. Call .svg() when done."""

    def __init__(self, *, x, y, width=520, height=260, m=(16, 18, 50, 58), x_label="", y_label="",
                 x_fmt=None, y_fmt=None, x_ticks=None, y_ticks=None):
        self.w, self.h = width, height
        x_fmt = x_fmt or (lambda v: f"{v:g}")
        y_fmt = y_fmt or (lambda v: f"{v:g}")
        self.t, self.r, self.b, self.l = m
        self.x0, self.x1 = x
        self.y0, self.y1 = y
        self.parts: list[str] = []
        for t in y_ticks or ticks(self.y0, self.y1, 4):
            yy = self.sy(t)
            self.add(f'<line x1="{self.l}" x2="{width - self.r}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
            self.add(f'<text x="{self.l - 8}" y="{yy + 4:.1f}" text-anchor="end" class="bts-tick">{esc(y_fmt(t))}</text>')
        for t in x_ticks or ticks(self.x0, self.x1, 5):
            self.add(f'<text x="{self.sx(t):.1f}" y="{height - self.b + 18}" text-anchor="middle" class="bts-tick">'
                     f"{esc(x_fmt(t))}</text>")
        self.add(f'<line x1="{self.l}" x2="{width - self.r}" y1="{height - self.b}" y2="{height - self.b}" stroke="#cfc9bf"/>')
        if x_label:
            self.add(f'<text x="{(self.l + width - self.r) / 2:.1f}" y="{height - 6}" text-anchor="middle" '
                     f'class="bts-axis">{esc(x_label)}</text>')
        if y_label:
            cy = (self.t + height - self.b) / 2
            self.add(f'<text x="14" y="{cy:.1f}" text-anchor="middle" class="bts-axis" '
                     f'transform="rotate(-90 14 {cy:.1f})">{esc(y_label)}</text>')

    def sx(self, v: float) -> float:
        return self.l + (v - self.x0) / ((self.x1 - self.x0) or 1) * (self.w - self.r - self.l)

    def sy(self, v: float) -> float:
        return self.h - self.b + (v - self.y0) / ((self.y1 - self.y0) or 1) * (self.t - (self.h - self.b))

    def add(self, s: str) -> None:
        self.parts.append(s)

    def label(self, x, y, text, anchor="start", cls="bts-label") -> None:
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}">{esc(text)}</text>')

    def hline(self, yv: float, color=MUTED) -> None:
        y = self.sy(yv)
        self.add(f'<line x1="{self.l}" x2="{self.w - self.r}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" '
                 'stroke-dasharray="4 4" stroke-width="1.2"/>')

    def path(self, pts, color=MEETS, width=2.5) -> None:
        d = "".join(f"{'L' if i else 'M'}{self.sx(x):.1f} {self.sy(y):.1f}" for i, (x, y) in enumerate(pts))
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def svg(self) -> str:
        return (f'<svg viewBox="0 0 {self.w} {self.h}" class="bts-svg" role="img" xmlns="http://www.w3.org/2000/svg">'
                + "".join(self.parts) + "</svg>")


def shape(kind: str, x: float, y: float, size: float, fill: str, stroke: str = "none", title: str = "",
          opacity: float | None = None) -> str:
    tip = f"<title>{esc(title)}</title>" if title else ""
    op = f' opacity="{opacity}"' if opacity is not None else ""
    if kind == "diamond":
        return (f'<path d="M{x:.1f} {y - size:.1f}L{x + size:.1f} {y:.1f}L{x:.1f} {y + size:.1f}L{x - size:.1f} {y:.1f}Z" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="2"{op}>{tip}</path>')
    if kind == "star":
        pts = []
        for i in range(10):
            r = size * 0.45 if i % 2 else size
            a = -math.pi / 2 + i * math.pi / 5
            pts.append(f"{x + r * math.cos(a):.1f},{y + r * math.sin(a):.1f}")
        return f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{op}>{tip}</polygon>'
    if kind == "x":
        return (f'<path d="M{x - size:.1f} {y - size:.1f}L{x + size:.1f} {y + size:.1f}M{x - size:.1f} {y + size:.1f}'
                f'L{x + size:.1f} {y - size:.1f}" stroke="{fill}" stroke-width="1.8" stroke-linecap="round"{op}>{tip}</path>')
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size}" fill="{fill}" stroke="{stroke}" stroke-width="2"{op}>'
            f"{tip}</circle>")


SYM = {
    "miss": f'<svg width="14" height="14" viewBox="-7 -7 14 14"><path d="M-4-4L4 4M-4 4L4-4" stroke="{GRAY}" '
            'stroke-width="1.8" stroke-linecap="round"/></svg>',
    "miss_orange": f'<svg width="14" height="14" viewBox="-7 -7 14 14"><path d="M-4-4L4 4M-4 4L4-4" stroke="{MISS}" '
                   'stroke-width="1.8" stroke-linecap="round"/></svg>',
    "meets": f'<svg width="14" height="14" viewBox="-7 -7 14 14"><circle r="4.5" fill="#fff" stroke="{MEETS}" '
             'stroke-width="2"/></svg>',
    "frontier": f'<svg width="22" height="14" viewBox="-11 -7 22 14"><path d="M-10 0H10" stroke="{MEETS}" '
                f'stroke-width="2.5"/><circle r="3.5" fill="{MEETS}"/></svg>',
    "current": f'<svg width="16" height="16" viewBox="-8 -8 16 16"><path d="M0-6L6 0L0 6L-6 0Z" fill="{MISS}" '
               f'stroke="{INK}" stroke-width="1.2"/></svg>',
    "selected": '<svg width="18" height="18" viewBox="-9 -9 18 18"><polygon points="0,-8 1.9,-2.6 7.6,-2.5 3,0.9 '
                f'4.7,6.5 0,3.2 -4.7,6.5 -3,0.9 -7.6,-2.5 -1.9,-2.6" fill="{INK}"/></svg>',
    "dot": f'<svg width="14" height="14" viewBox="-7 -7 14 14"><circle r="4" fill="{MEETS}"/></svg>',
}


def legend(items: list[tuple[str, str]]) -> str:
    return '<div class="bts-legend">' + "".join(f"<span>{SYM[s]}{esc(t)}</span>" for s, t in items) + "</div>"


def bars(rows: list[tuple[str, float, bool, str]], decimals: int, width=360) -> str:
    """Horizontal bars: (label, value, highlight, hover)."""
    row_h, top, left = 40, 6, 132
    h = top + len(rows) * row_h + 4
    hi = max(v for _, v, _, _ in rows) * 1.3
    parts = []
    for i, (label, v, best, tip) in enumerate(rows):
        y = top + i * row_h
        w = max((v / hi) * (width - 8 - left), 2)
        weight = 600 if best else 400
        parts.append(f"<g><title>{esc(tip)}</title>"
                     f'<rect x="0" y="{y}" width="{width}" height="{row_h}" fill="transparent"/>'
                     f'<text x="{left - 8}" y="{y + 23}" text-anchor="end" class="bts-axis" font-weight="{weight}">'
                     f"{esc(label)}</text>"
                     f'<path d="M{left} {y + 9}H{left + w - 4:.1f}a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4H{left}Z" '
                     f'fill="{MEETS if best else "#cdc7bc"}"/>'
                     f'<text x="{left + w + 6:.1f}" y="{y + 24}" class="bts-label" font-weight="{700 if best else 400}">'
                     f"{v:.{decimals}f}</text></g>")
    return f'<svg viewBox="0 0 {width} {h}" class="bts-svg" role="img">{"".join(parts)}</svg>'
