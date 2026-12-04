from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "blue": (25, 70, 205),
    "red": (210, 48, 48),
    "teal": (25, 130, 125),
    "orange": (215, 135, 25),
    "grid": (205, 205, 205),
    "text": (20, 20, 20),
    "band": (190, 220, 244),
    "reject": (255, 220, 220),
}


def _font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _polyline(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], fill, width: int = 3):
    if len(points) >= 2:
        draw.line(points, fill=fill, width=width, joint="curve")


def render_figure2(
    panels: list[dict],
    output: str | Path,
    width: int = 1400,
    height: int = 920,
) -> None:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    margin_x, margin_y, gap = 90, 65, 70
    panel_w = (width - 2 * margin_x - gap) // 2
    panel_h = (height - 2 * margin_y - gap) // 2
    title_font = _font(24, True)
    axis_font = _font(18)
    note_font = _font(19, True)
    for panel_index, panel in enumerate(panels):
        row, col = divmod(panel_index, 2)
        left = margin_x + col * (panel_w + gap)
        top = margin_y + row * (panel_h + gap)
        right, bottom = left + panel_w, top + panel_h
        if not panel["admitted"]:
            draw.rectangle((left, top, right, bottom), fill=COLORS["reject"])
        for tick in range(6):
            x = left + tick * panel_w / 5
            y = top + tick * panel_h / 5
            draw.line((x, top, x, bottom), fill=COLORS["grid"], width=1)
            draw.line((left, y, right, y), fill=COLORS["grid"], width=1)
            draw.text((x - 8, bottom + 5), f"{tick/5:.1f}", font=axis_font, fill=COLORS["text"])
        draw.rectangle((left, top, right, bottom), outline=COLORS["text"], width=2)
        s = np.asarray(panel["s"], dtype=float)
        q = np.asarray(panel["q"], dtype=float)
        q_iso = np.asarray(panel["q_iso"], dtype=float)
        w_mono = np.asarray(panel["w_mono"], dtype=float)
        w_mlp = np.asarray(panel["w_mlp"], dtype=float)
        q_max = max(4.0, float(np.max(q + panel["r_q"])))
        map_x = lambda value: left + float(value) * panel_w
        map_q = lambda value: bottom - float(value) / q_max * panel_h
        map_w = lambda value: bottom - float(value) * panel_h
        upper = [(map_x(x), map_q(min(q_max, y + panel["r_q"]))) for x, y in zip(s, q, strict=True)]
        lower = [(map_x(x), map_q(max(0.0, y - panel["r_q"]))) for x, y in zip(s[::-1], q[::-1], strict=True)]
        draw.polygon(upper + lower, fill=COLORS["band"])
        _polyline(draw, [(map_x(x), map_q(y)) for x, y in zip(s, q, strict=True)], COLORS["blue"], 4)
        _polyline(draw, [(map_x(x), map_q(y)) for x, y in zip(s, q_iso, strict=True)], COLORS["red"], 3)
        _polyline(draw, [(map_x(x), map_w(y)) for x, y in zip(s, w_mono, strict=True)], COLORS["teal"], 4)
        _polyline(draw, [(map_x(x), map_w(y)) for x, y in zip(s, w_mlp, strict=True)], COLORS["orange"], 3)
        status = "ADMITTED" if panel["admitted"] else "REJECTED"
        draw.text((left + 12, top + 10), f"Dmono={panel['d_mono']:.2f}  {status}", font=note_font, fill=COLORS["teal"] if panel["admitted"] else COLORS["red"])
        draw.text((left + panel_w // 2 - 135, bottom + 30), panel["title"], font=title_font, fill=COLORS["text"])
    image.save(output)

