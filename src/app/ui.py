"""Modernes Dark-UI-Rendering fuer die Poker-KI (ohne haessliche OpenCV-Trackbars).

Features:
- 100 % unverdeckte Kamerasicht: Kopfzeile oben, Steuerungs-Sidebar rechts, Fusszeile unten.
- Eigene, per Maus ziehbare Dark-UI-Schieberegler (Konfidenz, IoU, Abstand, Glaettung).
- Klickbare moderne Buttons & Toggle-Schalter (Aufloesung, Zonen, Gegner, Scan, Bild, Warp, Foto).
- TrueType-Schrift (Segoe UI) mit Umlauten, echten Kartensymbolen (♥ ♦ ♠ ♣) und
  automatischer Kollisionsvermeidung fuer alle Karten- und Gruppen-Labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from perspective import PerspectiveCalibrator
from poker_logic import RANK_PRETTY

# Layout-Konstanten (Kamerabild bleibt 100 % frei!)
HEADER_H = 68
FOOTER_H = 36
SIDEBAR_W = 336
ZONE_SPLIT_RATIO = 0.48  # Trennlinie im Zonen-Modus: obere 48 % = Board, untere 52 % = Spieler

# Moderne Dark-Slate-Farbpalette (hoher Kontrast fuer gestochen scharfe Lesbarkeit)
C_BG_BAR = (15, 19, 27)
C_BG_SIDE = (18, 23, 33)
C_CARD_BG = (26, 33, 47, 255)
C_BORDER = (48, 59, 80)
C_BORDER_HI = (82, 98, 126)
C_CHIP_BG = (32, 41, 56, 255)
C_BTN_BG = (32, 41, 56, 255)
C_BTN_HOVER = (46, 58, 80, 255)
C_GLASS = (15, 19, 27, 232)
C_GLASS_SOFT = (15, 19, 27, 195)
C_TRACK_BG = (48, 59, 80, 255)

C_TEXT = (248, 250, 252, 255)
C_MUTED = (203, 213, 225, 255)   # Deutlich heller fuer klare Lesbarkeit
C_DIM = (148, 163, 184, 255)     # Gut lesbare Abschnitts-Ueberschriften
C_GREEN = (34, 197, 94)        # Hohe Gewinnchance (>= 55 %) / Favorit
C_AMBER = (245, 158, 11)       # Mittlere Gewinnchance (35-54 %) / weitere Spieler
C_RED = (244, 63, 94)          # Niedrige Gewinnchance (< 35 %) / rote Karten (Herz/Karo)
C_SKY = (56, 189, 248)         # Schwarze Karten (Pik/Kreuz) / Zonen-Akzent
C_BLUE = (37, 99, 235)         # Primaerer Akzent (Buttons, Spielphase)
C_INDIGO = (99, 102, 241)      # IoU / Warp Akzent
C_SILVER = (226, 232, 240)     # Board-Rahmen
C_GRAY = (148, 163, 184)       # Unvollstaendige Gruppe

SUIT_SYMBOL = {"herz": "♥", "karo": "♦", "pik": "♠", "kreuz": "♣"}


def _load_font(weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Laedt Windows Segoe UI (Bold/Semibold/Regular) fuer maximale Schaerfe & Umlaute."""
    if weight == "bold":
        candidates = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
    elif weight == "semibold":
        candidates = ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
    else:
        candidates = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# Groessere, kraeftigere Schriftarten (Semibold/Bold) gegen Verschwimmen bei Skalierung
FONT_TITLE = _load_font("bold", 21)
FONT_PHASE = _load_font("bold", 15)
FONT_SECTION = _load_font("bold", 13)
FONT_GROUP = _load_font("bold", 16)
FONT_CARD = _load_font("bold", 15)
FONT_BTN = _load_font("semibold", 14)
FONT_LABEL = _load_font("semibold", 14)
FONT_VAL = _load_font("bold", 14)
FONT_SMALL = _load_font("semibold", 13)


@dataclass
class SliderSpec:
    """Beschreibt einen interaktiven Schieberegler fuer Maus-Klick & Drag."""
    key: str
    x1: int
    y1: int
    x2: int
    y2: int
    vmin: float
    vmax: float
    is_int: bool = False


@dataclass
class UIInteraction:
    """Verwaltet Maus-Interaktionen (Dropdown, Slider-Ziehen, Button-Klicks, Hover-Effekte)."""
    sliders: list[SliderSpec] = field(default_factory=list)
    buttons: list[tuple[str, tuple[int, int, int, int]]] = field(default_factory=list)
    dropdown_open: bool = False
    dropdown_rect: tuple[int, int, int, int] | None = None
    dropdown_items: list[tuple[int, tuple[int, int, int, int]]] = field(default_factory=list)
    active_slider: SliderSpec | None = None
    hover_id: str | None = None
    pending_actions: list[str] = field(default_factory=list)
    cam_x0: int = 0
    cam_y0: int = HEADER_H
    cam_w: int = 1280
    cam_h: int = 720
    orig_w: int = 1280
    orig_h: int = 720

    def reset_hitboxes(
        self, cam_x0: int, cam_y0: int, cam_w: int, cam_h: int, orig_w: int, orig_h: int
    ) -> None:
        self.sliders.clear()
        self.buttons.clear()
        self.dropdown_rect = None
        self.dropdown_items.clear()
        self.cam_x0 = cam_x0
        self.cam_y0 = cam_y0
        self.cam_w = cam_w
        self.cam_h = cam_h
        self.orig_w = orig_w
        self.orig_h = orig_h

    def _apply_slider(self, spec: SliderSpec, mx: int, state: dict) -> None:
        ratio = (mx - spec.x1) / max(1, (spec.x2 - spec.x1))
        ratio = max(0.0, min(1.0, ratio))
        val = spec.vmin + ratio * (spec.vmax - spec.vmin)
        state[spec.key] = int(round(val)) if spec.is_int else round(val, 2)

    def handle_mouse(self, event: int, x: int, y: int, state: dict, calibrator: PerspectiveCalibrator) -> None:
        """OpenCV-Maus-Callback fuer Dropdown, Slider, Buttons und 4-Eck-Kalibrierung."""
        # 0) Wenn das Modell-Dropdown offen ist, hat es oberste Prioritaet (keine Durchklicks!)
        if self.dropdown_open:
            if event == cv2.EVENT_MOUSEMOVE:
                hovered = None
                for idx, (ix1, iy1, ix2, iy2) in self.dropdown_items:
                    if ix1 <= x <= ix2 and iy1 <= y <= iy2:
                        hovered = f"model_item_{idx}"
                        break
                self.hover_id = hovered
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                for idx, (ix1, iy1, ix2, iy2) in self.dropdown_items:
                    if ix1 <= x <= ix2 and iy1 <= y <= iy2:
                        self.pending_actions.append(f"select_model:{idx}")
                        break
                self.dropdown_open = False
                self.hover_id = None
                return
            return

        # 1) Kalibrierungsklicks direkt im Kamerabereich abfangen (exakt auf Originalbild umgerechnet)
        if event == cv2.EVENT_LBUTTONDOWN and calibrator.calibrating:
            if self.cam_x0 <= x < self.cam_x0 + self.cam_w and self.cam_y0 <= y < self.cam_y0 + self.cam_h:
                ox = int(round((x - self.cam_x0) * self.orig_w / max(1, self.cam_w)))
                oy = int(round((y - self.cam_y0) * self.orig_h / max(1, self.cam_h)))
                if calibrator.add_point(ox, oy):
                    print("Perspektivkalibrierung abgeschlossen (Vogelperspektive aktiv).")
                return

        # 2) Aktiven Slider ziehen / Hover aktualisieren
        if event == cv2.EVENT_MOUSEMOVE:
            if self.active_slider is not None:
                self._apply_slider(self.active_slider, x, state)
                return
            hovered = None
            if self.dropdown_rect is not None:
                dx1, dy1, dx2, dy2 = self.dropdown_rect
                if dx1 <= x <= dx2 and dy1 <= y <= dy2:
                    hovered = "model_dropdown"
            if hovered is None:
                for act_id, (bx1, by1, bx2, by2) in self.buttons:
                    if bx1 <= x <= bx2 and by1 <= y <= by2:
                        hovered = act_id
                        break
            self.hover_id = hovered
            return

        if event == cv2.EVENT_LBUTTONUP:
            self.active_slider = None
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            # Dropdown-Button pruefen
            if self.dropdown_rect is not None:
                dx1, dy1, dx2, dy2 = self.dropdown_rect
                if dx1 <= x <= dx2 and dy1 <= y <= dy2:
                    self.dropdown_open = True
                    return

            # Slider pruefen (mit grosszuegiger Klickflaeche oben/unten)
            for spec in self.sliders:
                if spec.x1 - 8 <= x <= spec.x2 + 8 and spec.y1 - 10 <= y <= spec.y2 + 10:
                    self.active_slider = spec
                    self._apply_slider(spec, x, state)
                    return

            # Buttons pruefen
            for act_id, (bx1, by1, bx2, by2) in self.buttons:
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    self.pending_actions.append(act_id)
                    return


def equity_color_rgb(equity: float | None) -> tuple[int, int, int]:
    """Ampelfarbe fuer die Gewinnchance gemaess Lastenheft 5.4 (RGB)."""
    if equity is None:
        return (148, 163, 184)
    if equity >= 55.0:
        return C_GREEN
    if equity >= 35.0:
        return C_AMBER
    return C_RED


def format_card_symbol(label: str) -> str:
    """Formatiert z. B. 'herz_koenig' kompakt und modern als '♥ K'."""
    parts = label.split("_", 1)
    if len(parts) != 2:
        return label
    suit = SUIT_SYMBOL.get(parts[0], parts[0])
    rank = RANK_PRETTY.get(parts[1], parts[1])
    return f"{suit} {rank}"


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4) -> bool:
    return (a[0] - pad < b[2]) and (a[2] + pad > b[0]) and (a[1] - pad < b[3]) and (a[3] + pad > b[1])


def _place_label_rect(
    candidates: list[tuple[int, int]],
    lw: int,
    lh: int,
    w: int,
    top_min: int,
    bot_max: int,
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Findet eine ueberlappungsfreie Position innerhalb des Kamerabereichs."""
    max_x = max(4, w - lw - 4)
    max_y = max(top_min, bot_max - lh)

    def clamp(px: int, py: int) -> tuple[int, int, int, int]:
        cx = max(4, min(max_x, int(px)))
        cy = max(top_min, min(max_y, int(py)))
        return (cx, cy, cx + lw, cy + lh)

    for px, py in candidates:
        rect = clamp(px, py)
        if not any(_rects_overlap(rect, occ) for occ in occupied):
            occupied.append(rect)
            return rect

    base_x, base_y = candidates[0] if candidates else (8, top_min)
    step_y = lh + 5
    for dy_mult in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
        for dx in (0, 56, -56, 112, -112):
            rect = clamp(base_x + dx, base_y + dy_mult * step_y)
            if not any(_rects_overlap(rect, occ) for occ in occupied):
                occupied.append(rect)
                return rect

    fallback = clamp(base_x, base_y)
    occupied.append(fallback)
    return fallback


def _draw_chip(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg: tuple[int, int, int, int] = C_CHIP_BG,
    fg: tuple[int, int, int, int] = C_TEXT,
    border: tuple[int, int, int, int] | None = None,
    dot_color: tuple[int, int, int] | None = None,
    font=FONT_LABEL,
    pad_x: int = 10,
    height: int = 26,
) -> int:
    tw, th = _text_size(draw, text, font)
    dot_w = 12 if dot_color is not None else 0
    w_chip = tw + 2 * pad_x + dot_w
    draw.rounded_rectangle(
        (x, y, x + w_chip, y + height),
        radius=height // 2,
        fill=bg,
        outline=border,
        width=1 if border else 0,
    )
    tx = x + pad_x
    if dot_color is not None:
        cy = y + height // 2
        draw.ellipse((tx, cy - 4, tx + 8, cy + 4), fill=(*dot_color, 255))
        tx += 12
    draw.text((tx, y + (height - th) // 2 - 1), text, font=font, fill=fg)
    return w_chip


def _draw_button(
    draw: ImageDraw.ImageDraw,
    ui: UIInteraction | None,
    act_id: str,
    rect: tuple[int, int, int, int],
    label: str,
    active: bool = False,
    accent: tuple[int, int, int] = C_BLUE,
    primary: bool = False,
) -> None:
    """Zeichnet einen klickbaren modernen Dark-UI-Button und registriert seine Klickflaeche."""
    x1, y1, x2, y2 = rect
    is_hover = ui is not None and ui.hover_id == act_id

    if primary:
        bg = (min(255, accent[0] + 18), min(255, accent[1] + 18), min(255, accent[2] + 18), 255) if is_hover else (*accent, 255)
        border = (*accent, 255)
        fg = (255, 255, 255, 255)
    elif active:
        bg = (accent[0] // 4 + 14, accent[1] // 4 + 18, accent[2] // 4 + 26, 255)
        border = (*accent, 235)
        fg = C_TEXT
    else:
        bg = C_BTN_HOVER if is_hover else C_BTN_BG
        border = (*(C_BORDER_HI if is_hover else C_BORDER), 255)
        fg = C_TEXT

    draw.rounded_rectangle(rect, radius=7, fill=bg, outline=border, width=1)
    tw, th = _text_size(draw, label, FONT_BTN)
    draw.text((x1 + (x2 - x1 - tw) // 2, y1 + (y2 - y1 - th) // 2 - 1), label, font=FONT_BTN, fill=fg)

    if ui is not None:
        ui.buttons.append((act_id, rect))


def _draw_slider(
    draw: ImageDraw.ImageDraw,
    ui: UIInteraction | None,
    x: int,
    y: int,
    width: int,
    title: str,
    value_str: str,
    key: str,
    value: float,
    vmin: float,
    vmax: float,
    accent: tuple[int, int, int],
    is_int: bool = False,
) -> int:
    """Zeichnet einen modernen Dark-UI-Schieberegler und gibt die naechste Y-Position zurueck."""
    draw.text((x, y), title, font=FONT_LABEL, fill=C_MUTED)
    vw, _ = _text_size(draw, value_str, FONT_VAL)
    draw.text((x + width - vw, y), value_str, font=FONT_VAL, fill=C_TEXT)

    ty = y + 25
    track_h = 7
    draw.rounded_rectangle((x, ty, x + width, ty + track_h), radius=3, fill=C_TRACK_BG)

    ratio = max(0.0, min(1.0, (value - vmin) / max(1e-6, vmax - vmin)))
    fill_x = x + int(round(width * ratio))
    if fill_x > x + 3:
        draw.rounded_rectangle((x, ty, fill_x, ty + track_h), radius=3, fill=(*accent, 255))

    # Moderner runder Slider-Knopf mit hellem Kern
    r = 9
    cy = ty + track_h // 2
    draw.ellipse((fill_x - r, cy - r, fill_x + r, cy + r), fill=(*accent, 255), outline=(248, 250, 252, 255), width=2)

    if ui is not None:
        ui.sliders.append(SliderSpec(key=key, x1=x, y1=ty, x2=x + width, y2=ty + track_h, vmin=vmin, vmax=vmax, is_int=is_int))

    return y + 44


def _draw_dropdown_menu(
    draw: ImageDraw.ImageDraw,
    ui: UIInteraction,
    x: int,
    y: int,
    w: int,
    models: list[dict],
    active_idx: int,
) -> None:
    """Zeichnet das geoeffnete Modell-Auswahlmenue ueber den anderen Sidebar-Elementen."""
    item_h = 46
    menu_h = len(models) * item_h + 8
    # Leichter Schatten fuer Tiefenwirkung
    draw.rounded_rectangle((x + 4, y + 5, x + w + 4, y + menu_h + 5), radius=9, fill=(5, 7, 11, 185))
    draw.rounded_rectangle((x, y, x + w, y + menu_h), radius=9, fill=(20, 26, 38, 250), outline=(*C_BORDER_HI, 255), width=2)

    iy = y + 4
    for idx, m in enumerate(models):
        rect = (x + 4, iy, x + w - 4, iy + item_h - 2)
        is_active = idx == active_idx
        is_hover = ui.hover_id == f"model_item_{idx}"
        if is_active:
            bg = (29, 54, 98, 255)
            border = (*C_BLUE, 255)
        elif is_hover:
            bg = C_BTN_HOVER
            border = (*C_BORDER_HI, 255)
        else:
            bg = (24, 31, 45, 255)
            border = None
        draw.rounded_rectangle(rect, radius=6, fill=bg, outline=border, width=1 if border else 0)

        dot_col = C_GREEN if m.get("filename") == "best.pt" else (C_BLUE if is_active else C_GRAY)
        draw.ellipse((x + 13, iy + 11, x + 21, iy + 19), fill=(*dot_col[:3], 255))
        draw.text((x + 28, iy + 5), m["label"], font=FONT_VAL, fill=C_TEXT)
        sub = m.get("subtitle", m.get("filename", ""))
        if len(sub) > 42:
            sub = sub[:41] + "…"
        draw.text((x + 28, iy + 24), sub, font=_load_font("regular", 11), fill=C_MUTED)

        ui.dropdown_items.append((idx, rect))
        iy += item_h


def _draw_sidebar(
    draw: ImageDraw.ImageDraw,
    ui: UIInteraction | None,
    sx: int,
    sy: int,
    cam_h: int,
    state: dict,
    game: dict,
    calibrator: PerspectiveCalibrator | None,
    models: list[dict] | None = None,
    active_model_idx: int = 0,
) -> None:
    """Zeichnet die moderne rechte Steuerungs-Sidebar (Modell-Dropdown, Regler, Modi, Aktionen)."""
    pad = 18
    x = sx + pad
    w = SIDEBAR_W - 2 * pad
    y = sy + 12
    dropdown_anchor: tuple[int, int] | None = None

    # --- Abschnitt 0: KI-Modell-Auswahl (Dropdown fuer Marktplatz-Vergleich) ---
    if models:
        draw.text((x, y), "KI-MODELL (VERGLEICH)", font=FONT_SECTION, fill=C_DIM)
        y += 20
        cur_m = models[max(0, min(active_model_idx, len(models) - 1))]
        dd_rect = (x, y, x + w, y + 36)
        is_open = ui is not None and ui.dropdown_open
        is_hover = ui is not None and ui.hover_id == "model_dropdown"
        dd_bg = C_BTN_HOVER if (is_open or is_hover) else C_CARD_BG
        dd_border = (*C_BLUE, 255) if is_open else (*(C_BORDER_HI if is_hover else C_BORDER), 255)
        draw.rounded_rectangle(dd_rect, radius=7, fill=dd_bg, outline=dd_border, width=2 if is_open else 1)

        # Farbpunkt (Gruen fuer Finalmodell, Amber fuer fruehere Vergleichsmodelle)
        dot_col = C_GREEN if cur_m.get("filename") == "best.pt" else C_AMBER
        draw.ellipse((x + 11, y + 14, x + 19, y + 22), fill=(*dot_col, 255))
        lbl = cur_m["label"]
        if len(lbl) > 25:
            lbl = lbl[:24] + "…"
        draw.text((x + 26, y + 9), lbl, font=FONT_VAL, fill=C_TEXT)
        arrow = "▲" if is_open else "▼"
        aw, _ = _text_size(draw, arrow, FONT_SMALL)
        draw.text((x + w - aw - 11, y + 10), arrow, font=FONT_SMALL, fill=C_MUTED)

        if ui is not None:
            ui.dropdown_rect = dd_rect
        dropdown_anchor = (x, y + 40)
        y += 42
        draw.line([(x, y + 2), (x + w, y + 2)], fill=(*C_BORDER, 255), width=1)
        y += 12

    # --- Abschnitt 1: Schieberegler ---
    draw.text((x, y), "ERKENNUNG & GRUPPIERUNG", font=FONT_SECTION, fill=C_DIM)
    y += 21

    y = _draw_slider(
        draw, ui, x, y, w,
        title="Konfidenz-Schwelle",
        value_str=f"{int(round(state['conf'] * 100))} %",
        key="conf", value=state["conf"], vmin=0.05, vmax=0.95, accent=C_BLUE,
    )
    y = _draw_slider(
        draw, ui, x, y, w,
        title="IoU (Doppelbox-Filter)",
        value_str=f"{int(round(state['iou'] * 100))} %",
        key="iou", value=state["iou"], vmin=0.10, vmax=0.90, accent=C_INDIGO,
    )
    y = _draw_slider(
        draw, ui, x, y, w,
        title="Gruppen-Abstand",
        value_str=f"{int(round(state['dist'] * 100))} %",
        key="dist", value=state["dist"], vmin=0.10, vmax=1.50, accent=C_SKY,
    )
    y = _draw_slider(
        draw, ui, x, y, w,
        title="Zeitliche Glättung",
        value_str="AUS" if state["stabil"] <= 1 else f"{state['stabil']} Frames",
        key="stabil", value=state["stabil"], vmin=1, vmax=5, accent=C_GREEN, is_int=True,
    )

    # Trennlinie
    y += 2
    draw.line([(x, y), (x + w, y)], fill=(*C_BORDER, 255), width=1)
    y += 12

    # --- Abschnitt 2: Aufloesung & Modi ---
    draw.text((x, y), "AUFLÖSUNG & MODUS", font=FONT_SECTION, fill=C_DIM)
    y += 22

    # 3er Segmented Control: 640 / 960 / 1280
    gap = 7
    bw3 = (w - 2 * gap) // 3
    for idx, res in enumerate((640, 960, 1280)):
        bx = x + idx * (bw3 + gap)
        _draw_button(draw, ui, f"res_{res}", (bx, y, bx + bw3, y + 32), f"{res}px", active=(state["imgsz"] == res), accent=C_BLUE)
    y += 40

    # Zonen-Modus + Agnostic-NMS
    bw2 = (w - gap) // 2
    _draw_button(draw, ui, "toggle_zone", (x, y, x + bw2, y + 32),
                 f"Zonen: {'AN' if state.get('zone_mode') else 'AUS'}",
                 active=bool(state.get("zone_mode")), accent=C_SKY)
    _draw_button(draw, ui, "toggle_agnostic", (x + bw2 + gap, y, x + w, y + 32),
                 f"Agnostic: {'AN' if state['agnostic_nms'] else 'AUS'}",
                 active=bool(state["agnostic_nms"]), accent=C_INDIGO)
    y += 40

    # Solo-Gegner Stepper
    draw.rounded_rectangle((x, y, x + w, y + 34), radius=7, fill=C_CARD_BG, outline=(*C_BORDER, 255), width=1)
    draw.text((x + 12, y + 7), "Gegner (Solo):", font=FONT_LABEL, fill=C_TEXT)
    _draw_button(draw, ui, "opp_minus", (x + w - 92, y + 4, x + w - 62, y + 30), "-")
    opp_txt = str(state["opponents"])
    ow, _ = _text_size(draw, opp_txt, FONT_VAL)
    draw.text((x + w - 48 - ow // 2, y + 7), opp_txt, font=FONT_VAL, fill=C_TEXT)
    _draw_button(draw, ui, "opp_plus", (x + w - 34, y + 4, x + w - 4, y + 30), "+")
    y += 44

    # Trennlinie
    draw.line([(x, y), (x + w, y)], fill=(*C_BORDER, 255), width=1)
    y += 12

    # --- Abschnitt 3: Aktionen ---
    draw.text((x, y), "AKTIONEN", font=FONT_SECTION, fill=C_DIM)
    y += 22

    _draw_button(draw, ui, "scan", (x, y, x + w, y + 36), "1280px Scan / Pause [Space]", primary=True, accent=C_BLUE)
    y += 44

    _draw_button(draw, ui, "load_img", (x, y, x + bw2, y + 32), "Bild laden [B]")
    _draw_button(draw, ui, "live_cam", (x + bw2 + gap, y, x + w, y + 32), "Live-Kamera [C]")
    y += 38

    _draw_button(draw, ui, "switch_cam", (x, y, x + bw2, y + 32), "Webcam [W]")
    warp_on = calibrator is not None and (calibrator.is_active or calibrator.calibrating)
    _draw_button(draw, ui, "toggle_warp", (x + bw2 + gap, y, x + w, y + 32),
                 "Warp AUS [K]" if warp_on else "4-Eck-Warp [K]", active=warp_on, accent=C_INDIGO)
    y += 38

    _draw_button(draw, ui, "screenshot", (x, y, x + bw2, y + 32), "Screenshot [S]")
    _draw_button(draw, ui, "reset", (x + bw2 + gap, y, x + w, y + 32), "Reset [R]")
    y += 44

    # --- Abschnitt 4: Kompakte Live-Uebersicht (falls noch Platz in der Sidebar) ---
    if y + 58 <= sy + cam_h:
        draw.line([(x, y), (x + w, y)], fill=(*C_BORDER, 255), width=1)
        y += 12
        draw.text((x, y), "ERKANNTE HÄNDE", font=FONT_SECTION, fill=C_DIM)
        y += 22

        if game.get("board"):
            b_cards = "  ".join(format_card_symbol(d["label"]) for d in game["board"]["detections"])
            draw.rounded_rectangle((x, y, x + w, y + 30), radius=6, fill=C_CARD_BG, outline=(*C_BORDER, 255), width=1)
            draw.text((x + 10, y + 6), f"Board: {b_cards}", font=FONT_SMALL, fill=C_TEXT)
            y += 35

        for p in game.get("players", [])[:3]:
            if y + 32 > sy + cam_h - 4:
                break
            p_cards = " ".join(format_card_symbol(d["label"]) for d in p["detections"])
            eq_txt = f"{p['equity']:.0f}%" if p["equity"] is not None else "--"
            col = equity_color_rgb(p["equity"]) if game.get("mode") == "solo" else (C_GREEN if p["is_leader"] else C_AMBER)
            draw.rounded_rectangle((x, y, x + w, y + 30), radius=6, fill=C_CARD_BG, outline=(*col, 210), width=1)
            draw.text((x + 10, y + 6), f"{p['name']}: {p_cards}", font=FONT_SMALL, fill=C_TEXT)
            ew, _ = _text_size(draw, eq_txt, FONT_VAL)
            draw.text((x + w - ew - 10, y + 6), eq_txt, font=FONT_VAL, fill=(*col, 255))
            y += 35

    # Offenes Modell-Dropdown ganz zum Schluss (als Overlay ueber den Reglern) zeichnen
    if ui is not None and ui.dropdown_open and models and dropdown_anchor is not None:
        _draw_dropdown_menu(draw, ui, dropdown_anchor[0], dropdown_anchor[1], w, models, active_model_idx)


def draw_overlay(
    frame: np.ndarray,
    detections: list[dict],
    game: dict,
    state: dict,
    infer_ms: float,
    mode_label: str = "LIVE",
    duplicates: list[str] | None = None,
    calibrator: PerspectiveCalibrator | None = None,
    ui: UIInteraction | None = None,
    target_size: tuple[int, int] | None = None,
    models: list[dict] | None = None,
    active_model_idx: int = 0,
) -> np.ndarray:
    """Rendert das komplette moderne Poker-KI-Dashboard exakt in Fenster-Groesse (1:1 scharf)."""
    orig_h, orig_w = frame.shape[:2]
    duplicates = duplicates or []

    # Zielgroesse = aktuelle Fenstergroesse (fuellt den gesamten Screen 1:1 ohne graue Raender!)
    if target_size is not None and target_size[0] >= SIDEBAR_W + 400 and target_size[1] >= HEADER_H + FOOTER_H + 300:
        total_w, total_h = int(target_size[0]), int(target_size[1])
    else:
        total_w = min(orig_w, 1280) + SIDEBAR_W
        total_h = min(orig_h, 720) + HEADER_H + FOOTER_H

    view_w = total_w - SIDEBAR_W
    view_h = total_h - HEADER_H - FOOTER_H

    # Kamerabild seitenverhaeltnistreu in den verfuegbaren Viewport einpassen
    scale = min(view_w / max(1, orig_w), view_h / max(1, orig_h))
    cam_w = max(1, int(round(orig_w * scale)))
    cam_h = max(1, int(round(orig_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    cam_bgr_raw = calibrator.draw_points(frame) if (calibrator is not None and calibrator.calibrating) else frame
    cam_bgr = cv2.resize(cam_bgr_raw, (cam_w, cam_h), interpolation=interp) if abs(scale - 1.0) > 1e-3 else cam_bgr_raw

    # Kamera zentriert in den linken Viewport setzen (ohne Rand-Abschnitt)
    cam_x0 = (view_w - cam_w) // 2
    cam_y0 = HEADER_H + (view_h - cam_h) // 2

    def _sbox(b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (
            cam_x0 + int(round(b[0] * scale)),
            cam_y0 + int(round(b[1] * scale)),
            cam_x0 + int(round(b[2] * scale)),
            cam_y0 + int(round(b[3] * scale)),
        )

    if ui is not None:
        ui.reset_hitboxes(cam_x0, cam_y0, cam_w, cam_h, orig_w, orig_h)

    # Gesamtleinwand aufbauen (Header + dunkler Viewport mit Kamera + Sidebar rechts + Footer)
    canvas_rgb = np.full((total_h, total_w, 3), (10, 13, 19), dtype=np.uint8)
    canvas_rgb[:HEADER_H, :] = C_BG_BAR
    canvas_rgb[HEADER_H + view_h :, :] = C_BG_BAR
    canvas_rgb[HEADER_H : HEADER_H + view_h, view_w:] = C_BG_SIDE
    canvas_rgb[cam_y0 : cam_y0 + cam_h, cam_x0 : cam_x0 + cam_w] = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB)

    pil_img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(pil_img, "RGBA")

    # Feine Trennlinien zwischen den Bereichen
    draw.line([(0, HEADER_H - 1), (total_w, HEADER_H - 1)], fill=(*C_BORDER, 255), width=1)
    draw.line([(0, HEADER_H + view_h), (total_w, HEADER_H + view_h)], fill=(*C_BORDER, 255), width=1)
    draw.line([(view_w, HEADER_H), (view_w, HEADER_H + view_h)], fill=(*C_BORDER, 255), width=1)

    # ------------------------------------------------------------------
    # KOPFZEILE (0 .. HEADER_H)
    # ------------------------------------------------------------------
    phase_txt = game.get("phase", "Warte auf Karten").upper()
    is_active_phase = phase_txt not in ("WARTE AUF KARTEN", "")
    phase_bg = (*C_BLUE, 255) if is_active_phase else (51, 65, 85, 255)
    phase_w = _draw_chip(draw, 14, 16, phase_txt, bg=phase_bg, fg=C_TEXT, font=FONT_PHASE, pad_x=12, height=30)

    players = game.get("players", [])
    leaders = [p for p in players if p["is_leader"]]
    summary_col = C_TEXT

    if game.get("mode") == "multi" and len(leaders) == 1:
        lead = leaders[0]
        summary = f"Favorit: {lead['name']}  ·  {lead['equity']:.1f} %  ·  {lead['hand']}"
        summary_col = (*equity_color_rgb(lead["equity"]), 255)
    elif game.get("mode") == "multi" and len(leaders) > 1:
        names = " & ".join(p["name"] for p in leaders)
        summary = f"Gleichstand: {names}  ·  {leaders[0]['equity']:.1f} %"
        summary_col = (*C_AMBER, 255)
    elif game.get("mode") == "solo" and len(players) == 1:
        p = players[0]
        opp = game.get("opponents", 1)
        eq = p["equity"]
        eq_str = f"{eq:.1f} %" if eq is not None else "--"
        summary = f"Solo-Modus: {p['hand']}  ·  Gewinnchance gegen {opp} Gegner: {eq_str}"
        summary_col = (*equity_color_rgb(eq), 255)
    else:
        hint = "Oben = Board, Unten = Spieler" if state.get("zone_mode") else "2er-Gruppe = Spieler, 3–5 = Board"
        summary = f"{len(detections)} Karten erkannt  ·  {hint}"

    draw.text((28 + phase_w, 19), summary, font=FONT_TITLE, fill=summary_col)

    # Rechte Status-Chips im Header
    is_live = mode_label.startswith("LIVE")
    right_chips: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int] | None]] = [
        (f"{mode_label}", C_CHIP_BG, C_GREEN if is_live else C_AMBER),
        (f"{state['imgsz']}px · {infer_ms:.0f} ms", C_CHIP_BG, None),
    ]
    if models:
        cur_m = models[max(0, min(active_model_idx, len(models) - 1))]
        m_dot = C_GREEN if cur_m.get("filename") == "best.pt" else C_AMBER
        right_chips.append((cur_m["label"], (26, 36, 56, 255), m_dot))
    if calibrator is not None and calibrator.is_active:
        right_chips.append(("Warp AN", (49, 46, 129, 255), (129, 140, 248)))

    rx = total_w - 14
    for chip_text, chip_bg, dot_col in right_chips:
        tw, _ = _text_size(draw, chip_text, FONT_LABEL)
        cw = tw + 20 + (12 if dot_col else 0)
        rx -= cw
        if rx > 28 + phase_w + 220:
            _draw_chip(draw, rx, 18, chip_text, bg=chip_bg, border=(*C_BORDER, 255), dot_color=dot_col, height=26)
            rx -= 8

    # ------------------------------------------------------------------
    # KAMERABEREICH (x = cam_x0..cam_x0+cam_w, y = cam_y0..cam_y0+cam_h)
    # ------------------------------------------------------------------
    cam_top = HEADER_H + 6
    cam_bot = HEADER_H + view_h - 6
    occupied: list[tuple[int, int, int, int]] = []

    toast_y = HEADER_H + 10
    if calibrator is not None and calibrator.calibrating:
        step = len(calibrator.points) + 1
        msg = f"Kalibrierung ({step}/4): Ecke {step} im Kamerabild anklicken (OL → OR → UR → UL)"
        tw, _ = _text_size(draw, msg, FONT_GROUP)
        tx = max(12, (view_w - tw - 28) // 2)
        w_t = _draw_chip(draw, tx, toast_y, msg, bg=(30, 64, 175, 232), border=(*C_SKY, 255), font=FONT_GROUP, pad_x=14, height=30)
        occupied.append((tx, toast_y, tx + w_t, toast_y + 30))
        toast_y += 36

    if duplicates:
        dup_names = ", ".join(format_card_symbol(c) for c in duplicates[:4])
        msg = f"Warnung: Doppelte Karte erkannt ({dup_names}) — nur sicherste Erkennung aktiv"
        tw, _ = _text_size(draw, msg, FONT_GROUP)
        tx = max(12, (view_w - tw - 28) // 2)
        w_t = _draw_chip(draw, tx, toast_y, msg, bg=(159, 18, 57, 232), border=(*C_RED, 255), font=FONT_GROUP, pad_x=14, height=30)
        occupied.append((tx, toast_y, tx + w_t, toast_y + 30))

    # Gestrichelte Zonen-Trennlinie (exakt bezogen auf das Kamerabild)
    if state.get("zone_mode", False):
        split_y = cam_y0 + int(cam_h * ZONE_SPLIT_RATIO)
        for x in range(cam_x0 + 16, cam_x0 + cam_w - 16, 26):
            draw.line([(x, split_y), (min(cam_x0 + cam_w - 16, x + 13), split_y)], fill=(*C_SKY, 145), width=2)
        for label_txt, ly in (("▲ BOARD", split_y - 26), ("▼ SPIELER", split_y + 6)):
            tw, _ = _text_size(draw, label_txt, FONT_BTN)
            zx = cam_x0 + cam_w - tw - 26
            zw = _draw_chip(draw, zx, ly, label_txt, bg=C_GLASS_SOFT, fg=(*C_SKY, 240), font=FONT_BTN, pad_x=8, height=22)
            occupied.append((zx, ly, zx + zw, ly + 22))

    # Gruppen-Rahmen
    group_specs: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int], int, float | None]] = []
    if game.get("board"):
        b = game["board"]
        group_specs.append((b["box"], f"BOARD · {len(b['cards'])} Karten", C_SILVER, 2, None))

    for p in game.get("players", []):
        eq = p.get("equity")
        if eq is not None:
            if game.get("mode") == "solo":
                tag = f" vs {game.get('opponents', 1)}G"
                col = equity_color_rgb(eq)
            else:
                tag = " ★" if p["is_leader"] else ""
                col = C_GREEN if p["is_leader"] else C_AMBER
            title = f"{p['name']} · {eq:.1f} % · {p['hand']}{tag}"
        else:
            title = f"{p['name']} · {p['hand']}"
            col = C_AMBER
        group_specs.append((p["box"], title, col, 3 if p["is_leader"] else 2, eq))

    for o in game.get("other", []):
        n = len(o["detections"])
        group_specs.append((o["box"], f"Gruppe ({n} Karte{'n' if n != 1 else ''})", C_GRAY, 1, None))

    padded_groups: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int], float | None]] = []
    for box, title, g_col, thick, eq in group_specs:
        sx1, sy1, sx2, sy2 = _sbox(box)
        pad = 10
        gx1 = max(4, sx1 - pad)
        gy1 = max(cam_top, sy1 - pad)
        gx2 = min(view_w - 5, sx2 + pad)
        gy2 = min(cam_bot, sy2 + pad)
        draw.rounded_rectangle((gx1, gy1, gx2, gy2), radius=12, outline=(*g_col, 235), width=thick)
        padded_groups.append(((gx1, gy1, gx2, gy2), title, g_col, eq))

    # Einzelne Kartenboxen
    for d in detections:
        x1, y1, x2, y2 = _sbox(d["box"])
        is_red = d["label"].startswith(("herz_", "karo_"))
        col = C_RED if is_red else C_SKY
        draw.rounded_rectangle((x1, y1, x2, y2), radius=8, outline=(*col, 240), width=2)

    # Karten-Vorhersagen ZUERST kollisionsfrei platzieren
    sorted_dets = sorted(detections, key=lambda d: (d["box"][1], d["box"][0]))
    for d in sorted_dets:
        x1, y1, x2, y2 = _sbox(d["box"])
        is_red = d["label"].startswith(("herz_", "karo_"))
        col = C_RED if is_red else C_SKY
        text = f"{format_card_symbol(d['label'])}  {d['conf']:.0%}"
        tw, th = _text_size(draw, text, FONT_CARD)
        lw, lh = tw + 16, th + 10
        candidates = [
            (x1, y1 - lh - 3),
            (x2 - lw, y1 - lh - 3),
            (x1 + 4, y1 + 4),
            (x1, y2 + 3),
            (x2 - lw, y2 + 3),
            (x1 + 4, y2 - lh - 4),
        ]
        lx1, ly1, lx2, ly2 = _place_label_rect(candidates, lw, lh, view_w, cam_top, cam_bot, occupied)
        draw.rounded_rectangle((lx1, ly1, lx2, ly2), radius=6, fill=C_GLASS, outline=(*col, 235), width=2)
        draw.text((lx1 + 8, ly1 + (lh - th) // 2 - 1), text, font=FONT_CARD, fill=C_TEXT)

    # Gruppen-Banner DANACH kollisionsfrei platzieren (mit Equity-Balken)
    for (gx1, gy1, gx2, gy2), title, g_col, eq in padded_groups:
        tw, th = _text_size(draw, title, FONT_GROUP)
        gw = tw + 20
        gh = th + (16 if eq is not None else 12)
        g_candidates = [
            (gx1, gy2 + 5),
            (gx1, gy1 - gh - 5),
            (gx2 - gw, gy2 + 5),
            (gx2 - gw, gy1 - gh - 5),
            (gx1, gy1 - gh - 30),
        ]
        bx1, by1, bx2, by2 = _place_label_rect(g_candidates, gw, gh, view_w, cam_top, cam_bot, occupied)
        draw.rounded_rectangle((bx1, by1, bx2, by2), radius=8, fill=C_GLASS, outline=(*g_col, 245), width=2)
        draw.text((bx1 + 10, by1 + 4), title, font=FONT_GROUP, fill=C_TEXT)

        if eq is not None:
            bar_x1, bar_x2 = bx1 + 8, bx2 - 8
            bar_y1, bar_y2 = by2 - 6, by2 - 3
            draw.rounded_rectangle((bar_x1, bar_y1, bar_x2, bar_y2), radius=2, fill=(51, 65, 85, 220))
            fill_w = max(4, int((bar_x2 - bar_x1) * max(0.0, min(100.0, eq)) / 100.0))
            draw.rounded_rectangle((bar_x1, bar_y1, bar_x1 + fill_w, bar_y2), radius=2, fill=(*g_col, 255))

    # ------------------------------------------------------------------
    # RECHTE SIDEBAR (x = view_w..total_w)
    # ------------------------------------------------------------------
    _draw_sidebar(draw, ui, view_w, HEADER_H, view_h, state, game, calibrator, models=models, active_model_idx=active_model_idx)

    # ------------------------------------------------------------------
    # FUSSZEILE (kompakte Tastenkuerzel-Hinweiszeile)
    # ------------------------------------------------------------------
    fy = HEADER_H + view_h + 8
    footer_left = "Poker-KI · Offline-Betrieb  |  Regler, Modell-Dropdown & Buttons rechts per Maus — Tasten: [M] Modell [1/2/3] [Z] [W] [B] [C] [K] [F] Vollbild [Space] [S] [Q]"
    draw.text((14, fy), footer_left, font=FONT_SMALL, fill=C_DIM)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
