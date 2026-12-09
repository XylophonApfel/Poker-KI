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
HEADER_H = 62
FOOTER_H = 30
SIDEBAR_W = 284
ZONE_SPLIT_RATIO = 0.48  # Trennlinie im Zonen-Modus: obere 48 % = Board, untere 52 % = Spieler

# Moderne Dark-Slate-Farbpalette (RGB / RGBA fuer Pillow)
C_BG_BAR = (15, 19, 27)
C_BG_SIDE = (18, 23, 33)
C_CARD_BG = (24, 30, 43, 255)
C_BORDER = (41, 50, 68)
C_BORDER_HI = (71, 85, 105)
C_CHIP_BG = (30, 38, 52, 255)
C_BTN_BG = (30, 38, 52, 255)
C_BTN_HOVER = (42, 53, 72, 255)
C_GLASS = (15, 19, 27, 224)
C_GLASS_SOFT = (15, 19, 27, 180)
C_TRACK_BG = (42, 51, 68, 255)

C_TEXT = (241, 245, 249, 255)
C_MUTED = (148, 163, 184, 255)
C_DIM = (100, 116, 139, 255)
C_GREEN = (34, 197, 94)        # Hohe Gewinnchance (>= 55 %) / Favorit
C_AMBER = (245, 158, 11)       # Mittlere Gewinnchance (35-54 %) / weitere Spieler
C_RED = (244, 63, 94)          # Niedrige Gewinnchance (< 35 %) / rote Karten (Herz/Karo)
C_SKY = (56, 189, 248)         # Schwarze Karten (Pik/Kreuz) / Zonen-Akzent
C_BLUE = (37, 99, 235)         # Primaerer Akzent (Buttons, Spielphase)
C_INDIGO = (99, 102, 241)      # IoU / Warp Akzent
C_SILVER = (226, 232, 240)     # Board-Rahmen
C_GRAY = (148, 163, 184)       # Unvollstaendige Gruppe

SUIT_SYMBOL = {"herz": "♥", "karo": "♦", "pik": "♠", "kreuz": "♣"}


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Laedt Windows Segoe UI (mit Umlauten & Kartensymbolen) mit sicherem Fallback."""
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# Schriftarten einmalig laden
FONT_TITLE = _load_font(True, 18)
FONT_PHASE = _load_font(True, 13)
FONT_SECTION = _load_font(True, 11)
FONT_GROUP = _load_font(True, 14)
FONT_CARD = _load_font(True, 13)
FONT_BTN = _load_font(True, 12)
FONT_LABEL = _load_font(False, 12)
FONT_VAL = _load_font(True, 12)
FONT_SMALL = _load_font(False, 11)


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
    """Verwaltet Maus-Interaktionen (Slider-Ziehen, Button-Klicks, Hover-Effekte)."""
    sliders: list[SliderSpec] = field(default_factory=list)
    buttons: list[tuple[str, tuple[int, int, int, int]]] = field(default_factory=list)
    active_slider: SliderSpec | None = None
    hover_id: str | None = None
    pending_actions: list[str] = field(default_factory=list)
    cam_w: int = 1280
    cam_h: int = 720

    def reset_hitboxes(self, cam_w: int, cam_h: int) -> None:
        self.sliders.clear()
        self.buttons.clear()
        self.cam_w = cam_w
        self.cam_h = cam_h

    def _apply_slider(self, spec: SliderSpec, mx: int, state: dict) -> None:
        ratio = (mx - spec.x1) / max(1, (spec.x2 - spec.x1))
        ratio = max(0.0, min(1.0, ratio))
        val = spec.vmin + ratio * (spec.vmax - spec.vmin)
        state[spec.key] = int(round(val)) if spec.is_int else round(val, 2)

    def handle_mouse(self, event: int, x: int, y: int, state: dict, calibrator: PerspectiveCalibrator) -> None:
        """OpenCV-Maus-Callback fuer Slider, Buttons und 4-Eck-Kalibrierung."""
        # 1) Kalibrierungsklicks direkt im Kamerabereich abfangen
        if event == cv2.EVENT_LBUTTONDOWN and calibrator.calibrating:
            if 0 <= x < self.cam_w and HEADER_H <= y < HEADER_H + self.cam_h:
                if calibrator.add_point(x, y - HEADER_H):
                    print("Perspektivkalibrierung abgeschlossen (Vogelperspektive aktiv).")
                return

        # 2) Aktiven Slider ziehen
        if event == cv2.EVENT_MOUSEMOVE:
            if self.active_slider is not None:
                self._apply_slider(self.active_slider, x, state)
                return
            # Hover-Status fuer Buttons aktualisieren
            hovered = None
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
            # Zuerst Slider pruefen (mit grosszuegiger Klickflaeche oben/unten)
            for spec in self.sliders:
                if spec.x1 - 8 <= x <= spec.x2 + 8 and spec.y1 - 10 <= y <= spec.y2 + 10:
                    self.active_slider = spec
                    self._apply_slider(spec, x, state)
                    return

            # Danach Buttons pruefen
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
        fg = C_TEXT if is_hover else C_MUTED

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

    ty = y + 23
    track_h = 6
    draw.rounded_rectangle((x, ty, x + width, ty + track_h), radius=3, fill=C_TRACK_BG)

    ratio = max(0.0, min(1.0, (value - vmin) / max(1e-6, vmax - vmin)))
    fill_x = x + int(round(width * ratio))
    if fill_x > x + 3:
        draw.rounded_rectangle((x, ty, fill_x, ty + track_h), radius=3, fill=(*accent, 255))

    # Moderner runder Slider-Knopf mit hellem Kern
    r = 8
    cy = ty + track_h // 2
    draw.ellipse((fill_x - r, cy - r, fill_x + r, cy + r), fill=(*accent, 255), outline=(241, 245, 249, 255), width=2)

    if ui is not None:
        ui.sliders.append(SliderSpec(key=key, x1=x, y1=ty, x2=x + width, y2=ty + track_h, vmin=vmin, vmax=vmax, is_int=is_int))

    return y + 44


def _draw_sidebar(
    draw: ImageDraw.ImageDraw,
    ui: UIInteraction | None,
    sx: int,
    sy: int,
    cam_h: int,
    state: dict,
    game: dict,
    calibrator: PerspectiveCalibrator | None,
) -> None:
    """Zeichnet die moderne rechte Steuerungs-Sidebar (Regler, Modus, Aktionen, Karten)."""
    pad = 16
    x = sx + pad
    w = SIDEBAR_W - 2 * pad
    y = sy + 14

    # --- Abschnitt 1: Schieberegler ---
    draw.text((x, y), "ERKENNUNG & GRUPPIERUNG", font=FONT_SECTION, fill=C_DIM)
    y += 20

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
    y += 19

    # 3er Segmented Control: 640 / 960 / 1280
    gap = 6
    bw3 = (w - 2 * gap) // 3
    for idx, res in enumerate((640, 960, 1280)):
        bx = x + idx * (bw3 + gap)
        _draw_button(draw, ui, f"res_{res}", (bx, y, bx + bw3, y + 28), f"{res}px", active=(state["imgsz"] == res), accent=C_BLUE)
    y += 36

    # Zonen-Modus + Agnostic-NMS
    bw2 = (w - gap) // 2
    _draw_button(draw, ui, "toggle_zone", (x, y, x + bw2, y + 28),
                 f"Zonen: {'AN' if state.get('zone_mode') else 'AUS'}",
                 active=bool(state.get("zone_mode")), accent=C_SKY)
    _draw_button(draw, ui, "toggle_agnostic", (x + bw2 + gap, y, x + w, y + 28),
                 f"Agnostic: {'AN' if state['agnostic_nms'] else 'AUS'}",
                 active=bool(state["agnostic_nms"]), accent=C_INDIGO)
    y += 35

    # Solo-Gegner Stepper
    draw.rounded_rectangle((x, y, x + w, y + 30), radius=7, fill=C_CARD_BG, outline=(*C_BORDER, 255), width=1)
    draw.text((x + 10, y + 7), "Gegner (Solo):", font=FONT_LABEL, fill=C_MUTED)
    _draw_button(draw, ui, "opp_minus", (x + w - 84, y + 3, x + w - 58, y + 27), "-")
    opp_txt = str(state["opponents"])
    ow, _ = _text_size(draw, opp_txt, FONT_VAL)
    draw.text((x + w - 45 - ow // 2, y + 7), opp_txt, font=FONT_VAL, fill=C_TEXT)
    _draw_button(draw, ui, "opp_plus", (x + w - 30, y + 3, x + w - 4, y + 27), "+")
    y += 40

    # Trennlinie
    draw.line([(x, y), (x + w, y)], fill=(*C_BORDER, 255), width=1)
    y += 12

    # --- Abschnitt 3: Aktionen ---
    draw.text((x, y), "AKTIONEN", font=FONT_SECTION, fill=C_DIM)
    y += 19

    _draw_button(draw, ui, "scan", (x, y, x + w, y + 32), "1280px Scan / Pause [Space]", primary=True, accent=C_BLUE)
    y += 39

    _draw_button(draw, ui, "load_img", (x, y, x + bw2, y + 28), "Bild laden [B]")
    _draw_button(draw, ui, "live_cam", (x + bw2 + gap, y, x + w, y + 28), "Live-Kamera [C]")
    y += 34

    _draw_button(draw, ui, "switch_cam", (x, y, x + bw2, y + 28), "Webcam [W]")
    warp_on = calibrator is not None and (calibrator.is_active or calibrator.calibrating)
    _draw_button(draw, ui, "toggle_warp", (x + bw2 + gap, y, x + w, y + 28),
                 "Warp AUS [K]" if warp_on else "4-Eck-Warp [K]", active=warp_on, accent=C_INDIGO)
    y += 34

    _draw_button(draw, ui, "screenshot", (x, y, x + bw2, y + 28), "Screenshot [S]")
    _draw_button(draw, ui, "reset", (x + bw2 + gap, y, x + w, y + 28), "Reset [R]")
    y += 40

    # --- Abschnitt 4: Kompakte Live-Uebersicht (falls noch Platz in der Sidebar) ---
    if y + 70 <= sy + cam_h:
        draw.line([(x, y), (x + w, y)], fill=(*C_BORDER, 255), width=1)
        y += 12
        draw.text((x, y), "ERKANNTE HÄNDE", font=FONT_SECTION, fill=C_DIM)
        y += 19

        if game.get("board"):
            b_cards = "  ".join(format_card_symbol(d["label"]) for d in game["board"]["detections"])
            draw.rounded_rectangle((x, y, x + w, y + 28), radius=6, fill=C_CARD_BG, outline=(*C_BORDER, 255), width=1)
            draw.text((x + 8, y + 6), f"Board: {b_cards}", font=FONT_SMALL, fill=C_TEXT)
            y += 33

        for p in game.get("players", [])[:3]:
            if y + 30 > sy + cam_h - 6:
                break
            p_cards = " ".join(format_card_symbol(d["label"]) for d in p["detections"])
            eq_txt = f"{p['equity']:.0f}%" if p["equity"] is not None else "--"
            col = equity_color_rgb(p["equity"]) if game.get("mode") == "solo" else (C_GREEN if p["is_leader"] else C_AMBER)
            draw.rounded_rectangle((x, y, x + w, y + 28), radius=6, fill=C_CARD_BG, outline=(*col, 190), width=1)
            draw.text((x + 8, y + 6), f"{p['name']}: {p_cards}", font=FONT_SMALL, fill=C_TEXT)
            ew, _ = _text_size(draw, eq_txt, FONT_VAL)
            draw.text((x + w - ew - 8, y + 6), eq_txt, font=FONT_VAL, fill=(*col, 255))
            y += 33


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
) -> np.ndarray:
    """Rendert das komplette moderne Poker-KI-Dashboard mit 100 % unverdeckter Kamerasicht."""
    cam_h, cam_w = frame.shape[:2]
    total_w = cam_w + SIDEBAR_W
    total_h = HEADER_H + cam_h + FOOTER_H
    duplicates = duplicates or []

    if ui is not None:
        ui.reset_hitboxes(cam_w, cam_h)

    # 1) Kalibrierungspunkte direkt auf eine Kopie des Kamerabildes zeichnen
    cam_bgr = calibrator.draw_points(frame) if (calibrator is not None and calibrator.calibrating) else frame

    # 2) Gesamtleinwand (Header + 100 % freies Kamerabild + Sidebar rechts + Footer)
    canvas_rgb = np.empty((total_h, total_w, 3), dtype=np.uint8)
    canvas_rgb[:HEADER_H, :] = C_BG_BAR
    canvas_rgb[HEADER_H + cam_h :, :] = C_BG_BAR
    canvas_rgb[HEADER_H : HEADER_H + cam_h, :cam_w] = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB)
    canvas_rgb[HEADER_H : HEADER_H + cam_h, cam_w:] = C_BG_SIDE

    pil_img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(pil_img, "RGBA")

    # Feine Trennlinien zwischen den Bereichen
    draw.line([(0, HEADER_H - 1), (total_w, HEADER_H - 1)], fill=(*C_BORDER, 255), width=1)
    draw.line([(0, HEADER_H + cam_h), (total_w, HEADER_H + cam_h)], fill=(*C_BORDER, 255), width=1)
    draw.line([(cam_w, HEADER_H), (cam_w, HEADER_H + cam_h)], fill=(*C_BORDER, 255), width=1)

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
    # KAMERABEREICH (x = 0..cam_w, y = HEADER_H..HEADER_H+cam_h)
    # ------------------------------------------------------------------
    y_off = HEADER_H
    cam_top = y_off + 6
    cam_bot = y_off + cam_h - 6
    occupied: list[tuple[int, int, int, int]] = []

    toast_y = y_off + 10
    if calibrator is not None and calibrator.calibrating:
        step = len(calibrator.points) + 1
        msg = f"Kalibrierung ({step}/4): Ecke {step} im Kamerabild anklicken (OL → OR → UR → UL)"
        tw, _ = _text_size(draw, msg, FONT_GROUP)
        tx = max(12, (cam_w - tw - 28) // 2)
        w_t = _draw_chip(draw, tx, toast_y, msg, bg=(30, 64, 175, 232), border=(*C_SKY, 255), font=FONT_GROUP, pad_x=14, height=30)
        occupied.append((tx, toast_y, tx + w_t, toast_y + 30))
        toast_y += 36

    if duplicates:
        dup_names = ", ".join(format_card_symbol(c) for c in duplicates[:4])
        msg = f"Warnung: Doppelte Karte erkannt ({dup_names}) — nur sicherste Erkennung aktiv"
        tw, _ = _text_size(draw, msg, FONT_GROUP)
        tx = max(12, (cam_w - tw - 28) // 2)
        w_t = _draw_chip(draw, tx, toast_y, msg, bg=(159, 18, 57, 232), border=(*C_RED, 255), font=FONT_GROUP, pad_x=14, height=30)
        occupied.append((tx, toast_y, tx + w_t, toast_y + 30))

    # Gestrichelte Zonen-Trennlinie
    if state.get("zone_mode", False):
        split_y = y_off + int(cam_h * ZONE_SPLIT_RATIO)
        for x in range(16, cam_w - 16, 26):
            draw.line([(x, split_y), (min(cam_w - 16, x + 13), split_y)], fill=(*C_SKY, 145), width=2)
        for label_txt, ly in (("▲ BOARD", split_y - 24), ("▼ SPIELER", split_y + 6)):
            tw, _ = _text_size(draw, label_txt, FONT_BTN)
            zx = cam_w - tw - 26
            zw = _draw_chip(draw, zx, ly, label_txt, bg=C_GLASS_SOFT, fg=(*C_SKY, 240), font=FONT_BTN, pad_x=8, height=20)
            occupied.append((zx, ly, zx + zw, ly + 20))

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
        pad = 10
        gx1 = max(4, box[0] - pad)
        gy1 = max(cam_top, box[1] + y_off - pad)
        gx2 = min(cam_w - 5, box[2] + pad)
        gy2 = min(cam_bot, box[3] + y_off + pad)
        draw.rounded_rectangle((gx1, gy1, gx2, gy2), radius=12, outline=(*g_col, 235), width=thick)
        padded_groups.append(((gx1, gy1, gx2, gy2), title, g_col, eq))

    # Einzelne Kartenboxen
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        is_red = d["label"].startswith(("herz_", "karo_"))
        col = C_RED if is_red else C_SKY
        draw.rounded_rectangle((x1, y1 + y_off, x2, y2 + y_off), radius=8, outline=(*col, 240), width=2)

    # Karten-Vorhersagen ZUERST kollisionsfrei platzieren
    sorted_dets = sorted(detections, key=lambda d: (d["box"][1], d["box"][0]))
    for d in sorted_dets:
        x1, y1, x2, y2 = d["box"][0], d["box"][1] + y_off, d["box"][2], d["box"][3] + y_off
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
        lx1, ly1, lx2, ly2 = _place_label_rect(candidates, lw, lh, cam_w, cam_top, cam_bot, occupied)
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
        bx1, by1, bx2, by2 = _place_label_rect(g_candidates, gw, gh, cam_w, cam_top, cam_bot, occupied)
        draw.rounded_rectangle((bx1, by1, bx2, by2), radius=8, fill=C_GLASS, outline=(*g_col, 245), width=2)
        draw.text((bx1 + 10, by1 + 4), title, font=FONT_GROUP, fill=C_TEXT)

        if eq is not None:
            bar_x1, bar_x2 = bx1 + 8, bx2 - 8
            bar_y1, bar_y2 = by2 - 6, by2 - 3
            draw.rounded_rectangle((bar_x1, bar_y1, bar_x2, bar_y2), radius=2, fill=(51, 65, 85, 220))
            fill_w = max(4, int((bar_x2 - bar_x1) * max(0.0, min(100.0, eq)) / 100.0))
            draw.rounded_rectangle((bar_x1, bar_y1, bar_x1 + fill_w, bar_y2), radius=2, fill=(*g_col, 255))

    # ------------------------------------------------------------------
    # RECHTE SIDEBAR (x = cam_w..total_w)
    # ------------------------------------------------------------------
    _draw_sidebar(draw, ui, cam_w, HEADER_H, cam_h, state, game, calibrator)

    # ------------------------------------------------------------------
    # FUSSZEILE (kompakte Tastenkuerzel-Hinweiszeile)
    # ------------------------------------------------------------------
    fy = HEADER_H + cam_h + 7
    footer_left = "Poker-KI · Offline-Betrieb  |  Alle Regler & Buttons rechts per Maus bedienbar — Tastenkürzel: [1/2/3] [Z] [W] [B] [C] [K] [+/-] [Space] [S] [Q]"
    draw.text((14, fy), footer_left, font=FONT_SMALL, fill=C_DIM)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
