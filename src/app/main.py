"""Poker-KI Hauptprogramm: Live-Webcam & Einzelbild-Analyse mit Gewinnchancen.

Verbindet das lokal trainierte YOLO-Modell (detector.py), die Perspektivkorrektur
(perspective.py) und die Texas-Hold'em-Auswertung (poker_logic.py) zu einer
vollstaendig offline lauffaehigen Anwendung (Lastenheft & Aufgabenstellung 2.5).

Startbeispiele:
    python src/app/main.py
    python src/app/main.py --camera 1
    python src/app/main.py --image dataset/images/test/beispiel.jpg
"""
from __future__ import annotations

import argparse
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from detector import CardDetector, DEFAULT_MODEL, ROOT
from perspective import PerspectiveCalibrator
from poker_logic import format_card_label, group_and_evaluate

WINDOW = "Poker-KI - Texas Hold'em Assistent"
SAVE_DIR = ROOT / "results" / "live_test"

# Farbpalette (BGR fuer OpenCV)
COL_BG_DARK = (22, 24, 28)
COL_TEXT_LIGHT = (238, 240, 244)
COL_TEXT_MUTED = (185, 190, 200)
COL_GREEN = (75, 220, 95)      # Hohe Gewinnchance (>= 55 %) / Favorit
COL_YELLOW = (55, 210, 245)    # Mittlere Gewinnchance (35-54 %)
COL_RED = (70, 80, 235)        # Niedrige Gewinnchance (< 35 %) / rote Karten
COL_BLUE = (225, 170, 60)      # Schwarze Karten (Pik/Kreuz)
COL_ORANGE = (45, 150, 255)    # Warnhinweise
COL_PHASE = (195, 130, 55)     # Spielphasen-Badge


def equity_color(equity: float | None) -> tuple[int, int, int]:
    """Waehlt die Ampelfarbe fuer die Gewinnchance gemaess Lastenheft 5.4."""
    if equity is None:
        return COL_TEXT_MUTED
    if equity >= 55.0:
        return COL_GREEN
    if equity >= 35.0:
        return COL_YELLOW
    return COL_RED


def load_image_unicode(path: Path) -> np.ndarray | None:
    """Laedt ein Bild robust auch aus Windows-Pfaden mit Umlauten oder Leerzeichen."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def pick_image_file() -> Path | None:
    """Oeffnet einen lokalen Datei-Auswahldialog (Tkinter, vollstaendig offline)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Poker-KI: Bilddatei auswaehlen",
            filetypes=[
                ("Bilder", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Alle Dateien", "*.*"),
            ],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception as exc:
        print(f"Dateidialog konnte nicht geoeffnet werden: {exc}")
        return None


class TemporalSmoother:
    """Filtert kurzzeitiges Flackern im Live-Video ueber ein gleitendes Frame-Fenster."""

    def __init__(self, max_window: int = 8):
        self.history: deque[list[dict]] = deque(maxlen=max_window)

    def clear(self) -> None:
        """Leert den Verlauf (z. B. nach Reset oder neuem Bild)."""
        self.history.clear()

    def update(self, detections: list[dict], min_hits: int = 2) -> list[dict]:
        """Uebernimmt nur Karten, die in den letzten Frames stabil erkannt wurden."""
        self.history.append(detections)
        if min_hits <= 1:
            return detections

        window_size = min_hits + 2
        recent = list(self.history)[-window_size:]

        by_label: dict[str, list[dict]] = defaultdict(list)
        for frame_dets in recent:
            for d in frame_dets:
                by_label[d["label"]].append(d)

        smoothed: list[dict] = []
        for label, items in by_label.items():
            if len(items) < min_hits:
                continue
            # Box ueber die letzten 3 Treffer mitteln -> ruhiger Rahmen bei schneller Reaktion
            latest = items[-3:]
            avg_box = tuple(
                int(round(sum(x["box"][i] for x in latest) / len(latest)))
                for i in range(4)
            )
            avg_conf = sum(x["conf"] for x in items) / len(items)
            smoothed.append({"label": label, "conf": avg_conf, "box": avg_box})

        smoothed.sort(key=lambda d: d["conf"], reverse=True)
        return smoothed


def draw_alpha_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color, alpha: float = 0.78) -> None:
    """Zeichnet ein halbtransparentes Rechteck fuer ein modernes, lesbares HUD."""
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(img.shape[1], pt2[0]), min(img.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def draw_group_box(img: np.ndarray, box, title: str, color, thickness: int = 2, top_margin: int = 86) -> None:
    """Zeichnet einen umschliessenden Rahmen mit Titel-Label fuer Board oder Spieler."""
    x1, y1, x2, y2 = box
    pad = 10
    gx1, gy1 = max(0, x1 - pad), max(0, y1 - pad)
    gx2, gy2 = min(img.shape[1] - 1, x2 + pad), min(img.shape[0] - 1, y2 + pad)

    cv2.rectangle(img, (gx1, gy1), (gx2, gy2), color, thickness, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    ty1 = max(top_margin, gy1 - th - 12)
    cv2.rectangle(img, (gx1, ty1), (min(img.shape[1] - 1, gx1 + tw + 12), ty1 + th + 10), color, -1)
    cv2.putText(
        img,
        title,
        (gx1 + 6, ty1 + th + 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (18, 18, 18),
        2,
        cv2.LINE_AA,
    )


def draw_overlay(
    frame: np.ndarray,
    detections: list[dict],
    game: dict,
    state: dict,
    infer_ms: float,
    mode_label: str = "LIVE",
    duplicates: list[str] | None = None,
    calibrator: PerspectiveCalibrator | None = None,
) -> np.ndarray:
    """Zeichnet alle Erkennungen, Spielergruppen, Spielphase, Warnungen und Statusleisten."""
    out = frame.copy()
    h, w = out.shape[:2]
    duplicates = duplicates or []

    # 1) Einzelne erkannte Karten einzeichnen
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        is_red = d["label"].startswith(("herz_", "karo_"))
        color = COL_RED if is_red else COL_BLUE
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        text = f"{format_card_label(d['label'])} {d['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ly1 = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, ly1), (min(w - 1, x1 + tw + 8), y1), color, -1)
        cv2.putText(
            out,
            text,
            (x1 + 4, max(th + 2, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 2) Gemeinschaftskarten (Board) hervorheben
    if game.get("board"):
        b = game["board"]
        draw_group_box(out, b["box"], f"BOARD ({len(b['cards'])} Karten)", (235, 235, 235), 2)

    # 3) Spielergruppen mit Handstaerke und ampelfarbiger Gewinnchance einzeichnen
    for p in game.get("players", []):
        eq = p.get("equity")
        if eq is not None:
            if game.get("mode") == "solo":
                tag = f" vs {game.get('opponents', 1)}G"
            else:
                tag = " [FAVORIT]" if p["is_leader"] else ""
            title = f"{p['name']}: {eq:.1f}% | {p['hand']}{tag}"
            color = equity_color(eq) if game.get("mode") == "solo" else (COL_GREEN if p["is_leader"] else COL_YELLOW)
        else:
            title = f"{p['name']} | {p['hand']}"
            color = COL_YELLOW
        draw_group_box(out, p["box"], title, color, 3 if p["is_leader"] else 2)

    # 4) Unvollstaendige Gruppen (z. B. einzelne Karte) dezent grau markieren
    for o in game.get("other", []):
        n = len(o["detections"])
        draw_group_box(out, o["box"], f"Gruppe ({n} Karte{'n' if n != 1 else ''})", (150, 150, 150), 1)

    # 5) Kalibrierungspunkte einzeichnen, falls Kalibrierungsmodus aktiv
    if calibrator is not None and calibrator.calibrating:
        out = calibrator.draw_points(out)

    # 6) Obere HUD-Leiste (halbtransparent fuer gute Lesbarkeit)
    header_h = 78
    draw_alpha_rect(out, (0, 0), (w, header_h), COL_BG_DARK, alpha=0.84)

    # Spielphasen-Badge links oben
    phase_txt = game.get("phase", "Warte auf Karten").upper()
    (pw, ph), _ = cv2.getTextSize(phase_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
    badge_w = pw + 18
    cv2.rectangle(out, (12, 10), (12 + badge_w, 38), COL_PHASE, -1)
    cv2.putText(out, phase_txt, (21, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

    # Hauptzusammenfassung neben dem Phasen-Badge
    players = game.get("players", [])
    leaders = [p for p in players if p["is_leader"]]
    summary_color = COL_TEXT_LIGHT

    if game.get("mode") == "multi" and len(leaders) == 1:
        lead = leaders[0]
        summary = f"Favorit: {lead['name']} ({lead['equity']:.1f}% - {lead['hand']})"
        summary_color = equity_color(lead["equity"])
    elif game.get("mode") == "multi" and len(leaders) > 1:
        names = " & ".join(p["name"] for p in leaders)
        summary = f"Gleichstand: {names} ({leaders[0]['equity']:.1f}%)"
        summary_color = COL_YELLOW
    elif game.get("mode") == "solo" and len(players) == 1:
        p = players[0]
        opp = game.get("opponents", 1)
        eq = p["equity"]
        eq_str = f"{eq:.1f}%" if eq is not None else "--"
        summary = f"Solo-Modus: {p['hand']} | Gewinnchance gegen {opp} Gegner: {eq_str}"
        summary_color = equity_color(eq)
    else:
        summary = f"{len(detections)} Karten erkannt (2er-Gruppe = Spieler, 3-5 = Board)"
        summary_color = COL_TEXT_LIGHT

    cv2.putText(
        out,
        summary,
        (24 + badge_w, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        summary_color,
        2,
        cv2.LINE_AA,
    )

    # Zweite Zeile: Modell- und Systemstatus
    stabil_txt = "AUS" if state["stabil"] <= 1 else f"{state['stabil']}/{state['stabil'] + 2}"
    warp_txt = "AN" if (calibrator and calibrator.is_active) else "AUS"
    line2 = (
        f"imgsz={state['imgsz']}  conf={state['conf']:.2f}  abstand={state['dist']:.2f}x  "
        f"stabil={stabil_txt}  gegner={state['opponents']}  warp={warp_txt}  "
        f"agnostic={'AN' if state['agnostic_nms'] else 'AUS'}  |  {mode_label} ({infer_ms:.0f} ms)"
    )
    cv2.putText(out, line2, (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.47, COL_TEXT_MUTED, 1, cv2.LINE_AA)

    # 7) Optionale Warn- oder Hinweis-Leiste direkt unter dem Header
    banner_y = header_h
    if calibrator is not None and calibrator.calibrating:
        step = len(calibrator.points) + 1
        msg = f"KALIBRIERUNG ({step}/4): Bitte Ecke {step} anklicken (OL -> OR -> UR -> UL) | [K] Abbrechen"
        draw_alpha_rect(out, (0, banner_y), (w, banner_y + 30), (20, 120, 180), alpha=0.90)
        cv2.putText(out, msg, (12, banner_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        banner_y += 30

    if duplicates:
        dup_names = ", ".join(format_card_label(c) for c in duplicates[:4])
        msg = f"WARNUNG: Doppelte Karte erkannt ({dup_names}) - nur sicherste Erkennung aktiv"
        draw_alpha_rect(out, (0, banner_y), (w, banner_y + 30), (30, 50, 210), alpha=0.90)
        cv2.putText(out, msg, (12, banner_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

    # 8) Untere Tasten-Hilfe
    help_txt = (
        "[1/2/3] 640/960/1280px | [B] Bild laden | [C] Kamera | [K] 4-Eck-Warp | "
        "[+/-] Gegner | [Space] 1280px-Scan | [S] Foto | [Q] Ende"
    )
    draw_alpha_rect(out, (0, h - 30), (w, h), COL_BG_DARK, alpha=0.84)
    cv2.putText(out, help_txt, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_TEXT_MUTED, 1, cv2.LINE_AA)
    return out


def analyze_static_image(
    img: np.ndarray,
    detector: CardDetector,
    state: dict,
    calibrator: PerspectiveCalibrator,
    imgsz: int = 1280,
) -> tuple[np.ndarray, list[dict], list[str], dict, float]:
    """Analysiert ein Einzelbild (Datei oder Snapshot) einmalig in hoher Aufloesung."""
    work_img = calibrator.warp(img)
    t0 = time.perf_counter()
    dets, dups = detector.detect_with_info(
        work_img,
        conf=state["conf"],
        iou=state["iou"],
        imgsz=imgsz,
        agnostic_nms=state["agnostic_nms"],
        unique_cards=state["unique_cards"],
    )
    game = group_and_evaluate(
        dets,
        distance_factor=state["dist"],
        simulations=500,
        opponents=state["opponents"],
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return work_img, dets, dups, game, ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Poker-KI: Offline-Webcam- & Bild-Assistent")
    ap.add_argument("--camera", type=int, default=0, help="Kamera-Index (Standard: 0)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Pfad zum lokal gespeicherten Modell (best.pt)")
    ap.add_argument("--image", type=Path, default=None, help="Optional: Einzelbild direkt laden (kein Kamerazwang)")
    ap.add_argument("--opponents", type=int, default=1, help="Gegneranzahl im Solo-Modus (1-8, Standard: 1)")
    args = ap.parse_args()

    print("Lade lokales KI-Modell...")
    detector = CardDetector(args.model)
    is_gpu = detector.device != "cpu"
    default_imgsz = 1280 if is_gpu else 640
    default_stabil = 3 if is_gpu else 2
    print(f"Modell geladen auf: {detector.device.upper()} (Start: {default_imgsz}px, Stabil={default_stabil})")

    # Kamera oeffnen (im reinen --image-Modus optional, damit die App auch ohne Webcam startet)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    has_camera = cap.isOpened()
    if has_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    elif args.image is None:
        raise SystemExit(
            f"Kamera {args.camera} konnte nicht geoeffnet werden. "
            "Starte mit --image <pfad.jpg>, um ein lokales Bild ohne Webcam zu analysieren."
        )

    state = {
        "conf": 0.25,
        "iou": 0.45,
        "dist": 0.80,
        "stabil": default_stabil,
        "imgsz": default_imgsz,
        "agnostic_nms": True,
        "unique_cards": True,
        "opponents": max(1, min(8, args.opponents)),
    }

    calibrator = PerspectiveCalibrator(out_width=1280, out_height=720)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Conf %", WINDOW, int(state["conf"] * 100), 95, lambda _: None)
    cv2.createTrackbar("IoU %", WINDOW, int(state["iou"] * 100), 90, lambda _: None)
    cv2.createTrackbar("Abstand %", WINDOW, int(state["dist"] * 100), 250, lambda _: None)
    cv2.createTrackbar("Stabil", WINDOW, state["stabil"], 5, lambda _: None)

    # Maus-Callback fuer die 4-Eck-Perspektivkalibrierung
    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and calibrator.calibrating:
            finished = calibrator.add_point(x, y)
            if finished:
                print("Perspektivkalibrierung abgeschlossen (Vogelperspektive aktiv).")

    cv2.setMouseCallback(WINDOW, on_mouse)

    smoother = TemporalSmoother(max_window=8)
    empty_game = {
        "board": None,
        "players": [],
        "other": [],
        "phase": "Warte auf Karten",
        "mode": "waiting",
        "opponents": state["opponents"],
    }

    lock = threading.Lock()
    shared = {
        "frame": None,
        "detections": [],
        "duplicates": [],
        "game": empty_game,
        "infer_ms": 0.0,
        "running": True,
        "paused": False,
        "reset_smoother": False,
    }

    # Hintergrund-Thread fuer fluessiges Kamerabild trotz CPU-Inferenz
    def worker() -> None:
        while shared["running"]:
            if shared["paused"]:
                time.sleep(0.05)
                continue
            with lock:
                frame = None if shared["frame"] is None else shared["frame"].copy()
                cfg = dict(state)
                if shared["reset_smoother"]:
                    smoother.clear()
                    shared["reset_smoother"] = False
            if frame is None:
                time.sleep(0.02)
                continue

            t0 = time.perf_counter()
            raw_dets, dups = detector.detect_with_info(
                frame,
                conf=cfg["conf"],
                iou=cfg["iou"],
                imgsz=cfg["imgsz"],
                agnostic_nms=cfg["agnostic_nms"],
                unique_cards=cfg["unique_cards"],
            )
            dets = smoother.update(raw_dets, min_hits=cfg["stabil"])
            game = group_and_evaluate(
                dets,
                distance_factor=cfg["dist"],
                opponents=cfg["opponents"],
            )
            dt = (time.perf_counter() - t0) * 1000.0
            with lock:
                shared["detections"] = dets
                shared["duplicates"] = dups
                shared["game"] = game
                shared["infer_ms"] = dt

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    # Zustand fuer Einzelbild / Snapshot-Modus
    static_raw: np.ndarray | None = None
    static_view: np.ndarray | None = None
    static_dets: list[dict] = []
    static_dups: list[str] = []
    static_game: dict = empty_game
    static_mode_label = "SNAPSHOT"
    last_static_params = None

    # Falls --image uebergeben wurde, Bild direkt laden und auswerten
    if args.image is not None:
        loaded = load_image_unicode(args.image)
        if loaded is None:
            raise SystemExit(f"Bild konnte nicht geladen werden: {args.image}")
        shared["paused"] = True
        static_raw = loaded
        static_mode_label = f"BILD: {args.image.name}"
        static_view, static_dets, static_dups, static_game, ms = analyze_static_image(
            static_raw, detector, state, calibrator, imgsz=1280
        )
        shared["infer_ms"] = ms
        last_static_params = (state["conf"], state["iou"], state["dist"], state["opponents"], calibrator.is_active)

    try:
        while True:
            state["conf"] = max(0.05, cv2.getTrackbarPos("Conf %", WINDOW) / 100.0)
            state["iou"] = max(0.10, cv2.getTrackbarPos("IoU %", WINDOW) / 100.0)
            state["dist"] = max(0.10, cv2.getTrackbarPos("Abstand %", WINDOW) / 100.0)
            state["stabil"] = max(1, cv2.getTrackbarPos("Stabil", WINDOW))

            if static_raw is not None:
                # Bei Parameteraenderung (Conf/IoU/Abstand/Gegner/Warp) Einzelbild neu auswerten
                cur_params = (state["conf"], state["iou"], state["dist"], state["opponents"], calibrator.is_active)
                if cur_params != last_static_params:
                    static_view, static_dets, static_dups, static_game, ms = analyze_static_image(
                        static_raw, detector, state, calibrator, imgsz=1280
                    )
                    shared["infer_ms"] = ms
                    last_static_params = cur_params
                display = draw_overlay(
                    static_view if static_view is not None else static_raw,
                    static_dets,
                    static_game,
                    state,
                    shared["infer_ms"],
                    mode_label=static_mode_label,
                    duplicates=static_dups,
                    calibrator=calibrator,
                )
            else:
                ok, raw_frame = cap.read()
                if not ok:
                    break
                frame = calibrator.warp(raw_frame)
                with lock:
                    shared["frame"] = frame
                    dets = list(shared["detections"])
                    dups = list(shared["duplicates"])
                    game = shared["game"]
                    ms = shared["infer_ms"]
                display = draw_overlay(
                    frame,
                    dets,
                    game,
                    state,
                    ms,
                    mode_label="LIVE",
                    duplicates=dups,
                    calibrator=calibrator,
                )

            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("1"):
                state["imgsz"] = 640
            elif key == ord("2"):
                state["imgsz"] = 960
            elif key == ord("3"):
                state["imgsz"] = 1280
            elif key == ord("a"):
                state["agnostic_nms"] = not state["agnostic_nms"]
            elif key == ord("d"):
                state["unique_cards"] = not state["unique_cards"]
            elif key in (ord("+"), ord("=")):
                state["opponents"] = min(8, state["opponents"] + 1)
            elif key in (ord("-"), ord("_")):
                state["opponents"] = max(1, state["opponents"] - 1)
            elif key == ord("k"):
                calibrator.toggle()
                with lock:
                    shared["reset_smoother"] = True
            elif key == ord("b"):
                # Lokales Foto per Dateidialog laden (Lastenheft 5.2)
                img_path = pick_image_file()
                if img_path is not None:
                    loaded = load_image_unicode(img_path)
                    if loaded is not None:
                        shared["paused"] = True
                        static_raw = loaded
                        static_mode_label = f"BILD: {img_path.name}"
                        last_static_params = None
                    else:
                        print(f"Konnte Bild nicht oeffnen: {img_path}")
            elif key == ord("c"):
                # Zurueck in den Live-Webcam-Modus wechseln
                if has_camera:
                    static_raw = None
                    static_view = None
                    shared["paused"] = False
                    with lock:
                        shared["reset_smoother"] = True
            elif key == ord("r"):
                with lock:
                    shared["reset_smoother"] = True
                    shared["detections"] = []
                    shared["duplicates"] = []
                    shared["game"] = empty_game
            elif key == ord(" "):
                # Leertaste: 1280px-Hochaufloesungs-Snapshot ohne Glaettungs-Verzoegerung
                if static_raw is None and shared["frame"] is not None:
                    shared["paused"] = True
                    static_raw = shared["frame"].copy()
                    static_mode_label = "SNAPSHOT (Space/C = weiter)"
                    last_static_params = None
                elif has_camera:
                    static_raw = None
                    static_view = None
                    shared["paused"] = False
            elif key == ord("s"):
                SAVE_DIR.mkdir(parents=True, exist_ok=True)
                out_path = SAVE_DIR / f"poker_ki_{int(time.time())}.jpg"
                cv2.imwrite(str(out_path), display)
                print(f"Screenshot gespeichert: {out_path}")
    finally:
        shared["running"] = False
        if has_camera:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
