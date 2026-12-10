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
import ctypes
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

# Windows DPI-Skalierung aktivieren, damit Schriftarten 1:1 gestochen scharf bleiben
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

from detector import CardDetector, DEFAULT_MODEL, MODELS_DIR, ROOT, discover_models
from perspective import PerspectiveCalibrator
from poker_logic import group_and_evaluate
from ui import UIInteraction, ZONE_SPLIT_RATIO, draw_overlay

WINDOW = "Poker-KI - Texas Hold'em Assistent"
SAVE_DIR = ROOT / "results" / "live_test"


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
        zone_mode=state.get("zone_mode", False),
        zone_split_y=work_img.shape[0] * ZONE_SPLIT_RATIO,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return work_img, dets, dups, game, ms


def open_camera(index: int) -> cv2.VideoCapture | None:
    """Oeffnet eine Kamera ueber DirectShow (Windows) und setzt 1280x720."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def discover_cameras(max_index: int = 5) -> tuple[list[int], list[int]]:
    """Sucht verfuegbare Kameras und unterscheidet aktive (echtes Bild) von leeren/virtuellen."""
    available: list[int] = []
    active: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            continue
        available.append(idx)
        # Zwei Frames lesen, um inaktive virtuelle Webcams (schwarzes Bild, z. B. Iriun) zu erkennen
        ok, frame = cap.read()
        if ok and frame is not None and float(frame.mean()) <= 2.0:
            ok, frame = cap.read()
        if ok and frame is not None and float(frame.mean()) > 2.0:
            active.append(idx)
        cap.release()
    return available, active


def main() -> None:
    ap = argparse.ArgumentParser(description="Poker-KI: Offline-Webcam- & Bild-Assistent")
    ap.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Kamera-Index (Standard: automatische Erkennung aktiver USB-Webcams)",
    )
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Pfad zum lokal gespeicherten Modell (best.pt)")
    ap.add_argument("--image", type=Path, default=None, help="Optional: Einzelbild direkt laden (kein Kamerazwang)")
    ap.add_argument("--opponents", type=int, default=1, help="Gegneranzahl im Solo-Modus (1-8, Standard: 1)")
    args = ap.parse_args()

    print("Lade lokales KI-Modell...")
    available_models = discover_models(MODELS_DIR, ensure_path=args.model)
    active_model_idx = 0
    for i, m in enumerate(available_models):
        if m["path"].resolve() == args.model.resolve():
            active_model_idx = i
            break
    detector = CardDetector(available_models[active_model_idx]["path"] if available_models else args.model)
    is_gpu = detector.device != "cpu"
    default_imgsz = 1280 if is_gpu else 640
    default_stabil = 3 if is_gpu else 2
    print(
        f"Modell geladen auf: {detector.device.upper()} | Aktiv: "
        f"{available_models[active_model_idx]['label'] if available_models else args.model.name} "
        f"({len(available_models)} Modelle im Dropdown verfuegbar)"
    )

    # Verfuegbare Kameras ermitteln und automatisch die erste aktive Kamera (z. B. USB-Webcam) waehlen
    available_cams, active_cams = discover_cameras(max_index=5)
    if args.camera is not None:
        cam_idx = args.camera
        if cam_idx not in available_cams:
            available_cams.append(cam_idx)
    elif active_cams:
        # Wenn mehrere aktive Kameras vorhanden sind (z. B. interne + USB), letzte/externe bevorzugen
        cam_idx = active_cams[-1]
    elif available_cams:
        cam_idx = available_cams[0]
    else:
        cam_idx = 0

    cap = open_camera(cam_idx)
    has_camera = cap is not None
    if has_camera:
        print(f"Verfuegbare Kameras: {available_cams} (aktiv: {active_cams}) -> gewaehlt: Kamera {cam_idx}")
    elif args.image is None:
        raise SystemExit(
            f"Kamera {cam_idx} konnte nicht geoeffnet werden. "
            "Starte mit --image <pfad.jpg>, um ein lokales Bild ohne Webcam zu analysieren."
        )

    state = {
        "conf": 0.25,
        "iou": 0.45,
        "dist": 0.35,
        "stabil": default_stabil,
        "imgsz": default_imgsz,
        "agnostic_nms": True,
        "unique_cards": True,
        "opponents": max(1, min(8, args.opponents)),
        "zone_mode": True,
    }

    calibrator = PerspectiveCalibrator(out_width=1280, out_height=720)
    ui = UIInteraction()

    # Fenster direkt maximiert starten und Bild 1:1 in exakter Fenstergroesse rendern
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW)
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
    except Exception:
        pass
    is_fullscreen = False

    # Maus-Callback fuer moderne Sidebar-Regler, Buttons und 4-Eck-Kalibrierung
    def on_mouse(event, x, y, _flags, _param):
        ui.handle_mouse(event, x, y, state, calibrator)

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
                zone_mode=cfg.get("zone_mode", False),
                zone_split_y=frame.shape[0] * ZONE_SPLIT_RATIO,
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
        last_static_params = (
            state["conf"], state["iou"], state["dist"],
            state["opponents"], state["zone_mode"], calibrator.is_active, active_model_idx,
        )

    try:
        while True:
            # Aktuelle Fenstergroesse abfragen, damit UI immer 1:1 den gesamten Bildschirm fuellt
            try:
                _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW)
                target_size = (win_w, win_h) if (win_w >= 800 and win_h >= 500) else None
            except Exception:
                target_size = None

            if static_raw is not None:
                # Bei Parameter- oder Modellwechsel Einzelbild sofort neu auswerten
                cur_params = (
                    state["conf"], state["iou"], state["dist"],
                    state["opponents"], state["zone_mode"], calibrator.is_active, active_model_idx,
                )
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
                    ui=ui,
                    target_size=target_size,
                    models=available_models,
                    active_model_idx=active_model_idx,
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
                    mode_label=f"LIVE · Kam {cam_idx}",
                    duplicates=dups,
                    calibrator=calibrator,
                    ui=ui,
                    target_size=target_size,
                    models=available_models,
                    active_model_idx=active_model_idx,
                )

            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF

            # Pruefen, ob das Fenster ueber das [X]-Kreuz geschlossen wurde
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

            # Tastatureingaben und Maus-Button-Klicks einheitlich als Aktionen verarbeiten
            actions: list[str] = list(ui.pending_actions)
            ui.pending_actions.clear()

            key_map = {
                ord("q"): "quit", 27: "quit",
                ord("1"): "res_640", ord("2"): "res_960", ord("3"): "res_1280",
                ord("a"): "toggle_agnostic", ord("d"): "toggle_unique",
                ord("z"): "toggle_zone",
                ord("+"): "opp_plus", ord("="): "opp_plus",
                ord("-"): "opp_minus", ord("_"): "opp_minus",
                ord("k"): "toggle_warp", ord("b"): "load_img",
                ord("w"): "switch_cam", ord("c"): "live_cam",
                ord("f"): "toggle_fullscreen", ord("m"): "next_model",
                ord("r"): "reset", ord(" "): "scan", ord("s"): "screenshot",
            }
            if key in key_map:
                actions.append(key_map[key])

            should_quit = False
            for act in actions:
                if act == "quit":
                    should_quit = True
                    break
                elif act == "res_640":
                    state["imgsz"] = 640
                elif act == "res_960":
                    state["imgsz"] = 960
                elif act == "res_1280":
                    state["imgsz"] = 1280
                elif act == "toggle_agnostic":
                    state["agnostic_nms"] = not state["agnostic_nms"]
                elif act == "toggle_unique":
                    state["unique_cards"] = not state["unique_cards"]
                elif act == "toggle_zone":
                    state["zone_mode"] = not state["zone_mode"]
                    print(f"Zonen-Modus (Oben=Board, Unten=Spieler): {'AN' if state['zone_mode'] else 'AUS'}")
                elif act == "opp_plus":
                    state["opponents"] = min(8, state["opponents"] + 1)
                elif act == "opp_minus":
                    state["opponents"] = max(1, state["opponents"] - 1)
                elif act == "toggle_warp":
                    calibrator.toggle()
                    with lock:
                        shared["reset_smoother"] = True
                elif act == "load_img":
                    img_path = pick_image_file()
                    if img_path is not None:
                        loaded = load_image_unicode(img_path)
                        if loaded is not None:
                            shared["paused"] = True
                            static_raw = loaded
                            static_mode_label = f"BILD · {img_path.name}"
                            last_static_params = None
                        else:
                            print(f"Konnte Bild nicht oeffnen: {img_path}")
                elif act == "switch_cam":
                    if len(available_cams) > 1:
                        next_pos = (available_cams.index(cam_idx) + 1) % len(available_cams) if cam_idx in available_cams else 0
                        next_idx = available_cams[next_pos]
                        new_cap = open_camera(next_idx)
                        if new_cap is not None:
                            if cap is not None:
                                cap.release()
                            cap = new_cap
                            cam_idx = next_idx
                            has_camera = True
                            static_raw = None
                            static_view = None
                            shared["paused"] = False
                            with lock:
                                shared["reset_smoother"] = True
                                shared["detections"] = []
                                shared["duplicates"] = []
                                shared["game"] = empty_game
                            print(f"Gewechselt auf Kamera {cam_idx}")
                elif act == "live_cam":
                    if has_camera:
                        static_raw = None
                        static_view = None
                        shared["paused"] = False
                        with lock:
                            shared["reset_smoother"] = True
                elif act == "toggle_fullscreen":
                    is_fullscreen = not is_fullscreen
                    prop = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, prop)
                elif act == "next_model" or act.startswith("select_model:"):
                    if available_models:
                        if act == "next_model":
                            new_idx = (active_model_idx + 1) % len(available_models)
                        else:
                            new_idx = int(act.split(":", 1)[1])
                        if 0 <= new_idx < len(available_models) and new_idx != active_model_idx:
                            chosen = available_models[new_idx]
                            print(f"Wechsle KI-Modell -> {chosen['label']} ({chosen['filename']})...")
                            detector.switch_model(chosen["path"])
                            active_model_idx = new_idx
                            with lock:
                                shared["reset_smoother"] = True
                                shared["detections"] = []
                                shared["duplicates"] = []
                                shared["game"] = empty_game
                            print(f"Aktiv: {chosen['label']}")
                elif act == "reset":
                    with lock:
                        shared["reset_smoother"] = True
                        shared["detections"] = []
                        shared["duplicates"] = []
                        shared["game"] = empty_game
                elif act == "scan":
                    if static_raw is None and shared["frame"] is not None:
                        shared["paused"] = True
                        static_raw = shared["frame"].copy()
                        static_mode_label = "SNAPSHOT"
                        last_static_params = None
                    elif has_camera:
                        static_raw = None
                        static_view = None
                        shared["paused"] = False
                elif act == "screenshot":
                    SAVE_DIR.mkdir(parents=True, exist_ok=True)
                    out_path = SAVE_DIR / f"poker_ki_{int(time.time())}.jpg"
                    cv2.imwrite(str(out_path), display)
                    print(f"Screenshot gespeichert: {out_path}")

            if should_quit:
                break
    finally:
        shared["running"] = False
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
