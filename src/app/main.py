"""Live-Webcam-Test fuer die Poker-KI mit Spieler-Gruppierung, Gewinnchancen & Glaettung."""
import argparse
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
import cv2

from detector import CardDetector, DEFAULT_MODEL, ROOT
from poker_logic import group_and_evaluate

WINDOW = "Poker-KI Live-Test"
SAVE_DIR = ROOT / "results" / "live_test"


class TemporalSmoother:
    """Filtert flackernde Erkennungen ueber ein gleitendes Frame-Fenster."""

    def __init__(self, max_window: int = 8):
        self.history: deque[list[dict]] = deque(maxlen=max_window)

    def clear(self):
        self.history.clear()

    def update(self, detections: list[dict], min_hits: int = 2) -> list[dict]:
        self.history.append(detections)
        if min_hits <= 1:
            return detections

        window_size = min_hits + 2
        recent = list(self.history)[-window_size:]

        by_label: dict[str, list[dict]] = defaultdict(list)
        for frame_dets in recent:
            for d in frame_dets:
                by_label[d["label"]].append(d)

        smoothed = []
        for label, items in by_label.items():
            if len(items) < min_hits:
                continue
            # Box ueber die letzten 3 Treffer mitteln (ruhiger Rahmen, reagiert trotzdem fix)
            latest = items[-3:]
            avg_box = tuple(
                int(round(sum(x["box"][i] for x in latest) / len(latest)))
                for i in range(4)
            )
            avg_conf = sum(x["conf"] for x in items) / len(items)
            smoothed.append({
                "label": label,
                "conf": avg_conf,
                "box": avg_box,
            })

        smoothed.sort(key=lambda d: d["conf"], reverse=True)
        return smoothed


def draw_group_box(img, box, title, color, thickness=2):
    x1, y1, x2, y2 = box
    pad = 10
    gx1, gy1 = max(0, x1 - pad), max(0, y1 - pad)
    gx2, gy2 = min(img.shape[1] - 1, x2 + pad), min(img.shape[0] - 1, y2 + pad)

    cv2.rectangle(img, (gx1, gy1), (gx2, gy2), color, thickness)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    ty1 = max(76, gy1 - th - 10)
    cv2.rectangle(img, (gx1, ty1), (gx1 + tw + 10, ty1 + th + 8), color, -1)
    cv2.putText(img, title, (gx1 + 5, ty1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)


def draw_overlay(frame, detections, game, state, infer_ms, frozen=False):
    out = frame.copy()
    h, w = out.shape[:2]

    # Einzelne Kartenboxen zeichnen
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        is_red = d["label"].startswith(("herz_", "karo_"))
        color = (70, 80, 235) if is_red else (220, 185, 50)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{d['label']} {d['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, text, (x1 + 3, max(th + 2, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Board-Gruppe einzeichnen
    if game["board"]:
        b = game["board"]
        draw_group_box(out, b["box"], f"BOARD ({len(b['cards'])} Karten)", (240, 240, 240), 2)

    # Spieler-Gruppen einzeichnen (Favorit leuchtend gruen)
    for p in game["players"]:
        if p["equity"] is not None:
            tag = " [FAVORIT]" if p["is_leader"] else ""
            title = f"{p['name']}: {p['equity']:.0f}% | {p['hand']}{tag}"
        else:
            title = f"{p['name']} | {p['hand']}"
        color = (70, 235, 100) if p["is_leader"] else (255, 175, 60)
        draw_group_box(out, p["box"], title, color, 3 if p["is_leader"] else 2)

    # Unvollstaendige Gruppen (z. B. 1 einzelne Karte) grau markieren
    for o in game["other"]:
        n = len(o["detections"])
        draw_group_box(out, o["box"], f"Gruppe ({n} Karte{'n' if n != 1 else ''})", (160, 160, 160), 1)

    # Info-Leiste oben
    cv2.rectangle(out, (0, 0), (w, 72), (25, 25, 25), -1)
    status = "SNAPSHOT (Space = weiter)" if frozen else f"LIVE | {infer_ms:.0f} ms"

    leaders = [p for p in game["players"] if p["is_leader"]]
    if len(leaders) == 1:
        lead = leaders[0]
        summary = f"Favorit: {lead['name']} ({lead['equity']:.0f}% - {lead['hand']})"
    elif len(leaders) > 1:
        names = " & ".join(p["name"] for p in leaders)
        summary = f"Gleichstand: {names} ({leaders[0]['equity']:.0f}%)"
    elif len(game["players"]) == 1:
        summary = f"1 Spieler erkannt ({game['players'][0]['hand']}) - warte auf 2. Spieler"
    else:
        summary = f"{len(detections)} Karten erkannt (2er-Gruppen = Spieler, 3-5 = Board)"

    stabil_txt = "AUS" if state["stabil"] <= 1 else f"{state['stabil']}/{state['stabil'] + 2}"
    line2 = (
        f"imgsz={state['imgsz']}  conf={state['conf']:.2f}  abstand={state['dist']:.2f}x  "
        f"stabil={stabil_txt}  agnostic={'AN' if state['agnostic_nms'] else 'AUS'}  |  {status}"
    )
    cv2.putText(out, summary, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (80, 235, 120), 2)
    cv2.putText(out, line2, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

    # Tasten-Hilfe unten
    help_txt = "[1/2/3] 640/960/1280px | [A] Agnostic | [D] Unique | [R] Reset | [Space] 1280px-Scan | [S] Foto | [Q] Ende"
    cv2.rectangle(out, (0, h - 28), (w, h), (25, 25, 25), -1)
    cv2.putText(out, help_txt, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description="Poker-KI Live-Webcam-Tester")
    ap.add_argument("--camera", type=int, default=0, help="Kamera-Index (Standard: 0)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Pfad zu best.pt")
    args = ap.parse_args()

    print("Lade Modell...")
    detector = CardDetector(args.model)
    is_gpu = detector.device != "cpu"
    default_imgsz = 1280 if is_gpu else 640
    default_stabil = 3 if is_gpu else 2
    print(f"Modell geladen auf: {detector.device.upper()} (Start: {default_imgsz}px, Stabil={default_stabil})")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} konnte nicht geoeffnet werden.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    state = {
        "conf": 0.25,
        "iou": 0.45,
        "dist": 0.80,
        "stabil": default_stabil,
        "imgsz": default_imgsz,
        "agnostic_nms": True,
        "unique_cards": True,
    }

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Conf %", WINDOW, int(state["conf"] * 100), 95, lambda _: None)
    cv2.createTrackbar("IoU %", WINDOW, int(state["iou"] * 100), 90, lambda _: None)
    cv2.createTrackbar("Abstand %", WINDOW, int(state["dist"] * 100), 250, lambda _: None)
    cv2.createTrackbar("Stabil", WINDOW, state["stabil"], 5, lambda _: None)

    smoother = TemporalSmoother(max_window=8)
    empty_game = {"board": None, "players": [], "other": []}
    lock = threading.Lock()
    shared = {
        "frame": None,
        "detections": [],
        "game": empty_game,
        "infer_ms": 0.0,
        "running": True,
        "paused": False,
        "reset_smoother": False,
    }

    def worker():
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
            raw_dets = detector.detect(
                frame,
                conf=cfg["conf"],
                iou=cfg["iou"],
                imgsz=cfg["imgsz"],
                agnostic_nms=cfg["agnostic_nms"],
                unique_cards=cfg["unique_cards"],
            )
            dets = smoother.update(raw_dets, min_hits=cfg["stabil"])
            game = group_and_evaluate(dets, distance_factor=cfg["dist"])
            dt = (time.perf_counter() - t0) * 1000
            with lock:
                shared["detections"] = dets
                shared["game"] = game
                shared["infer_ms"] = dt

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    frozen_frame = None
    frozen_dets = []
    frozen_game = empty_game
    last_frozen_dist = state["dist"]

    try:
        while True:
            state["conf"] = max(0.05, cv2.getTrackbarPos("Conf %", WINDOW) / 100.0)
            state["iou"] = max(0.10, cv2.getTrackbarPos("IoU %", WINDOW) / 100.0)
            state["dist"] = max(0.10, cv2.getTrackbarPos("Abstand %", WINDOW) / 100.0)
            state["stabil"] = max(1, cv2.getTrackbarPos("Stabil", WINDOW))

            if frozen_frame is not None:
                if abs(state["dist"] - last_frozen_dist) > 0.01:
                    frozen_game = group_and_evaluate(frozen_dets, distance_factor=state["dist"], simulations=500)
                    last_frozen_dist = state["dist"]
                display = draw_overlay(frozen_frame, frozen_dets, frozen_game, state, shared["infer_ms"], frozen=True)
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                with lock:
                    shared["frame"] = frame
                    dets = list(shared["detections"])
                    game = shared["game"]
                    ms = shared["infer_ms"]
                display = draw_overlay(frame, dets, game, state, ms, frozen=False)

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
            elif key == ord("r"):
                with lock:
                    shared["reset_smoother"] = True
                    shared["detections"] = []
                    shared["game"] = empty_game
            elif key == ord(" "):  # Leertaste: 1280px-Scan ohne Glaettungs-Verzoegerung
                if frozen_frame is None and shared["frame"] is not None:
                    shared["paused"] = True
                    frozen_frame = shared["frame"].copy()
                    t0 = time.perf_counter()
                    frozen_dets = detector.detect(
                        frozen_frame,
                        conf=state["conf"],
                        iou=state["iou"],
                        imgsz=1280,
                        agnostic_nms=state["agnostic_nms"],
                        unique_cards=state["unique_cards"],
                    )
                    frozen_game = group_and_evaluate(frozen_dets, distance_factor=state["dist"], simulations=500)
                    last_frozen_dist = state["dist"]
                    shared["infer_ms"] = (time.perf_counter() - t0) * 1000
                else:
                    frozen_frame = None
                    shared["paused"] = False
            elif key == ord("s"):
                SAVE_DIR.mkdir(parents=True, exist_ok=True)
                out_path = SAVE_DIR / f"test_{int(time.time())}.jpg"
                cv2.imwrite(str(out_path), display)
                print(f"Gespeichert: {out_path}")
    finally:
        shared["running"] = False
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()