"""Foto-Aufnahmetool fuer neue Trainingsbilder (100 % ohne Rahmen/Text im gespeicherten Bild).

Nutzt automatisch die angeschlossene USB-Webcam (z. B. Logitech C270 in 1280x720)
und speichert auf Tastendruck das reine, unveraenderte Kamerabild (ohne Overlays,
Rahmen oder Beschriftungen) direkt in raw_data/<serie>/ fuer spaeteres Labeling
und Nachtraining.

Startbeispiele:
    python src/data_prep/capture_photos.py
    python src/data_prep/capture_photos.py --serie serie_15_webcam
    python src/data_prep/capture_photos.py --camera 1
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "raw_data"
WINDOW = "Poker-KI - Trainingsbilder aufnehmen (speichert OHNE Rahmen)"


def open_camera(index: int) -> cv2.VideoCapture | None:
    """Oeffnet eine Kamera ueber DirectShow (Windows) in 1280x720 HD."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def discover_cameras(max_index: int = 5) -> tuple[list[int], list[int]]:
    """Findet alle Kameras und erkennt aktive Kameras mit echtem Bild (filtert schwarze virtuelle Kameras)."""
    available: list[int] = []
    active: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            continue
        available.append(idx)
        ok, frame = cap.read()
        if ok and frame is not None and float(frame.mean()) <= 2.0:
            ok, frame = cap.read()
        if ok and frame is not None and float(frame.mean()) > 2.0:
            active.append(idx)
        cap.release()
    return available, active


def save_clean_jpeg(path: Path, raw_frame: np.ndarray, quality: int = 98) -> bool:
    """Speichert das unveraenderte Originalbild verlustarm (auch bei Umlauten im Windows-Pfad)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception as exc:
        print(f"Fehler beim Speichern von {path}: {exc}")
        return False


def draw_preview_hud(
    raw_frame: np.ndarray,
    cam_idx: int,
    out_dir: Path,
    session_count: int,
    total_count: int,
    show_guide: bool,
    auto_mode: bool,
    auto_remaining: float,
    flash_active: bool,
    last_saved_name: str,
) -> np.ndarray:
    """Zeichnet Hilfsinfos NUR auf eine Vorschau-Kopie (das gespeicherte Foto bleibt 100 % roh!)."""
    preview = raw_frame.copy()
    h, w = preview.shape[:2]

    # Optionale Orientierungslinien (nur in der Vorschau sichtbar!)
    if show_guide:
        mid_y = int(h * 0.48)
        for x in range(0, w, 28):
            cv2.line(preview, (x, mid_y), (min(w - 1, x + 14), mid_y), (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(preview, "Orientierung (wird NICHT mitgespeichert)", (12, mid_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Obere Info-Leiste (halbtransparent)
    roi = preview[0:68, 0:w]
    dark = np.full_like(roi, (22, 24, 28), dtype=np.uint8)
    cv2.addWeighted(dark, 0.82, roi, 0.18, 0.0, roi)

    auto_txt = f"  |  AUTO-INTERVALL: {auto_remaining:.1f}s" if auto_mode else ""
    line1 = f"Kamera {cam_idx} ({w}x{h})  |  Neu aufgenommen: {session_count} (Ordner gesamt: {total_count}){auto_txt}"
    line2 = f"Zielordner: raw_data/{out_dir.name}  |  Letztes Bild: {last_saved_name or '-'}  (100% ohne Rahmen gespeichert)"
    cv2.putText(preview, line1, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (80, 230, 110), 2, cv2.LINE_AA)
    cv2.putText(preview, line2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 205, 215), 1, cv2.LINE_AA)

    # Untere Tasten-Hilfe
    roi_b = preview[h - 30 : h, 0:w]
    dark_b = np.full_like(roi_b, (22, 24, 28), dtype=np.uint8)
    cv2.addWeighted(dark_b, 0.82, roi_b, 0.18, 0.0, roi_b)
    help_txt = (
        "[Leertaste / S] Sauberes Foto speichern | [A] Auto-Timer (2.5s) | "
        "[X] Letztes Foto loeschen | [G] Hilfslinie | [W] Webcam wechseln | [Q] Ende"
    )
    cv2.putText(preview, help_txt, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 210, 210), 1, cv2.LINE_AA)

    # Kurzer gruener Rand-Blitz in der Vorschau als Feedback nach dem Ausloesen
    if flash_active:
        cv2.rectangle(preview, (0, 0), (w - 1, h - 1), (75, 235, 100), 10)

    return preview


def main() -> None:
    ap = argparse.ArgumentParser(description="Saubere Trainingsbilder ohne Rahmen aufnehmen")
    ap.add_argument("--serie", type=str, default="serie_15_webcam",
                    help="Unterordner in raw_data/ (Standard: serie_15_webcam)")
    ap.add_argument("--camera", type=int, default=None,
                    help="Kamera-Index (Standard: automatische Erkennung aktiver USB-Webcam)")
    ap.add_argument("--interval", type=float, default=2.5,
                    help="Sekunden zwischen Fotos im Auto-Modus [A] (Standard: 2.5)")
    args = ap.parse_args()

    out_dir = RAW_DATA / args.serie
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Suche angeschlossene Kameras...")
    available_cams, active_cams = discover_cameras(max_index=5)
    if args.camera is not None:
        cam_idx = args.camera
        if cam_idx not in available_cams:
            available_cams.append(cam_idx)
    elif active_cams:
        cam_idx = active_cams[-1]
    elif available_cams:
        cam_idx = available_cams[0]
    else:
        cam_idx = 0

    cap = open_camera(cam_idx)
    if cap is None:
        raise SystemExit(f"Kamera {cam_idx} konnte nicht geoeffnet werden.")

    print(f"Verfuegbare Kameras: {available_cams} (aktiv: {active_cams}) -> gewaehlt: Kamera {cam_idx}")
    print(f"Speicherort fuer rohe Trainingsfotos: {out_dir}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    saved_files: list[Path] = []
    show_guide = False
    auto_mode = False
    next_auto_time = 0.0
    flash_until = 0.0
    last_saved_name = ""

    def count_existing() -> int:
        return sum(1 for p in out_dir.glob("*.jpg"))

    total_count = count_existing()

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                break

            now = time.perf_counter()
            trigger_capture = False

            if auto_mode and now >= next_auto_time:
                trigger_capture = True
                next_auto_time = now + max(0.8, args.interval)

            auto_rem = max(0.0, next_auto_time - now) if auto_mode else 0.0
            preview = draw_preview_hud(
                raw_frame=raw_frame,
                cam_idx=cam_idx,
                out_dir=out_dir,
                session_count=len(saved_files),
                total_count=total_count,
                show_guide=show_guide,
                auto_mode=auto_mode,
                auto_remaining=auto_rem,
                flash_active=(now < flash_until),
                last_saved_name=last_saved_name,
            )
            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(1) & 0xFF

            # Pruefen, ob das Fenster ueber das [X]-Kreuz geschlossen wurde
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key in (ord("q"), 27):
                break
            elif key in (ord(" "), ord("s")):
                trigger_capture = True
            elif key == ord("a"):
                auto_mode = not auto_mode
                next_auto_time = time.perf_counter() + max(0.8, args.interval)
                print(f"Auto-Intervall: {'AN' if auto_mode else 'AUS'}")
            elif key == ord("g"):
                show_guide = not show_guide
            elif key in (ord("x"), 8):  # [X] oder Backspace loescht das letzte Bild
                if saved_files:
                    last_path = saved_files.pop()
                    if last_path.exists():
                        last_path.unlink()
                    total_count = count_existing()
                    last_saved_name = saved_files[-1].name if saved_files else ""
                    print(f"Letztes Foto geloescht: {last_path.name}")
            elif key == ord("w"):
                if len(available_cams) > 1:
                    next_pos = (available_cams.index(cam_idx) + 1) % len(available_cams) if cam_idx in available_cams else 0
                    next_idx = available_cams[next_pos]
                    new_cap = open_camera(next_idx)
                    if new_cap is not None:
                        cap.release()
                        cap = new_cap
                        cam_idx = next_idx
                        print(f"Gewechselt auf Kamera {cam_idx}")

            if trigger_capture:
                # WICHTIG: Es wird ausschliesslich raw_frame gespeichert (komplett ohne Text/Rahmen!)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                filename = f"{args.serie}_{stamp}.jpg"
                out_path = out_dir / filename
                if save_clean_jpeg(out_path, raw_frame):
                    saved_files.append(out_path)
                    total_count += 1
                    last_saved_name = filename
                    flash_until = time.perf_counter() + 0.18
                    print(f"[{len(saved_files)}] Gespeichert (ohne Rahmen): {out_path}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nFertig! {len(saved_files)} neue rohe Trainingsbilder gespeichert in: {out_dir}")


if __name__ == "__main__":
    main()
