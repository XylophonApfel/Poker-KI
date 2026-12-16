"""Vorlabelt neue Serien mit models/best.pt (1280px) und teilt sie in 2 Label-Studio-JSONs."""
import argparse
import json
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW, list_images  # noqa: E402

# Standardmaessig vorgewaehlte neue Serien-Ordnernamen aus raw_data/:
NEUE_SERIEN = [
    "serie_15_webcam",
]

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "best.pt"
CONF = 0.25
IMGSZ = 1280


def main():
    ap = argparse.ArgumentParser(description="Pre-Labeling neuer Serien fuer Label Studio (2 Teile)")
    ap.add_argument("--serien", nargs="+", default=NEUE_SERIEN, help="Ordnernamen in raw_data/")
    ap.add_argument("--prefix", default="prelabel_serie15", help="Dateiname-Praefix fuer Teil 1 & Teil 2")
    ap.add_argument("--conf", type=float, default=CONF, help="Konfidenzschwelle (Standard: 0.25)")
    ap.add_argument("--imgsz", type=int, default=IMGSZ, help="Bildgroesse (Standard: 1280)")
    args = ap.parse_args()

    model = YOLO(str(MODEL_PATH))
    imgs = []
    for ordner in args.serien:
        pfad = RAW / ordner
        if not pfad.exists():
            raise SystemExit(f"Ordner nicht gefunden: {pfad}")
        imgs.extend(list_images(pfad, recursive=True))

    print(f"Vorlabele {len(imgs)} Bilder mit {MODEL_PATH.name} (imgsz={args.imgsz}, conf={args.conf})...")
    tasks = []
    total_boxes = 0

    for idx, img in enumerate(imgs, 1):
        r = model.predict(
            str(img),
            conf=args.conf,
            imgsz=args.imgsz,
            agnostic_nms=True,
            verbose=False,
        )[0]

        h, w = r.orig_shape
        results = []
        for cls_id, box, score in zip(
            r.boxes.cls.tolist(),
            r.boxes.xyxy.tolist(),
            r.boxes.conf.tolist(),
        ):
            x1, y1, x2, y2 = box
            results.append({
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "score": round(float(score), 4),
                "value": {
                    "x": round(x1 / w * 100, 3),
                    "y": round(y1 / h * 100, 3),
                    "width": round((x2 - x1) / w * 100, 3),
                    "height": round((y2 - y1) / h * 100, 3),
                    "rotation": 0,
                    "rectanglelabels": [model.names[int(cls_id)]],
                },
            })

        rel = img.relative_to(RAW).as_posix()
        task = {"data": {"image": f"/data/local-files/?d={rel}"}}
        if results:
            task["predictions"] = [{
                "model_version": "yolo11m_1280_v2",
                "result": results,
            }]
        total_boxes += len(results)
        tasks.append(task)
        print(f"\rBild {idx}/{len(imgs)} -> {len(results)} Karten erkannt", end="", flush=True)

    print()
    mitte = len(tasks) // 2
    teil1 = RAW / f"{args.prefix}_teil1.json"
    teil2 = RAW / f"{args.prefix}_teil2.json"

    teil1.write_text(json.dumps(tasks[:mitte], indent=2, ensure_ascii=False), encoding="utf-8")
    teil2.write_text(json.dumps(tasks[mitte:], indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Fertig! Insgesamt {total_boxes} Karten-Boxen vorerkannt (Schnitt: {total_boxes / max(1, len(tasks)):.1f} pro Bild)")
    print(f"Teil 1: {len(tasks[:mitte])} Bilder -> {teil1}")
    print(f"Teil 2: {len(tasks[mitte:])} Bilder -> {teil2}")


if __name__ == "__main__":
    main()
