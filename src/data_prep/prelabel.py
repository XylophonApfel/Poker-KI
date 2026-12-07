"""Vorlabelt neue Serien mit models/best.pt (1280px) und teilt sie in 2 Label-Studio-JSONs."""
import json
import sys
from pathlib import Path
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW, list_images  # noqa: E402

# HIER eure neuen Serien-Ordnernamen aus raw_data/ eintragen:
NEUE_SERIEN = [
    "serie_11_dunkle_bilder",
    "serie_12_DUnkler_boden_verdeckt"
]

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "best.pt"
CONF = 0.25
IMGSZ = 1280


def main():
    model = YOLO(str(MODEL_PATH))
    imgs = []
    for ordner in NEUE_SERIEN:
        pfad = RAW / ordner
        if not pfad.exists():
            raise SystemExit(f"Ordner nicht gefunden: {pfad}")
        imgs.extend(list_images(pfad, recursive=True))

    print(f"Vorlabele {len(imgs)} Bilder mit {MODEL_PATH.name} (imgsz={IMGSZ}, conf={CONF})...")
    tasks = []

    for idx, img in enumerate(imgs, 1):
        r = model.predict(
            str(img),
            conf=CONF,
            imgsz=IMGSZ,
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
                "model_version": "yolo11m_1280",
                "result": results,
            }]
        tasks.append(task)
        print(f"\rBild {idx}/{len(imgs)} -> {len(results)} Karten erkannt", end="", flush=True)

    print()
    mitte = len(tasks) // 2
    teil1 = RAW / "prelabel_teil1.json"
    teil2 = RAW / "prelabel_teil2.json"

    teil1.write_text(json.dumps(tasks[:mitte], indent=2, ensure_ascii=False), encoding="utf-8")
    teil2.write_text(json.dumps(tasks[mitte:], indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Fertig! Teil 1: {len(tasks[:mitte])} Bilder -> {teil1}")
    print(f"Fertig! Teil 2: {len(tasks[mitte:])} Bilder -> {teil2}")


if __name__ == "__main__":
    main()