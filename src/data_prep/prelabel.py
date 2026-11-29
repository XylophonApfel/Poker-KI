"""Erzeugt Vor-Labels (prelabels.json) fuer gezielte neue Ordner in raw_data/."""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, MODELS, RAW, list_images  # noqa: E402

CONF_SCHWELLE = 0.25   # bewusst niedrig, damit moeglichst alle Karten gefunden werden
FROM_NAME = "label"    # Standardname in Label Studio (Object Detection Template)
TO_NAME = "image"

# Exakte Namen deiner neuen Unterordner in raw_data/:
NUR_ORDNER = [
    "serie_06_tisch_schraeg",
    "serie_07_licht_schatten",
    "serie_08_abstand_karten",
    "serie_09_poker_layout_abstand_bild",
    "serie_10_hand_nah",
]


def main():
    modell_pfad = MODELS / "best.pt"
    if not modell_pfad.exists():
        raise SystemExit(f"Kein Modell gefunden unter {modell_pfad}")

    neue_bilder = []
    for ordner in NUR_ORDNER:
        ordner_pfad = RAW / ordner
        if not ordner_pfad.exists():
            print(f"Warnung: Ordner nicht gefunden -> {ordner_pfad}")
            continue
        for img in list_images(ordner_pfad, recursive=True):
            neue_bilder.append(img)

    if not neue_bilder:
        print("Keine Bilder in den angegebenen Ordnern gefunden. Pruefe NUR_ORDNER.")
        return

    print(f"Starte Vor-Labeling fuer {len(neue_bilder)} neue Bilder ...")
    model = YOLO(str(modell_pfad))
    tasks = []

    for img in neue_bilder:
        rel_pfad = img.relative_to(RAW).as_posix()
        res = model.predict(str(img), conf=CONF_SCHWELLE, verbose=False)[0]

        result_eintraege = []
        for box in res.boxes:
            cid = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxyn[0].tolist()
            result_eintraege.append({
                "from_name": FROM_NAME,
                "to_name": TO_NAME,
                "type": "rectanglelabels",
                "value": {
                    "x": round(x1 * 100, 3),
                    "y": round(y1 * 100, 3),
                    "width": round((x2 - x1) * 100, 3),
                    "height": round((y2 - y1) * 100, 3),
                    "rotation": 0,
                    "rectanglelabels": [CLASSES[cid]],
                },
            })

        tasks.append({
            "data": {"image": f"/data/local-files/?d={rel_pfad}"},
            "predictions": [{"model_version": "best_pt", "result": result_eintraege}],
        })

    out_pfad = RAW / "prelabels.json"
    out_pfad.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Fertig! {len(tasks)} Bilder vorbereitet -> {out_pfad}")


if __name__ == "__main__":
    main()