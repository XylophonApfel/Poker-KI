"""Erzeugt eine Label-Studio-Importdatei mit bestehenden YOLO-Boxen fuer Serien 06-10."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, RAW, list_images  # noqa: E402

FROM_NAME = "label"
TO_NAME = "image"
LABELS_DIR = RAW / "labels_raw"

SERIEN = [
    "serie_06_tisch_schraeg",
    "serie_07_licht_schatten",
    "serie_08_abstand_karten",
    "serie_09_poker_layout_abstand_bild",
    "serie_10_hand_nah",
]


def main():
    tasks = []
    for ordner in SERIEN:
        ordner_pfad = RAW / ordner
        if not ordner_pfad.exists():
            print(f"Warnung: Ordner nicht gefunden -> {ordner_pfad}")
            continue

        for img in list_images(ordner_pfad, recursive=True):
            rel_pfad = img.relative_to(RAW).as_posix()
            lbl_pfad = LABELS_DIR / f"{img.stem}.txt"
            result_eintraege = []

            if lbl_pfad.exists():
                for line in lbl_pfad.read_text(encoding="utf-8").splitlines():
                    p = line.split()
                    if len(p) == 5 and p[0].isdigit():
                        cid = int(p[0])
                        xc, yc, bw, bh = map(float, p[1:])
                        result_eintraege.append({
                            "from_name": FROM_NAME,
                            "to_name": TO_NAME,
                            "type": "rectanglelabels",
                            "value": {
                                "x": round((xc - bw / 2) * 100, 3),
                                "y": round((yc - bh / 2) * 100, 3),
                                "width": round(bw * 100, 3),
                                "height": round(bh * 100, 3),
                                "rotation": 0,
                                "rectanglelabels": [CLASSES[cid]],
                            },
                        })

            task = {"data": {"image": f"/data/local-files/?d={rel_pfad}"}}
            if result_eintraege:
                task["annotations"] = [{"result": result_eintraege}]
            tasks.append(task)

    out_pfad = RAW / "import_serien_06_10.json"
    out_pfad.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Fertig! {len(tasks)} Bilder mit bestehenden Boxen vorbereitet -> {out_pfad}")


if __name__ == "__main__":
    main()