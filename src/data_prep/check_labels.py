"""Erstellt Uebersichtsbilder (Kontaktboegen) aller Ausschnitte fuer bestimmte Klassen."""
import math
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, RAW, RESULTS, list_images  # noqa: E402

# Klassen, die du pruefen willst (beliebig erweiterbar):
PRUEFE_KLASSEN = ["pik_7", "kreuz_5", "karo_2", "karo_3", "herz_koenig"]

LABELS_DIR = RAW / "labels_raw"
OUT_DIR = RESULTS / "label_check"
TILE_W, TILE_H = 220, 300
COLS = 5


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bilder_map = {
        p.stem: p
        for p in list_images(RAW, recursive=True)
        if "backgrounds" not in p.parts
    }

    target_ids = {CLASSES.index(k): k for k in PRUEFE_KLASSEN}
    treffer = {k: [] for k in PRUEFE_KLASSEN}

    for txt in sorted(LABELS_DIR.glob("*.txt")):
        if txt.name == "classes.txt" or txt.stem not in bilder_map:
            continue
        for line in txt.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) == 5 and p[0].isdigit():
                cid = int(p[0])
                if cid in target_ids:
                    treffer[target_ids[cid]].append((bilder_map[txt.stem], list(map(float, p[1:]))))

    for klasse, items in treffer.items():
        if not items:
            print(f"{klasse}: 0 Treffer")
            continue

        rows = math.ceil(len(items) / COLS)
        canvas = Image.new("RGB", (COLS * TILE_W, rows * (TILE_H + 28)), (30, 30, 30))
        draw = ImageDraw.Draw(canvas)

        for idx, (img_path, (xc, yc, bw, bh)) in enumerate(items):
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w, int((xc + bw / 2) * w))
                y2 = min(h, int((yc + bh / 2) * h))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = im.crop((x1, y1, x2, y2))

            crop.thumbnail((TILE_W - 10, TILE_H - 10))
            col, row = idx % COLS, idx // COLS
            px = col * TILE_W + (TILE_W - crop.width) // 2
            py = row * (TILE_H + 28) + 24 + (TILE_H - crop.height) // 2
            canvas.paste(crop, (px, py))
            draw.text((col * TILE_W + 6, row * (TILE_H + 28) + 6), img_path.stem[:26], fill=(255, 255, 255))

        out_file = OUT_DIR / f"check_{klasse}.png"
        canvas.save(out_file)
        print(f"{klasse}: {len(items)} Ausschnitte -> {out_file}")


if __name__ == "__main__":
    main()