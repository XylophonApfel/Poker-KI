"""Wandelt alle .HEIC-Dateien in raw_data/ in .jpg um (inkl. richtiger Drehung)."""
from pathlib import Path
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()

raw_dir = Path("raw_data")
heic_dateien = [p for p in raw_dir.rglob("*") if p.suffix.lower() == ".heic"]

for p in heic_dateien:
    out = p.with_suffix(".jpg")
    with Image.open(p) as img:
        ImageOps.exif_transpose(img).convert("RGB").save(out, "JPEG", quality=95)
    p.unlink()

print(f"Fertig! {len(heic_dateien)} HEIC-Bilder in .jpg umgewandelt.")