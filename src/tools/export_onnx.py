"""Exportiert unser trainiertes YOLO-Modell fuer die Handy-App (docs/app/).

Die Handy-App laeuft im Browser und kann keine .pt-Datei lesen. Dieses Skript wandelt
models/best.pt in das Format ONNX um und legt es mit den Klassennamen hier ab:
  docs/app/model/model.onnx   das Modell (YOLO11m ca. 80 MB)
  docs/app/model/model.json   Bildgroesse, Klassennamen (Reihenfolge aus dem Modell), Version

Standardmaessig mit flexibler Bildgroesse ("dynamic"): In der App kann man dann unter
Einstellungen 640/960/1280 px waehlen. Kleiner = schneller und braucht weniger Speicher
(wichtig fuers iPhone), erkennt kleine Karten aber evtl. schlechter.

Aufruf (im Projektordner, venv aktiv):
  python src/tools/export_onnx.py                       # models/best.pt, Bildgroesse wie im Training
  python src/tools/export_onnx.py --static              # feste Bildgroesse (alte Variante)
  python src/tools/export_onnx.py --model models/v2_yolo11m_1280_30-11.pt

Danach docs/app/model/ committen und pushen. Die App laedt das neue Modell beim naechsten Oeffnen.
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "app" / "model"
GITHUB_LIMIT_MB = 100


def main():
    ap = argparse.ArgumentParser(description="YOLO-Modell als ONNX fuer die Handy-App exportieren")
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"), help="Pfad zur .pt-Datei")
    ap.add_argument("--imgsz", type=int, default=None, help="(groesste) Eingabegroesse (Standard: wie im Training)")
    ap.add_argument("--title", default=None, help="Anzeigename in der App (Standard: Dateiname)")
    ap.add_argument("--static", action="store_true", help="feste statt flexible Bildgroesse exportieren")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f"{model_path} fehlt. Erst trainieren bzw. best.pt nach models/ legen.")

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    train_args = (getattr(model, "ckpt", None) or {}).get("train_args", {}) or {}
    imgsz = args.imgsz or int(train_args.get("imgsz", 640))
    if imgsz % 32:
        sys.exit("--imgsz muss ein Vielfaches von 32 sein (z. B. 640, 960, 1280).")

    names = model.names
    names = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    print(f"Modell: {model_path.name} | Klassen: {len(names)} | imgsz: {imgsz}")

    # Ohne eingebautes NMS: die App macht NMS selbst (wie detector.py)
    dynamic = not args.static
    onnx_file = Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=dynamic))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / "model.onnx"
    shutil.move(str(onnx_file), target)

    size_mb = target.stat().st_size / 1_000_000
    meta = {
        "title": args.title or model_path.name,
        "source": model_path.name,
        "imgsz": imgsz,
        "dynamic": dynamic,
        "names": names,
        "version": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "size_mb": round(size_mb, 1),
    }
    (OUT_DIR / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Fertig: {target} ({size_mb:.1f} MB) + model.json")
    if size_mb > GITHUB_LIMIT_MB:
        print(f"ACHTUNG: groesser als {GITHUB_LIMIT_MB} MB - GitHub nimmt die Datei so nicht an.")
    elif size_mb > 50:
        print("Hinweis: ueber 50 MB. GitHub zeigt beim Push eine Warnung, das ist in Ordnung.")


if __name__ == "__main__":
    main()
