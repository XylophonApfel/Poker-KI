"""YOLO-Kartendetektor mit automatischer GPU/CPU-Erkennung, Agnostic-NMS, Duplikatpruefung & Live-Modellwechsel.

Laedt lokal trainierte YOLO-Modelle (models/*.pt) vollstaendig offline, erkennt
Spielkarten im Bild, filtert unsichere/doppelte Erkennungen und erlaubt fuer die
Marktplatz-Praesentation den sofortigen Wechsel zwischen verschiedenen Trainingsstaenden.
"""
from __future__ import annotations

import threading
from pathlib import Path
import torch
from ultralytics import YOLO

# Projektwurzel und Standardpfad zum lokal gespeicherten finalen KI-Modell
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
DEFAULT_MODEL = MODELS_DIR / "best.pt"

# Klare Anzeigenamen & Kurzinfos fuer bekannte Trainingsstaende (aus Training/Evaluation)
KNOWN_MODELS: dict[str, tuple[str, str, int]] = {
    "best.pt": (
        "Final · YOLO11m 1280px (+Webcam)",
        "10.12. · 307 Bilder inkl. Webcam · mAP50 75 %",
        0,
    ),
    "v1_yolov8n_640_lokal_27-11.pt": (
        "V1 · YOLOv8n 640px (Lokal)",
        "27.11. · Lokal (~140 Bilder) · mAP50 10 %",
        1,
    ),
    "v2_yolo11m_1280_30-11.pt": (
        "V2 · YOLO11m 1280px (30.11.)",
        "30.11. · ~200 Bilder · mAP50 71 %",
        2,
    ),
    "v3_yolo11m_1280_split-test_05-12.pt": (
        "V3 · YOLO11m 1280px (Split-Test)",
        "05.12. · Vergleichslauf · mAP50 68 %",
        3,
    ),
    "v4_yolo11m_1280_05-12.pt": (
        "V4 · YOLO11m 1280px (ohne Webcam)",
        "05.12. · 263 Bilder · mAP50 74 %",
        4,
    ),
}


def discover_models(models_dir: Path = MODELS_DIR, ensure_path: Path | None = None) -> list[dict]:
    """Findet alle .pt-Modelle in models/ und ordnet ihnen klare Namen fuer das Dropdown zu."""
    paths: list[Path] = sorted(models_dir.glob("*.pt")) if models_dir.exists() else []
    if ensure_path is not None:
        ep = Path(ensure_path).resolve()
        if ep.exists() and all(p.resolve() != ep for p in paths):
            paths.append(ep)

    entries: list[tuple[int, str, dict]] = []
    for p in paths:
        if p.name in KNOWN_MODELS:
            label, subtitle, order = KNOWN_MODELS[p.name]
        else:
            # Beliebige neu hinzugefuegte .pt-Dateien automatisch sauber benennen
            clean = p.stem.replace("_", " ")
            size_mb = p.stat().st_size / 1_000_000
            label = clean[:28]
            subtitle = f"{p.name} ({size_mb:.1f} MB)"
            order = 50
        entries.append(
            (
                order,
                p.name.lower(),
                {
                    "path": p,
                    "label": label,
                    "subtitle": subtitle,
                    "filename": p.name,
                },
            )
        )

    entries.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in entries]


class CardDetector:
    """Kapselt das Laden, Cachen und Ausfuehren lokal trainierter YOLO-Modelle."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        self.device = "0" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()
        self._cache: dict[Path, YOLO] = {}
        self.model_path: Path = Path(model_path).resolve()
        self.model: YOLO = self._load_or_get(self.model_path)

    def _load_or_get(self, path: Path) -> YOLO:
        resolved = path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Modell nicht gefunden: {resolved}")
        if resolved not in self._cache:
            self._cache[resolved] = YOLO(str(resolved))
        return self._cache[resolved]

    def switch_model(self, model_path: Path | str) -> None:
        """Wechselt threadsicher und (nach erstem Laden) verzoegerungsfrei das aktive KI-Modell."""
        target = Path(model_path).resolve()
        new_model = self._load_or_get(target)
        with self._lock:
            self.model_path = target
            self.model = new_model

    def detect_with_info(
        self,
        frame,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        agnostic_nms: bool = True,
        unique_cards: bool = True,
    ) -> tuple[list[dict], list[str]]:
        """Erkennt Spielkarten in einem Bild und meldet zusaetzlich erkannte Duplikate."""
        with self._lock:
            active_model = self.model
            result = active_model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                agnostic_nms=agnostic_nms,
                device=self.device,
                verbose=False,
            )[0]
            names = active_model.names

        detections: list[dict] = []
        for cls_id, box, score in zip(
            result.boxes.cls.tolist(),
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
        ):
            label = names[int(cls_id)]
            detections.append(
                {
                    "label": label,
                    "conf": float(score),
                    "box": tuple(map(int, box)),
                }
            )

        # Nach Erkennungssicherheit absteigend sortieren (sicherste Karte zuerst)
        detections.sort(key=lambda d: d["conf"], reverse=True)

        # Pruefen, ob dieselbe Karte mehrfach erkannt wurde (Plausibilitaetspruefung)
        seen: set[str] = set()
        duplicates: list[str] = []
        filtered: list[dict] = []
        for d in detections:
            lbl = d["label"]
            if lbl in seen:
                if lbl not in duplicates:
                    duplicates.append(lbl)
                if not unique_cards:
                    filtered.append(d)
            else:
                seen.add(lbl)
                filtered.append(d)

        return (filtered if unique_cards else detections), duplicates

    def detect(
        self,
        frame,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        agnostic_nms: bool = True,
        unique_cards: bool = True,
    ) -> list[dict]:
        """Abwaertskompatible Kurzform: gibt nur die Liste der erkannten Karten zurueck."""
        detections, _ = self.detect_with_info(
            frame=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            agnostic_nms=agnostic_nms,
            unique_cards=unique_cards,
        )
        return detections
