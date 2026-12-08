"""YOLO-Kartendetektor mit automatischer GPU/CPU-Erkennung, Agnostic-NMS und Duplikatpruefung.

Laedt das lokal trainierte YOLO-Modell (models/best.pt) vollstaendig offline,
erkennt Spielkarten im Bild und filtert unsichere oder doppelte Erkennungen.
"""
from __future__ import annotations

from pathlib import Path
import torch
from ultralytics import YOLO

# Projektwurzel und Standardpfad zum lokal gespeicherten KI-Modell
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "best.pt"


class CardDetector:
    """Kapselt das Laden und Ausfuehren des trainierten YOLO-Kartenerkennungsmodells."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modell nicht gefunden: {self.model_path}")

        # Automatisch GPU (CUDA) nutzen, falls vorhanden - sonst lokalen CPU-Betrieb
        self.device = "0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(self.model_path))

    def detect_with_info(
        self,
        frame,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        agnostic_nms: bool = True,
        unique_cards: bool = True,
    ) -> tuple[list[dict], list[str]]:
        """Erkennt Spielkarten in einem Bild und meldet zusaetzlich erkannte Duplikate.

        Parameter:
            frame: OpenCV-Bild (BGR-NumPy-Array) oder Bildpfad.
            conf: Mindest-Konfidenzschwelle fuer gueltige Erkennungen (0.0 bis 1.0).
            iou: IoU-Schwelle fuer Non-Maximum-Suppression (NMS).
            imgsz: Zielaufloesung fuer die YOLO-Inferenz (z. B. 640, 960 oder 1280).
            agnostic_nms: Unterdrueckt sich stark ueberlappende Boxen auch ueber
                          verschiedene Klassen hinweg (verhindert Doppelboxen).
            unique_cards: Behaelt pro Spielkarte nur die sicherste Erkennung, da
                          jede Karte in einem 52er-Deck nur einmal existiert.

        Rueckgabe:
            (detections, duplicates):
              - detections: Liste aus Dicts mit 'label', 'conf' und 'box' (x1, y1, x2, y2)
              - duplicates: Liste von Kartennamen, die mehrfach im Bild gefunden wurden
        """
        result = self.model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            agnostic_nms=agnostic_nms,
            device=self.device,
            verbose=False,
        )[0]

        detections: list[dict] = []
        for cls_id, box, score in zip(
            result.boxes.cls.tolist(),
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
        ):
            label = self.model.names[int(cls_id)]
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
