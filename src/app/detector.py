"""Lädt das Kartenmodell und filtert unsichere Erkennungen."""
"""YOLO-Kartendetektor mit GPU/CPU-Erkennung und Doppelbox-Filter."""
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "best.pt"


class CardDetector:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modell nicht gefunden: {self.model_path}")

        self.device = "0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(self.model_path))

    def detect(
        self,
        frame,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        agnostic_nms: bool = True,
        unique_cards: bool = True,
    ) -> list[dict]:
        """Gibt erkannte Karten als Liste von Dicts (label, conf, box) zurueck."""
        result = self.model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            agnostic_nms=agnostic_nms,
            device=self.device,
            verbose=False,
        )[0]

        detections = []
        for cls_id, box, score in zip(
            result.boxes.cls.tolist(),
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
        ):
            label = self.model.names[int(cls_id)]
            detections.append({
                "label": label,
                "conf": float(score),
                "box": tuple(map(int, box)),
            })

        # Nach Sicherheit sortieren (hoechste zuerst)
        detections.sort(key=lambda d: d["conf"], reverse=True)

        if unique_cards:
            seen = set()
            filtered = []
            for d in detections:
                if d["label"] not in seen:
                    seen.add(d["label"])
                    filtered.append(d)
            detections = filtered

        return detections