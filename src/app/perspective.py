"""Perspektivkorrektur (4-Eck-Kalibrierung) fuer die Poker-KI (Lastenheft F1).

Ermoeglicht es dem Benutzer, vier Eckpunkte der Spielflaeche im Kamerabild
anzuklicken (Oben-Links, Oben-Rechts, Unten-Rechts, Unten-Links). Daraus wird
eine Homographie-Matrix berechnet, die das schraege Kamerabild in eine gerade
Vogelperspektive (Top-Down-Ansicht) entzerrt.
"""
from __future__ import annotations

import cv2
import numpy as np

# Reihenfolge der vier anzuklickenden Tischecken
CORNER_LABELS = ("1: OL", "2: OR", "3: UR", "4: UL")


class PerspectiveCalibrator:
    """Verwaltet die interaktive 4-Punkt-Kalibrierung und Bildentzerrung."""

    def __init__(self, out_width: int = 1280, out_height: int = 720):
        self.out_width = out_width
        self.out_height = out_height
        self.points: list[tuple[int, int]] = []
        self.calibrating: bool = False
        self.matrix: np.ndarray | None = None

    @property
    def is_active(self) -> bool:
        """True, sobald 4 Punkte gesetzt wurden und die Entzerrung aktiv ist."""
        return self.matrix is not None

    def start_calibration(self) -> None:
        """Startet eine neue 4-Punkt-Kalibrierung und loescht vorherige Punkte."""
        self.points.clear()
        self.matrix = None
        self.calibrating = True

    def reset(self) -> None:
        """Deaktiviert die Entzerrung und bricht eine laufende Kalibrierung ab."""
        self.points.clear()
        self.matrix = None
        self.calibrating = False

    def toggle(self) -> None:
        """Schaltet zwischen Kalibrierungsmodus und Zuruecksetzen um."""
        if self.calibrating or self.is_active:
            self.reset()
        else:
            self.start_calibration()

    def add_point(self, x: int, y: int) -> bool:
        """Fuegt einen angeklickten Eckpunkt hinzu. Gibt True zurueck, wenn alle 4 gesetzt sind."""
        if not self.calibrating:
            return False

        self.points.append((int(x), int(y)))
        if len(self.points) == 4:
            src = np.array(self.points, dtype=np.float32)
            dst = np.array(
                [
                    [0, 0],
                    [self.out_width - 1, 0],
                    [self.out_width - 1, self.out_height - 1],
                    [0, self.out_height - 1],
                ],
                dtype=np.float32,
            )
            # 3x3-Transformationsmatrix fuer die perspektivische Entzerrung berechnen
            self.matrix = cv2.getPerspectiveTransform(src, dst)
            self.calibrating = False
            return True
        return False

    def warp(self, frame: np.ndarray) -> np.ndarray:
        """Wendet die berechnete Vogelperspektive an (oder gibt das Originalbild zurueck)."""
        if self.matrix is None:
            return frame
        return cv2.warpPerspective(frame, self.matrix, (self.out_width, self.out_height))

    def draw_points(self, frame: np.ndarray) -> np.ndarray:
        """Zeichnet bereits gesetzte Eckpunkte und Verbindungslinien waehrend der Kalibrierung."""
        if not self.calibrating or not self.points:
            return frame

        out = frame.copy()
        for idx, (px, py) in enumerate(self.points):
            cv2.circle(out, (px, py), 8, (0, 230, 255), -1)
            cv2.circle(out, (px, py), 10, (20, 20, 20), 2)
            label = CORNER_LABELS[idx] if idx < len(CORNER_LABELS) else str(idx + 1)
            cv2.putText(
                out,
                label,
                (px + 12, max(24, py - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 230, 255),
                2,
            )

        # Bereits gesetzte Punkte mit Linien verbinden
        if len(self.points) >= 2:
            pts = np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], isClosed=False, color=(0, 230, 255), thickness=2)

        return out
