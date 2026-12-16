# Poker-KI – Lokale Spielkartenerkennung & Texas-Hold'em-Assistent

**Team:** Pavlos Laskaridis, Aron Lanzendörfer (Klasse WIV2527, KiKon, Rudolf-Diesel-Fachschule Nürnberg)

Die **Poker-KI** ist eine vollständig **offline lauffähige** Python-Anwendung zur automatischen Erkennung von 52 französischen Spielkarten über Webcam oder Einzelbilddatei. Auf Basis eines selbst trainierten **YOLO11m**-Modells gruppiert die Anwendung die erkannten Karten automatisch in Spielerhände (2 Karten) und Gemeinschaftskarten/Board (3–5 Karten), erkennt die aktuelle Spielphase (Pre-Flop, Flop, Turn, River), bewertet die beste Pokerhand und berechnet in Echtzeit die Gewinnwahrscheinlichkeit (Equity in %).

---

## Projektstruktur

```text
Poker-KI/
├── dataset/                    # Aufgeteilter YOLO-Datensatz (train / val / test + data.yaml)
├── docs/                       # Schriftliche Projektdokumentation
│   ├── Evaluation_und_Trainingsverlauf.md
│   ├── Aenderungsprotokoll.md
│   └── Aufgabenverteilung_Vorlage.md
├── models/
│   └── best.pt                 # Finales trainiertes KI-Modell (yolo11m_1280_v2)
├── raw_data/                   # Selbst aufgenommene Originalbilder & Label-Studio-Export
├── results/
│   ├── zaehltabelle.csv/.png   # Verteilung der 52 Klassen (Originale, Augmentiert, Synthetisch)
│   ├── train/                  # Trainingsverlauf, args.yaml, Kurven von yolo11m_1280_v2
│   └── evaluation/             # Kennzahlen, Konfusionsmatrizen, Verwechslungen, Trainingsplot
├── src/
│   ├── config.py               # Zentrale Pfade und Laden der 52 Klassen
│   ├── data_prep/
│   │   ├── capture_photos.py   # Nimmt rohe Trainingsfotos mit der Webcam auf (ohne Rahmen)
│   │   ├── split_dataset.py    # Serienbasierter Split in train / val / test (ohne Leakage)
│   │   ├── augment.py          # Data Augmentation via Albumentations (nur train)
│   │   ├── generate_synthetic.py # Synthetische Copy-Paste-Trainingsbilder (nur train)
│   │   └── count_classes.py    # Erzeugt Zähltabelle und Balkendiagramm
│   ├── training/
│   │   ├── train.py            # Lokales Training mit Ultralytics YOLO
│   │   └── evaluate.py         # Automatisierte Evaluation (Accuracy, Precision, Recall, F1, mAP)
│   └── app/
│       ├── detector.py         # Offline-Modell-Loader, Agnostic-NMS & Duplikatprüfung
│       ├── perspective.py      # 4-Eck-Perspektivkorrektur (Vogelperspektive)
│       ├── poker_logic.py      # Gruppierung, Spielphase, Handbewertung & Equity-Berechnung
│       ├── ui.py               # Modernes UI-Rendering (Segoe UI, Kartensymbole, freie Kamerasicht)
│       └── main.py             # Hauptprogramm (Live-Webcam & Einzelbild-Analyse)
└── requirements.txt
```

---

## Installation (einmalig)

Voraussetzung: Python 3.10+ (getestet mit Python 3.13.7 unter Windows).

```powershell
pip install -r requirements.txt
```

Nach der Installation läuft die gesamte Anwendung **vollständig ohne Internetverbindung**.

---

## Start der Poker-KI-Anwendung

```powershell
# Live-Webcam (Standardkamera 0)
python src/app/main.py

# Alternative Kamera (z. B. USB-Webcam)
python src/app/main.py --camera 1

# Einzelbild direkt offline analysieren (auch ohne Webcam nutzbar)
python src/app/main.py --image dataset/images/test/<bildname>.jpg

# Solo-Modus mit z. B. 3 unbekannten Gegnern starten
python src/app/main.py --opponents 3
```

### Steuerung in der Anwendung

| Taste / Element | Funktion |
| :--- | :--- |
| **`[1]` / `[2]` / `[3]`** | Inferenz-Auflösung umschalten (`640 px` schnell auf CPU / `960 px` / `1280 px` maximale Schärfe) |
| **`[Leertaste]`** | 1280-px-Hochauflösungs-Snapshot einfrieren bzw. wieder fortsetzen |
| **`[M]`** *(oder Dropdown)* | **KI-Modell live wechseln** (z. B. `V1 YOLOv8n` ↔ `Final YOLO11m` für den Marktplatz-Vergleich) |
| **`[F]`** | Vollbildmodus umschalten |
| **`[Z]`** | **Zonen-Modus** an/aus (Standard: AN → obere Bildhälfte = immer Board, untere = Spieler) |
| **`[W]`** | Zwischen angeschlossenen Webcams wechseln (z. B. USB-Webcam ↔ interne/virtuelle Kamera) |
| **`[B]`** | Lokale Bilddatei (JPG/PNG) über Dateidialog laden und analysieren |
| **`[C]`** | Zurück in den Live-Webcam-Modus wechseln |
| **`[K]`** | 4-Eck-Perspektivkorrektur starten (4 Tischecken anklicken: OL → OR → UR → UL) bzw. zurücksetzen |
| **`[+]` / `[-]`** | Gegneranzahl (1–8) im Solo-Modus (1 erkannter Spieler) anpassen |
| **`[A]`** | Agnostic-NMS umschalten (unterdrückt Doppelboxen auf derselben Karte) |
| **`[D]`** | Duplikat-Filter (Unique Cards) umschalten |
| **`[R]`** | Zeitliche Glättung zurücksetzen |
| **`[S]`** | Aktuelle Ansicht als Screenshot in `results/live_test/` speichern |
| **`[Q]` / `Esc`** | Programm beenden |
| **Schieberegler** | Live-Anpassung von `Conf %`, `IoU %`, `Abstand %` (Gruppierung) und `Stabil` (Glättung) |

---

## Daten- & Evaluations-Pipeline reproduzieren

```powershell
# 0. Optional: Neue rohe Trainingsfotos per Webcam aufnehmen (100 % ohne Rahmen)
python src/data_prep/capture_photos.py --serie serie_15_webcam

# 1. Datensatz nach Aufnahmeserien aufteilen
python src/data_prep/split_dataset.py

# 2. Trainingsdaten augmentieren & synthetisch erweitern (nur train)
python src/data_prep/augment.py
python src/data_prep/generate_synthetic.py

# 3. Zähltabelle und Diagramm erzeugen
python src/data_prep/count_classes.py

# 4. Lokales Training starten (optional, fertiges Modell liegt unter models/best.pt)
python src/training/train.py

# 5. Automatisierte Evaluation auf den Testdaten ausführen
python src/training/evaluate.py
```

---

## Weiterführende Dokumentation

- [Evaluation & Trainingsverlauf](docs/Evaluation_und_Trainingsverlauf.md)
- [Änderungsprotokoll (Abweichungen von Lastenheft & Drehbuch)](docs/Aenderungsprotokoll.md)
- [Aufgabenverteilung & Projektverlauf](docs/Aufgabenverteilung_Vorlage.md)
