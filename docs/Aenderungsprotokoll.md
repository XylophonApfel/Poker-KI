# Änderungsprotokoll – Poker-KI

**Projekt:** Poker-KI (Lokale KI-Anwendung zur Spielkartenerkennung und Gewinnchancenberechnung)  
**Team:** Pavlos Laskaridis, Aron Lanzendörfer  
**Klasse:** WIV2527 | **Fach:** KiKon | **Lehrkraft:** Martin Hoffmann  
**Grundlage:** Vereinfachtes Lastenheft (Abgabe 12.11.2026) & Drehbuch zur Bilderstellung (Abgabe 18.11.2026)

Gemäß Aufgabenstellung (Abschnitt 2.1) sind Abweichungen gegenüber dem ursprünglichen Lastenheft und Drehbuch zulässig, sofern sie nachvollziehbar dokumentiert werden. Alle wesentlichen Änderungen während der Umsetzung sind nachfolgend festgehalten.

---

## Übersicht der Abweichungen

| Nr. | Bereich | Ursprüngliche Planung (Lastenheft / Drehbuch) | Tatsächliche Umsetzung | Technische Begründung |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **KI-Modell & Auflösung** | YOLOv8n (`yolov8n.pt`) bei Standardauflösung 640×640 px | **YOLO11m (`yolo11m.pt`)** bei **1280×1280 px** (finaler Lauf mit Webcam-Daten, `mAP50 = 0,746` lokal / `0,749` GPU) | Bei 640 px waren die kleinen Eck-Indizes (Wert & Farbe) bei mehreren Karten im Bild zu unscharf, was zu sehr niedriger Erkennungsrate führte (mAP50 < 0,20). Der Wechsel auf YOLO11m und 1280 px steigerte den mAP50 auf rund 0,75. |
| **2** | **Trainingshardware** | Rein lokales Training auf Schüler-Laptop / Heim-PC | Lokale Trainingsläufe auf CPU und NVIDIA GTX 1660 SUPER; finales hochauflösendes Training (1280 px) auf **Google Colab GPU**; **Inferenz & Anwendung 100 % lokal und offline** | Das lokale Training wurde erfolgreich umgesetzt und dokumentiert (Läufe 1–4). Für YOLO11m bei 1280×1280 px reichte der lokale VRAM (6 GB) bzw. die CPU-Rechenzeit nicht aus. Das trainierte Modell (`models/best.pt`) wird lokal gespeichert, geladen und vollständig offline ausgeführt. |
| **3** | **Umfang der Originalbilder** | Drehbuch-Ziel: ca. 400 Originalfotos / ca. 40 Vorkommen pro Karte | **307 gelabelte Originalfotos** mit **1.535 markierten Originalkarten** (26–33 Originale pro Klasse) über 14 Aufnahmeserien (inkl. `serie_15_webcam`) | Die geplante 52-Karten-Übersichtsserie erwies sich als kontraproduktiv (Karten zu klein, starker Einbruch der Accuracy) und wurde entfernt. Stattdessen wurden realitätsnahe Spielsituationen sowie 44 direkte USB-Webcam-Aufnahmen fotografiert und durch gezielte Trainingsdaten-Erweiterung ergänzt. |
| **4** | **Aufteilung Train / Val / Test** | Lastenheft: 80/20; Drehbuch: 70/15/15 nach Aufnahmeserien | **75,2 % Train (231 Bilder) / 16,3 % Val (50 Bilder) / 8,5 % Test (26 Bilder)** – strikt nach Aufnahmeserien getrennt (`dataset/split_info.csv`) | Die strikte Trennung nach kompletten Aufnahmeserien verhindert Data Leakage zuverlässig (keine identischen Hintergründe oder Lichtsituationen in Train und Test). Das Test-Set blieb über die Iterationen konstant, um alle Modelle fair 1:1 zu vergleichen. |
| **5** | **Data Augmentation & Synthese** | Klassische Transformationen (Drehung, Helligkeit, Kontrast, Rauschen, Zuschnitt) mit ca. 5–6 Varianten pro Bild | **924 klassisch augmentierte Bilder** (4 Varianten pro Trainings-Original via Albumentations, ohne horizontale Spiegelung) **+ 600 synthetische Copy-Paste-Bilder** (`generate_synthetic.py`) ausschließlich im Trainings-Split | Durch die 52 feingranularen Klassen fehlte den einzelnen Karten anfangs die Hintergrund- und Positionsvielfalt. Aus Trainings-Originalen ausgeschnittene Karten wurden auf variierenden Tischhintergründen neu arrangiert (nur im `train`-Ordner, kein Leakage in `val`/`test`). Horizontales Spiegeln (`fliplr=0.0`) und `randaugment` (`auto_augment=None`) wurden deaktiviert, damit Karten-Indizes und Farben unverfälscht bleiben. |
| **6** | **Klassenreihenfolge (`classes.txt`)** | Drehbuch: `0: kreuz_2 ... 51: karo_ass` | Alphabetische Reihenfolge von Label Studio (`0: herz_10 ... 51: pik_koenig`) in `raw_data/classes.txt` und `dataset/data.yaml` | Label Studio exportiert Klassen standardmäßig alphabetisch. Da `src/config.py` die Klassen automatisch aus `classes.txt` lädt, bleiben alle Skripte und die App vollständig konsistent. |
| **7** | **Konfidenzschwelle (`conf`)** | Lastenheft 5.3: feste Schwelle `conf >= 0.6` | Standardmäßig **`conf = 0.25`** (live per Schieberegler anpassbar von `0.05` bis `0.95`) + **Agnostic-NMS** + zeitliche Glättung | Bei 52 ähnlichen Klassen und teils schrägen Winkeln lagen viele korrekte Erkennungen zwischen `0.25` und `0.55`. Durch `conf = 0.25` in Kombination mit Agnostic-NMS (keine Doppelboxen) und zeitlicher Glättung stieg der Recall deutlich, bei gleichzeitig sehr hoher Precision. |
| **8** | **Funktionsumfang der App** | Lastenheft: 1 Spieler (2 Hole Cards) + Board gegen N Gegner + Perspektivkorrektur | **Erweitert um modernes Dark-UI-Dashboard** mit eigenen Schiebereglern, **Zonen-Modus** (oben Board, unten Spieler), automatischer Mehrspieler- & Solo-Equity, **Live-KI-Modell-Dropdown** (Vergleich `V1` bis `Final`), Einzelbild-Upload (`--image` / `[B]`), 4-Eck-Perspektivkorrektur (`[K]`), USB-Webcam-Autoerkennung (`[W]`) und Duplikatwarnung | Im praktischen Test und für die Live-Demonstration am Marktplatz ermöglicht das erweiterte Dashboard sowohl die Vorführung beliebiger Mehrspieler-Hände als auch den direkten Live-Vergleich der eigenen Trainingsfortschritte, während der Solo-Modus das ursprüngliche Lastenheft vollständig abdeckt. |

---

## Fazit zu den Änderungen

Alle Anpassungen erfolgten datengetrieben auf Basis der Evaluationsergebnisse nach jedem Trainingslauf. Insbesondere die Kombination aus sauberer Datenbereinigung, höherer Eingangsauflösung (1280 px), synthetischer Trainingserweiterung und Agnostic-NMS führte zu einem stabilen, offline lauffähigen Gesamtsystem.
