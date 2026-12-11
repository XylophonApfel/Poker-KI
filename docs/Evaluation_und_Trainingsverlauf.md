# Evaluation und Trainingsverlauf – Poker-KI

**Projekt:** Poker-KI (Lokale KI-Anwendung zur Spielkartenerkennung)  
**Team:** Pavlos Laskaridis, Aron Lanzendörfer (Klasse WIV2527, KiKon)  
**Finales Modell:** `models/best.pt` (Trainingslauf vom 10.12.2026 inkl. Webcam-Serie, beste Epoche 27 von 57)  
**Evaluationsskript:** `src/training/evaluate.py` (`conf=0.25`, `imgsz=1280`, `IoU=0.5`, `agnostic_nms=True`)

---

## 1. Datensatz-Übersicht (ohne Data Leakage)

Alle **307 selbst aufgenommenen Originalfotos** (über 14 Aufnahmeserien, inkl. der mit der Logitech-USB-Webcam aufgenommenen `serie_15_webcam`) wurden strikt nach kompletten Serien in Trainings-, Validierungs- und Testdaten aufgeteilt (`dataset/split_info.csv`). Technische Bildvariationen (Albumentations-Augmentation und synthetische Copy-Paste-Bilder) wurden **ausschließlich** dem Trainings-Split hinzugefügt.

| Split | Originalbilder | Augmentierte Bilder (`*_aug*`) | Synthetische Bilder (`syn_*`) | Bilder gesamt | Markierte Karten gesamt |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** (9 Serien inkl. Webcam) | 231 (75,2 %) | 924 | 600 | **1.755** | 8.663 (1.123 Orig. + 4.486 Aug. + 3.054 Syn.) |
| **Validation** (2 Serien) | 50 (16,3 %) | 0 | 0 | **50** | 259 |
| **Test** (3 Serien) | 26 (8,5 %) | 0 | 0 | **26** | 153 |
| **Gesamt** | **307** | **924** | **600** | **1.831** | **9.075** (davon 1.535 Originale) |

Vollständige Klassenverteilung (26–33 Originalkarten pro Klasse): `results/zaehltabelle.csv` und `results/zaehltabelle.png`.

---

## 2. Iterative Entwicklung & Trainingsverlauf (Aufgabenstellung 2.3 & 2.4 c)

Das KI-Modell wurde über **9 dokumentierte Trainingsläufe** schrittweise verbessert. Für die Live-Vorführung am Marktplatz sind die wichtigsten Zwischenstände (`V1` bis `Final`) direkt über ein Dropdown-Menü in der Anwendung vergleichbar:

| Lauf | Modell & Auflösung | Trainingsumgebung | Datenbasis / Änderung | Accuracy (Test) | F1 makro / micro | mAP50 (Test) | Erkenntnis |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | YOLOv8n (640 px, 15 Ep.) | Lokal (Laptop-CPU) | Erste Serien inkl. 52er-Übersichtsbild | 5,5 % | – | – | 52er-Foto zerstört Erkennung (Karten zu klein) |
| **2 (`V1`)** | YOLOv8n (640 px) | Lokal (GTX 1660 SUPER) | 52er-Serie entfernt (~140 Fotos) | 1,9 % (`conf=0.6`) | – | 0,097 | Zu wenige Originale pro Klasse & zu hohe Schwelle |
| **3** | YOLOv8s (640 px) | Lokal (GTX 1660 SUPER) | +600 synthetische Copy-Paste-Bilder (`train`) | 20,4 % | – | 0,195 | Deutlicher Sprung durch synthetische Vielfalt |
| **4** | YOLOv8n (800 px) | Lokal (GTX 1660 SUPER) | +60 neue Gruppenfotos (~200 Originale) | 51,5 % (`conf=0.4`) | – | 0,543 | Mehr reale Fotos + höhere Auflösung wirken stark |
| **5** | YOLO11m (960 px) | Google Colab (T4 GPU) | Größeres Modell + 960 px | 54,9 % (`conf=0.35`) | 0,583 | 0,583 | Eck-Indizes deutlich schärfer erkennbar |
| **6 (`V2`)** | YOLO11m (1280 px) | Google Colab (L4 GPU) | Label-Korrektur (`check_labels.py`), 1280 px | 61,1 % (`conf=0.25`) | 0,628 | 0,715 | 0 Hintergrund-Fehlalarme; noch Doppelboxen |
| **7 (`V4`)** | YOLO11m (1280 px, `v2`) | Google Colab (GPU) | 263 Originale, `erasing=0.0`, `fliplr=0.0` | 60,8 % | 0,694 / 0,713 | 0,739 | Starkes Modell, aber noch ohne USB-Webcam-Fotos |
| **8 (`V3`)** | YOLO11m (1280 px, Split-Test) | Google Colab (GPU) | Geänderter Split, mehr Synthese-Anteil | 61,4 % | 0,658 | 0,679 | Mehr Fehlalarme (35 vs. 14) |
| **9 (Final)** | **YOLO11m (1280 px, +Webcam)** | Google Colab (A100 GPU) | **307 Originale (+44 Webcam-Fotos)**, `auto_augment=None`, `cls=1.0`, `close_mosaic=20` | **60,8 %** | **0,688 / 0,718** | **0,746** *(GPU: 0,749)* | **Bestes Gesamtmodell: 88,8 % Precision, nur 10 Fehlalarme & direkte Webcam-Optimierung** |

### Trainingsverlauf des finalen Modells (Lauf 9)

Die vollständigen Trainingskurven sind grafisch dokumentiert in:
- `results/evaluation/trainingsverlauf.png` (Training vs. Validation `box_loss`, `cls_loss` sowie `Precision`, `Recall`, `mAP50`, `mAP50-95`)
- `results/train/results.png` und `results/train/results.csv` (Rohdaten aller 57 Epochen, Early Stopping nach Epoche 57, beste Gewichte aus Epoche 27)

Durch das Deaktivieren von `randaugment` (`auto_augment=None`) verlief das Training deutlich ruhiger ohne starke Validierungs-Einbrüche: Auf dem Validierungsset stieg der Recall auf **71,6 %** und der `mAP50-95` auf **0,481** (gegenüber `0,276` in Lauf 7). Ab Epoche 41 schaltete zudem `close_mosaic=20` die Mosaic-Collage für den Feinschliff auf Vollbildern ab.

---

## 3. Automatisierte Leistungskennzahlen auf den Testdaten (Aufgabenstellung 2.4 a & b)

Die Evaluation erfolgte vollautomatisch über `src/training/evaluate.py` (`scikit-learn` & `ultralytics`) auf den **26 ungesehenen Testbildern (153 markierte Spielkarten, alle 52 Klassen vertreten)**:

| Kennzahl | Ergebnis (Testset) | Bedeutung |
| :--- | :---: | :--- |
| **Accuracy gesamt** | **60,8 %** (`0,608`) | Anteil aller 153 echten Testkarten, die korrekt lokalisiert (IoU ≥ 0,5) und exakt klassifiziert wurden |
| **Precision (makro / micro)** | **88,8 %** (`0,888`) / **87,7 %** | Wenn das Modell eine Karte vorhersagt, ist sie in fast 9 von 10 Fällen exakt richtig (**40 von 52 Klassen haben 100 % Precision**) |
| **Recall (makro / micro)** | **59,6 %** (`0,596`) / **60,8 %** | Anteil erkannter Karten über das gesamte Testset |
| **F1-Score (micro / weighted / makro)** | **71,8 %** / **69,7 %** / **68,8 %** | Harmonisches Mittel aus Precision und Recall |
| **mAP50 (Test)** | **74,6 %** *(Colab A100: 74,9 %)* | Bester erreichter Objekterkennungswert aller Trainingsläufe bei IoU ≥ 0,5 |
| **mAP50-95 (Test)** | **49,0 %** *(Colab A100: 49,2 %)* | Strenge Lokalisierungs- & Klassifikationsmetrik über IoU 0,50–0,95 |
| **Echte Verwechslungen** | **3 von 153** | Nur drei gefundene Karten wurden verwechselt (`pik_5 -> pik_7`, `kreuz_5 -> kreuz_7`, `pik_5 -> herz_5`, je 1×) |
| **Nicht erkannt (False Negatives)** | **57 von 153** | Übersehene Karten (v. a. stark verdeckte Handkarten in `serie_10_hand_nah`, verbessert von 59 auf 57) |
| **Fehlalarme (False Positives)** | **10** | Von 14 auf **nur noch 10** reduziert (-29 %), überwiegend leicht verschobene Boxen mit IoU knapp unter 0,5 |

### Erzeugte Auswertungsdateien & Konfusionsmatrizen
- **Kennzahlen je Klasse (52 Zeilen):** `results/evaluation/kennzahlen_pro_klasse.csv` und `results/evaluation/classification_report.txt`
- **Konfusionsmatrix aller 52 Klassen:** `results/evaluation/konfusionsmatrix_52.png`
- **Verdichtete Konfusionsmatrix nach Farbe (Herz, Karo, Pik, Kreuz):** `results/evaluation/konfusionsmatrix_farbe.png`
- **Verdichtete Konfusionsmatrix nach Wert (2 bis Ass):** `results/evaluation/konfusionsmatrix_wert.png`
- **Liste häufigster Verwechslungen:** `results/evaluation/verwechslungen.txt`

---

## 4. Interpretation der Ergebnisse (Aufgabenstellung 2.4 d)

### 1. Wie zuverlässig erkennt das Modell die unterschiedlichen Klassen?
Das Modell arbeitet mit **88,8 % Precision (makro)** und **nur 10 Fehlalarmen** auf 26 Testbildern äußerst verlässlich: **40 von 52 Kartenklassen erreichen im Testset eine Precision von 100 % (`1,000`)**. Wenn die KI eine Karte anzeigt, stimmt diese fast immer. Im Live-Einsatz der Poker-KI wird die Zuverlässigkeit zusätzlich durch **zeitliche Glättung** über mehrere Kamerabilder, den **Zonen-Modus** (oben Board, unten Spieler) sowie den **Duplikat-Filter** weiter erhöht. Zudem ist das finale Modell gezielt mit Aufnahmen der verwendeten Logitech-USB-Webcam nachtrainiert.

### 2. Welche Klassen werden besonders gut bzw. schlecht erkannt?
- **Besonders gut erkannt (F1 = 1,000, d. h. 100 % Precision & 100 % Recall im Testset):**  
  `herz_3`, `herz_6`, `herz_7`, `herz_9`, `herz_koenig`, `karo_9`, `kreuz_ass`, `pik_9` (sowie F1 = 0,857 bei `herz_5` und `pik_bube`).
- **Schwächer erkannt:**  
  `pik_5` (0,000 – bei 3 Testkarten 2× verwechselt und 1× übersehen) sowie mit F1 = 0,400: `karo_6`, `karo_7`, `kreuz_6`, `kreuz_7`, `pik_3`.  
  *(Hinweis: Da im Testset pro Klasse nur 2 bis 4 Karten vorkommen, wirkt sich jede einzelne verdeckte Karte prozentual stark auf den Einzelklassen-Wert aus.)*

### 3. Welche typischen Fehlklassifikationen treten auf?
- **Verwechslungen zwischen ähnlichen Mittelwerten (`5` vs. `7`):** Bei 153 Testkarten traten lediglich 3 Verwechslungen auf: `pik_5 -> pik_7` (1×), `kreuz_5 -> kreuz_7` (1×) und `pik_5 -> herz_5` (1×). Bei kleinen oder schrägen Karten ähneln sich das 5er- und 7er-Symbolmuster in der Kartenmitte sowie die Zahlform bei Unschärfe.
- **Übersehene Karten (`nicht_erkannt`, 57×):** Betrifft vor allem eng aufgefächerte, sich stark überlappende Karten in der Hand (`serie_10_hand_nah`), bei denen nur ein schmaler Eckstreifen sichtbar ist.
- **Geringe Fehlalarm-Rate (`fehlalarm`, 10×):** Meist reale Karten, deren vorhergesagte Box die manuelle Box um knapp weniger als IoU 0,5 trifft.

### 4. Welche Ursachen könnten diese Fehler haben?
1. **Starke Überlappung bei Handkarten:** Im Testset ist eine komplette Serie (`serie_10_hand_nah`) enthalten, in der Karten eng in der Hand gehalten werden, während am realen Pokertisch (Marktplatz-Setup) die Karten nebeneinander auf dem Tisch liegen.
2. **Kleine Eck-Indizes & ähnliche Pip-Muster (`5`, `6`, `7`):** Bei mittleren Zahlenkarten derselben Farbe unterscheiden sich Karten aus größerer Distanz nur durch wenige Pixel in der Ecke und ein zusätzliches Symbol in der Mitte.
3. **Begrenzte Originalanzahl pro Einzelklasse (26–33 Originale):** Trotz Erweiterung auf 307 Originalfotos bleibt bei 52 Klassen die Zahl unterschiedlicher realer Beleuchtungen pro Einzelkarte endlich.

### 5. Wie könnte die Erkennungsleistung weiter verbessert werden?
1. **Gezieltes Nachfotografieren schwächerer Zahlenkarten (`5`, `6`, `7`):** Weitere Nah- und Schrägaufnahmen speziell von `pik_5`, `kreuz_5/6/7` und `karo_6/7`, bis alle 52 Klassen ≥ 50 reale Originale erreichen.
2. **Zweistufige Architektur (Karten-Lokalisierung + Eck-Klassifikator):** Ein Detektor schneidet zunächst jede Kartenecke hochaufgelöst aus, und ein zweites CNN klassifiziert gezielt nur Wert und Farbe des Eck-Index.
3. **Optimale Tischausleuchtung & Zonen-Modus:** Blendfreie Beleuchtung von oben und leicht getrennte Ablage der Karten auf dem Tisch (wie in der Poker-KI über Zonen-Modus und `1280px`-Scan umgesetzt).
