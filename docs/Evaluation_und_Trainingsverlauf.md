# Evaluation und Trainingsverlauf – Poker-KI

**Projekt:** Poker-KI (Lokale KI-Anwendung zur Spielkartenerkennung)  
**Team:** Pavlos Laskaridis, Aron Lanzendörfer (Klasse WIV2527, KiKon)  
**Finales Modell:** `models/best.pt` (Trainingslauf `yolo11m_1280_v2`, beste Epoche 20 von 45)  
**Evaluationsskript:** `src/training/evaluate.py` (`conf=0.25`, `imgsz=1280`, `IoU=0.5`, `agnostic_nms=True`)

---

## 1. Datensatz-Übersicht (ohne Data Leakage)

Alle 263 selbst aufgenommenen Originalfotos wurden strikt nach kompletten Aufnahmeserien in Trainings-, Validierungs- und Testdaten aufgeteilt (`dataset/split_info.csv`). Technische Bildvariationen (Albumentations-Augmentation und synthetische Copy-Paste-Bilder) wurden **ausschließlich** dem Trainings-Split hinzugefügt.

| Split | Originalbilder | Augmentierte Bilder (`*_aug*`) | Synthetische Bilder (`syn_*`) | Bilder gesamt | Markierte Karten gesamt |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** (8 Serien) | 198 (75,3 %) | 1.188 | 600 | **1.986** | 8.058 (726 Orig. + 4.345 Aug. + 2.987 Syn.) |
| **Validation** (2 Serien) | 39 (14,8 %) | 0 | 0 | **39** | 319 |
| **Test** (3 Serien) | 26 (9,9 %) | 0 | 0 | **26** | 153 |
| **Gesamt** | **263** | **1.188** | **600** | **2.051** | **8.530** (davon 1.198 Originale) |

Vollständige Klassenverteilung (19–26 Originalkarten pro Klasse): `results/zaehltabelle.csv` und `results/zaehltabelle.png`.

---

## 2. Iterative Entwicklung & Trainingsverlauf (Aufgabenstellung 2.3 & 2.4 c)

Das KI-Modell wurde in mehreren aufeinanderfolgenden Läufen schrittweise verbessert. Jeder Schritt reagierte gezielt auf die Fehleranalyse des vorherigen Laufs:

| Lauf | Modell & Auflösung | Trainingsumgebung | Datenbasis / Änderung | Accuracy (Test) | F1 makro | mAP50 (Test) | Erkenntnis |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | YOLOv8n (640 px, 15 Ep.) | Lokal (Laptop-CPU) | Erste Serien inkl. 52er-Übersichtsbild | 5,5 % | – | – | 52er-Foto zerstört Erkennung (Karten zu klein) |
| **2** | YOLOv8n (640 px) | Lokal (GTX 1660 SUPER) | 52er-Serie entfernt (~140 Fotos) | 1,9 % (`conf=0.6`) | – | 0,097 | Zu wenige Originale pro Klasse & zu hohe Schwelle |
| **3** | YOLOv8s (640 px) | Lokal (GTX 1660 SUPER) | +600 synthetische Copy-Paste-Bilder (`train`) | 20,4 % | – | 0,195 | Deutlicher Sprung durch synthetische Vielfalt |
| **4** | YOLOv8n (800 px) | Lokal (GTX 1660 SUPER) | +60 neue Gruppenfotos (~200 Originale) | 51,5 % (`conf=0.4`) | – | 0,543 | Mehr reale Fotos + höhere Auflösung wirken stark |
| **5** | YOLO11m (960 px) | Google Colab (T4 GPU) | Größeres Modell + 960 px | 54,9 % (`conf=0.35`) | 0,583 | 0,583 | Eck-Indizes deutlich schärfer erkennbar |
| **6** | YOLO11m (1280 px) | Google Colab (L4 GPU) | Label-Korrektur (`check_labels.py`), 1280 px | 61,1 % (`conf=0.25`) | 0,628 | 0,715 | 0 Hintergrund-Fehlalarme; noch Doppelboxen |
| **7 (Final)** | **YOLO11m (1280 px, `v2`)** | Google Colab (GPU) | **263 Originale**, `erasing=0.0`, `fliplr=0.0`, `cos_lr=True` | **60,8 %** | **0,694** | **0,739** | **Bestes Gesamtmodell: 88,6 % Precision, nur 1 Verwechslung** |
| **8** | YOLO11m (1280 px, `v3-3`) | Google Colab (GPU) | Geänderter Split, mehr Synthese-Anteil | 61,4 % | 0,658 | 0,679 | Mehr Fehlalarme (35 vs. 14) → **Lauf 7 bleibt Finalmodell** |

### Trainingsverlauf des finalen Modells (`yolo11m_1280_v2`)

Die vollständigen Trainingskurven sind grafisch dokumentiert in:
- `results/evaluation/trainingsverlauf.png` (Training vs. Validation `box_loss`, `cls_loss` sowie `Precision`, `Recall`, `mAP50`, `mAP50-95`)
- `results/train/results.png` und `results/train/results.csv` (Rohdaten aller 45 Epochen, Early Stopping nach Epoche 45, beste Gewichte aus Epoche 20)

Im Verlauf sinken `train/box_loss` und `train/cls_loss` kontinuierlich, während die Validierungsmetriken bis Epoche 20 stark ansteigen und danach ein Plateau erreichen. Durch das automatische Speichern von `best.pt` an der besten Validierungsepoche (Epoche 20) wird Overfitting wirksam vermieden.

---

## 3. Automatisierte Leistungskennzahlen auf den Testdaten (Aufgabenstellung 2.4 a & b)

Die Evaluation erfolgte vollautomatisch über `src/training/evaluate.py` (`scikit-learn` & `ultralytics`) auf den **26 ungesehenen Testbildern (153 markierte Spielkarten, alle 52 Klassen vertreten)**:

| Kennzahl | Ergebnis (Testset) | Bedeutung |
| :--- | :---: | :--- |
| **Accuracy gesamt** | **60,8 %** (`0,608`) | Anteil aller 153 echten Testkarten, die korrekt lokalisiert (IoU ≥ 0,5) und exakt klassifiziert wurden |
| **Precision (makro / micro)** | **88,6 %** (`0,886`) / **86,1 %** | Wenn das Modell eine Karte vorhersagt, ist sie in fast 9 von 10 Fällen exakt richtig |
| **Recall (makro)** | **60,9 %** (`0,609`) | Durchschnittlicher Anteil erkannter Karten über alle 52 Klassen |
| **F1-Score (makro / micro)** | **69,4 %** (`0,694`) / **71,3 %** | Harmonisches Mittel aus Precision und Recall |
| **mAP50 (Test)** | **73,9 %** (`0,739`) | Standard-Objekterkennungsmetrik bei IoU ≥ 0,5 |
| **mAP50-95 (Test)** | **49,5 %** (`0,495`) | Strenge Lokalisierungs- & Klassifikationsmetrik über IoU 0,50–0,95 |
| **Echte Verwechslungen** | **1 von 153** | Nur eine einzige gefundene Karte erhielt ein falsches Label (`kreuz_8 -> kreuz_9`) |
| **Nicht erkannt (False Negatives)** | **59 von 153** | Übersehene Karten (z. B. bei starker Verdeckung, schrägem Winkel oder Schatten) |
| **Fehlalarme (False Positives)** | **14** | Boxen ohne passende Ground-Truth-Box (IoU < 0,5, z. B. leicht verrutschte Boxen) |

### Erzeugte Auswertungsdateien & Konfusionsmatrizen
- **Kennzahlen je Klasse (52 Zeilen):** `results/evaluation/kennzahlen_pro_klasse.csv` und `results/evaluation/classification_report.txt`
- **Konfusionsmatrix aller 52 Klassen:** `results/evaluation/konfusionsmatrix_52.png`
- **Verdichtete Konfusionsmatrix nach Farbe (Herz, Karo, Pik, Kreuz):** `results/evaluation/konfusionsmatrix_farbe.png`
- **Verdichtete Konfusionsmatrix nach Wert (2 bis Ass):** `results/evaluation/konfusionsmatrix_wert.png`
- **Liste häufigster Verwechslungen:** `results/evaluation/verwechslungen.txt`

---

## 4. Interpretation der Ergebnisse (Aufgabenstellung 2.4 d)

### 1. Wie zuverlässig erkennt das Modell die unterschiedlichen Klassen?
Das Modell arbeitet **sehr präzise** (Precision makro = **88,6 %**, nur **1 einzige echte Klassenverwechslung** bei 153 Testkarten). Sobald eine Karte erkannt wird, ist ihre Identität äußerst verlässlich. Im Live-Einsatz der Poker-KI wird diese Zuverlässigkeit zusätzlich durch die **zeitliche Glättung** über mehrere Kamerabilder sowie den **Duplikat-Filter** (jede Karte existiert im Deck nur einmal) weiter erhöht. Die Hauptgrenze liegt nicht in Verwechslungen, sondern im **Recall (60,9 %)** – also darin, dass einzelne schwierige Karten im Einzelbild übersehen werden.

### 2. Welche Klassen werden besonders gut bzw. schlecht erkannt?
- **Besonders gut erkannt (F1 = 1,000, d. h. 100 % Precision & Recall im Testset):**  
  `herz_7`, `herz_8`, `herz_koenig`, `karo_5`, `karo_9`, `kreuz_7`, `kreuz_ass`, `pik_koenig` (sowie sehr stark mit F1 ≥ 0,85: `herz_6`, `herz_9`, `kreuz_5`, `pik_7`).
- **Schwächer erkannt (F1 = 0,333 – 0,400):**  
  `karo_7` (0,333), `kreuz_2` (0,333), `kreuz_3` (0,400), `kreuz_6` (0,400), `kreuz_9` (0,400), `pik_dame` (0,400).  
  *(Hinweis: Da im Testset pro Klasse nur 2 bis 4 Karten liegen, entspricht bereits 1–2 übersehene Karten einem starken prozentualen Abfall bei einer einzelnen Klasse.)*

### 3. Welche typischen Fehlklassifikationen treten auf?
- **Verwechslungen zwischen Klassen:** Im gesamten Testset trat nur **eine einzige** Verwechslung auf: `kreuz_8 -> kreuz_9` (1×). Beide Karten teilen dieselbe Farbe (schwarzes Kreuz) und sehr ähnliche Zahlenformen/Symmetrien.
- **Übersehene Karten (`nicht_erkannt`, 59×):** Der mit Abstand häufigste Fehlertyp. Besonders betroffen sind Karten in eng überlappenden Hand-Aufnahmen (`serie_10_hand_nah`) oder bei stark schrägem Aufnahmewinkel.
- **Verrutschte Boxen (`fehlalarm`, 14×):** In den meisten Fällen keine echten Hintergrund-Fehlalarme, sondern leicht verschobene Bounding-Boxes mit IoU knapp unter 0,5 gegenüber der manuellen Markierung.

### 4. Welche Ursachen könnten diese Fehler haben?
1. **Geringe Anzahl an Originalen pro Klasse (19–26 statt 40):** Bei 52 feingranularen Klassen mit teils sehr ähnlichen Symbolen (z. B. `kreuz_8` vs. `kreuz_9`, `kreuz_6` vs. `kreuz_9`) ist die Datenbasis pro Einzelklasse noch relativ klein.
2. **Kleine Eck-Indizes bei weitem Kameraabstand:** Die eigentliche Unterscheidung zwischen zwei Karten derselben Farbe steckt oft nur in einem kleinen Bereich in den Kartenecken; bei unscharfen, schrägen oder teilweise verdeckten Ecken sinkt die Konfidenz unter `0.25`.
3. **Lichtreflexionen & Schatten auf glänzenden Spielkarten:** Starke Spiegelungen überdecken teils den Kartenwert oder die Farbe, wodurch das Modell die Karte vorsichtshalber gar nicht meldet (hohe Precision, niedrigerer Recall).

### 5. Wie könnte die Erkennungsleistung weiter verbessert werden?
1. **Mehr reale Originalfotos schwieriger Situationen:** Insbesondere weitere Nahaufnahmen leicht überlappender Kartenhände und schräger Perspektiven, sodass jede der 52 Klassen auf ≥ 40–50 reale Originale kommt.
2. **Zweistufige Erkennung (Karten-Detektor + Eck-Klassifikator):** Statt 52 Klassen direkt im Gesamtbild zu suchen, könnte ein erstes Modell nur die Karten/Ecken lokalisieren und ein zweites, hochaufgelöstes Klassifikationsmodell gezielt den zugeschnittenen Eck-Index lesen.
3. **Optimierte Aufnahmeumgebung im Live-Betrieb:** Gleichmäßige, blendfreie Ausleuchtung (ohne direkte Spiegelung auf den Karten) und möglichst senkrechte Kameraperspektive (bzw. Nutzung der integrierten 4-Eck-Perspektivkorrektur `[K]`).
4. **Test-Time Augmentation / Hochauflösungs-Scan:** Im Live-Betrieb ist bereits der `[Leertaste]`-Scan mit `1280 px` integriert, der auch auf CPU-Laptops eine maximale Erkennungsgenauigkeit für entscheidende Spielsituationen liefert.
