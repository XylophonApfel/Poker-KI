# Aufgabenverteilung und Projektverlauf – Poker-KI

**Projekt:** Poker-KI  
**Team:** Pavlos Laskaridis, Aron Lanzendörfer  
**Klasse:** WIV2527 | **Fach:** KiKon | **Lehrkraft:** Martin Hoffmann  
**Abgabetermin:** 16.12.2026 – 22:00 Uhr

> **Hinweis vor der Abgabe:** Bitte prüft die Spalte „Tatsächlich übernommen“ und ergänzt/korrigiert bei Bedarf eure Anteile sowie konkrete Daten im Projekttagebuch, damit die Dokumentation exakt eurer Zusammenarbeit entspricht (Aufgabenstellung Abschnitt 3).

---

## 1. Geplante vs. tatsächliche Aufgabenverteilung

| Aufgabenbereich | Geplant (Lastenheft / Drehbuch) | Tatsächlich übernommen | Status |
| :--- | :--- | :--- | :---: |
| **Projektplanung & Lastenheft** | Pavlos & Aron gemeinsam | Pavlos & Aron gemeinsam | Erledigt |
| **Drehbuch zur Bilderstellung** | Pavlos & Aron gemeinsam | Pavlos & Aron gemeinsam | Erledigt |
| **Fotoaufnahmen (Serien 01–15)** | Pavlos & Aron je ~50 % der Serien | Pavlos & Aron gemeinsam (insgesamt 307 finale Originalfotos in 14 Serien inkl. Webcam-Serie) | Erledigt |
| **Labeling in Label Studio & Qualitätsprüfung** | Pavlos & Aron gemeinsam | Pavlos & Aron gemeinsam (1.535 markierte Originalkarten; KI-Pre-Labeling & manuelle Überarbeitung) | Erledigt |
| **Datenvorbereitung (Split, Augmentation, Synthese)** | Lastenheft: Aron / Drehbuch: Pavlos (Aufteilung), Aron (Augmentation) | **Aron:** Data Augmentation (`augment.py`), synthetische Bilder (`generate_synthetic.py`), Zähltabelle (`count_classes.py`)<br>**Pavlos:** Serien-Split (`split_dataset.py`), Ordnerstruktur & Export-Prüfung | Erledigt |
| **KI-Training (Lokal & Colab-Iterationen)** | Aron (Training) & Pavlos (Hyperparameter/Auswertung) | **Aron & Pavlos gemeinsam:** Lokale Trainingsläufe (CPU & GTX 1660 SUPER) sowie iterative Optimierung bis zum finalen Modell `yolo11m_1280_v2` | Erledigt |
| **Evaluation & Kennzahlenanalyse** | Pavlos (Evaluation & Konfusionsmatrix) | **Pavlos & Aron:** Automatisierte Auswertung (`evaluate.py`), Fehleranalyse der Verwechslungen und Dokumentation | Erledigt |
| **Anwendungsprogramm (`src/app/`)** | Aron (Kamera/Erkennung) & Pavlos (Poker-Logik/UI) | **Aron:** Kartendetektor (`detector.py`), Live-Webcam-Pipeline & Bild-Upload (`main.py`), Perspektivkorrektur (`perspective.py`)<br>**Pavlos:** Texas-Hold'em-Handbewertung, Gruppierung & Equity-Berechnung (`poker_logic.py`) | Erledigt |
| **Abschlussdokumentation & Präsentation** | Pavlos & Aron gemeinsam | Pavlos & Aron gemeinsam (README, Änderungsprotokoll, Evaluation, Präsentation für 17.12.2026) | In Arbeit |

---

## 2. Kurz-Projekttagebuch (Meilensteine)

| Datum | Meilenstein / Durchgeführte Arbeiten | Beteiligte |
| :--- | :--- | :--- |
| 12.11.2026 | Fertigstellung und Abgabe des vereinfachten Lastenhefts | Pavlos, Aron |
| 18.11.2026 | Fertigstellung und Abgabe des Drehbuchs zur Bilderstellung | Pavlos, Aron |
| 19.11.–28.11.2026 | Aufnahme der ersten Fotoserien, Labeling in Label Studio, erste lokale Trainingsläufe (YOLOv8n, 640 px) | Pavlos, Aron |
| 29.11.–02.12.2026 | Fehleranalyse (52er-Übersichtsserie entfernt), Erweiterung um synthetische Copy-Paste-Daten (`generate_synthetic.py`), lokale Tests auf GTX 1660 SUPER | Pavlos, Aron |
| 03.12.–05.12.2026 | Zusätzliche Fotoserien aufgenommen (auf 263 Originale), Label-Korrektur mit `check_labels.py`, Training `YOLO11m` auf 960 px und 1280 px (`yolo11m_1280_v2`) | Pavlos, Aron |
| 06.12.–08.12.2026 | Auswertung `yolo11m_1280_v2`, Erweiterung der Poker-App (Solo- & Mehrspieler-Modus, Perspektivkorrektur, Einzelbild-Upload), erste Dokumentation | Pavlos, Aron |
| 09.12.–10.12.2026 | Aufnahme & Labeling von 44 USB-Webcam-Bildern (`serie_15_webcam`), finales Nachtraining auf 307 Originalen (`mAP50 = 74,6 %`), Modernisierung des UI-Dashboards inkl. Modell-Vergleichs-Dropdown | Pavlos, Aron |
| 16.12.2026 | Finale Projektabgabe (Quellcode, Modell, Datensatz, Dokumentation) | Pavlos, Aron |
| 17.12.2026 | Präsentation und Marktplatz-Vorführung | Pavlos, Aron |

---

## 3. Bestätigung der Zusammenarbeit

Beide Teammitglieder waren an der Planung, Datenerstellung, Auswertung und Umsetzung beteiligt und können die gesamte Funktionsweise der Poker-KI (Datensatz, Training, Evaluation, Kartenerkennung und Poker-Logik) eigenständig erklären.
