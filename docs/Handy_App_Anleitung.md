# Poker-KI als Handy-App (PWA über GitHub Pages)

Die Handy-App ist eine Web-App im Ordner `docs/app/`. Man öffnet einen normalen Link im Handy-Browser und fügt die App dann zum Startbildschirm hinzu. Die Kartenerkennung läuft komplett auf dem Handy, es werden keine Bilder hochgeladen. Nach dem ersten Öffnen funktioniert sie auch ohne Internet.

Am bestehenden Python-Code wurde nichts geändert. Neu sind nur:

| Datei / Ordner | Zweck |
| :--- | :--- |
| `src/tools/export_onnx.py` | wandelt `models/best.pt` in `docs/app/model/model.onnx` um |
| `docs/app/` | die Handy-App (HTML, JavaScript, Icons, Service Worker) |
| `docs/app/ort/` | ONNX Runtime Web 1.31.1 (führt das Modell im Browser aus) |
| `docs/index.html`, `docs/.nojekyll` | Startseite leitet auf die App weiter |

## 1. Modell exportieren (nach jedem neuen Training)

```
python src/tools/export_onnx.py
```

Das nimmt `models/best.pt` mit der Bildgröße aus dem Training (bei uns 1280 px) und legt `model.onnx` (YOLO11m ca. 80 MB) und `model.json` (Klassennamen in der Reihenfolge des Modells) in `docs/app/model/` ab.

Wenn die App auf dem Handy zu langsam ist, kann man kleiner exportieren, z. B. `--imgsz 960`. Das ist schneller, erkennt kleine Karten aber eventuell schlechter. Die Dateigröße bleibt gleich.

## 2. Committen und pushen

`docs/` und `src/tools/` committen und pushen. GitHub warnt bei Dateien über 50 MB, das ist in Ordnung (die Grenze liegt bei 100 MB).

## 3. GitHub Pages einschalten (einmalig)

Nur jemand mit Admin-Rechten am Repository kann das (Besitzer von `XylophonApfel/Poker-KI`):

1. Repository auf GitHub öffnen → **Settings** → **Pages**
2. Bei **Source**: „Deploy from a branch“
3. Branch: den Branch mit der App (z. B. `Model-1` oder später `main`), Ordner: **`/docs`** → **Save**
4. Nach 1–2 Minuten erscheint oben der Link: `https://xylophonapfel.github.io/Poker-KI/`

## 4. Auf dem Handy installieren

1. Link im Handy öffnen. Beim ersten Mal lädt die App das Modell herunter (am besten im WLAN).
2. Installieren:
   - **Android (Chrome):** Knopf „App installieren“ in der App oder Menü ⋮ → „App installieren“
   - **iPhone (Safari):** Teilen-Symbol → „Zum Home-Bildschirm“
3. Ab jetzt startet Poker-KI vom Startbildschirm, auch im Flugmodus.

## Bedienung

- **📷 Kamera:** startet die Rückkamera.
- **Foto auswerten:** friert das aktuelle Kamerabild ein und erkennt die Karten. „↩ Neues Foto“ geht zurück zur Kamera.
- **🖼 Bild wählen:** Foto aus der Galerie auswerten (oder direkt eines aufnehmen).
- **Live-Erkennung:** erkennt fortlaufend, so schnell das Handy es schafft.
- **Mindest-Sicherheit:** wie der Schieberegler der Desktop-App (Standard 25 %).

Angezeigt werden die erkannten Karten mit Sicherheit in %, die Spielphase, Board und Spieler (gleiche Gruppierung wie `src/app/poker_logic.py`) und die beste Pokerhand. Doppelt erkannte Karten werden wie in `detector.py` gemeldet und nur einmal gezählt.

## Technik in Kürze

- **ONNX:** dasselbe trainierte Modell in einem Format, das der Browser ausführen kann.
- **ONNX Runtime Web:** rechnet mit dem Grafikchip (WebGPU), wenn das Handy es kann, sonst mit dem Prozessor (WASM).
- **Service Worker (`sw.js`):** speichert App und Modell auf dem Handy (offline) und erlaubt mehrere Rechen-Threads.
- **Gleiche Regeln wie die Desktop-App:** Letterbox-Vorverarbeitung, Agnostic-NMS (IoU 0,45), Duplikatprüfung und Handbewertung sind aus `detector.py` und `poker_logic.py` übertragen.

## Probleme

| Problem | Lösung |
| :--- | :--- |
| „Modell konnte nicht geladen werden“ | `export_onnx.py` ausgeführt und `docs/app/model/` gepusht? |
| Kamera geht nicht | Kamera-Erlaubnis im Browser erteilen. Funktioniert nur über `https://` (GitHub Pages) |
| Neues Modell wird nicht angezeigt | App einmal schließen und neu öffnen (lädt beim nächsten Start nach) |
| Sehr langsam | `--imgsz 960` exportieren oder „Foto auswerten“ statt Live nutzen |
