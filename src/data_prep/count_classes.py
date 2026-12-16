"""Zaehltabelle: Karten pro Klasse in train (Originale / Augmentiert / Synthetisch), val und test.

Schreibt results/zaehltabelle.csv (Abgabe laut Drehbuch Abschnitt 3) und ein
Balkendiagramm results/zaehltabelle.png. Warnt bei Klassen unter dem Zielwert.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, DATASET, RESULTS  # noqa: E402

OUT = RESULTS / "zaehltabelle.csv"
TARGET = 40      # Drehbuch-Zielwert: jede Karte mind. 40 Mal (Originale)


def classify_file(stem: str) -> str:
    """Ordnet eine Label-Datei eindeutig einer Kategorie zu: original, augmentiert oder synthetisch."""
    if stem.startswith("syn_"):
        return "synthetisch"
    if "_aug" in stem or stem.startswith("aug_"):
        return "augmentiert"
    return "original"


def count(part: str, category: str | None = None):
    """Zaehlt gelabelte Karten und Bilder in einem Split (optional gefiltert nach Kategorie)."""
    c, n_img = Counter(), 0
    lbl_dir = DATASET / "labels" / part
    if not lbl_dir.exists():
        return c, n_img
    for txt in lbl_dir.glob("*.txt"):
        if category is not None and classify_file(txt.stem) != category:
            continue
        n_img += 1
        for line in txt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return c, n_img


def main():
    # Trainingsdaten sauber trennen: Originale, augmentierte Varianten (*_aug*) und synthetische Bilder (syn_*)
    tr_o, n_tr_o = count("train", category="original")
    tr_a, n_tr_a = count("train", category="augmentiert")
    tr_s, n_tr_s = count("train", category="synthetisch")
    va, n_va = count("val")
    te, n_te = count("test")

    if n_tr_o + n_va + n_te == 0:
        raise SystemExit("Keine Labels in dataset/labels/. Erst split_dataset.py ausfuehren.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")   # Semikolon -> oeffnet sauber im deutschen Excel
        w.writerow([
            "id", "klasse",
            "train_original", "train_augmentiert", "train_synthetisch",
            "val", "test",
            "originale_gesamt", "gesamt_inkl_varianten",
        ])
        for i, name in enumerate(CLASSES):
            orig = tr_o[i] + va[i] + te[i]
            total = orig + tr_a[i] + tr_s[i]
            w.writerow([i, name, tr_o[i], tr_a[i], tr_s[i], va[i], te[i], orig, total])

        w.writerow([])
        n_orig = n_tr_o + n_va + n_te
        n_all = n_orig + n_tr_a + n_tr_s
        w.writerow(["", "BILDER", n_tr_o, n_tr_a, n_tr_s, n_va, n_te, n_orig, n_all])

        s_orig = sum(tr_o.values()) + sum(va.values()) + sum(te.values())
        s_all = s_orig + sum(tr_a.values()) + sum(tr_s.values())
        w.writerow([
            "", "KARTEN",
            sum(tr_o.values()), sum(tr_a.values()), sum(tr_s.values()),
            sum(va.values()), sum(te.values()), s_orig, s_all,
        ])

    # Balkendiagramm der echten Originalkarten fuer die Dokumentation
    x = range(len(CLASSES))
    fig, ax = plt.subplots(figsize=(18, 5.2))
    b1 = [tr_o[i] for i in x]
    b2 = [va[i] for i in x]
    b3 = [te[i] for i in x]
    ax.bar(x, b1, label=f"train Original ({n_tr_o} Bilder)")
    ax.bar(x, b2, bottom=b1, label=f"val ({n_va} Bilder)")
    ax.bar(x, b3, bottom=[a + b for a, b in zip(b1, b2)], label=f"test ({n_te} Bilder)")
    ax.axhline(TARGET, color="red", ls="--", lw=1, label=f"Drehbuch-Ziel ({TARGET})")
    ax.set_xticks(list(x))
    ax.set_xticklabels(CLASSES, rotation=90, fontsize=8)
    ax.set_ylabel("Anzahl markierter Originalkarten")
    ax.set_title(
        f"Originale Karten pro Klasse ({n_orig} Originalbilder; "
        f"zusaetzlich im Training: {n_tr_a} augmentiert + {n_tr_s} synthetisch)"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "zaehltabelle.png", dpi=120)
    plt.close()

    print(
        f"Bilder: train {n_tr_o} Originale + {n_tr_a} augmentiert + {n_tr_s} synthetisch | "
        f"val {n_va} | test {n_te} | Originale gesamt: {n_orig}"
    )
    print(
        f"Karten: train {sum(tr_o.values())} Originale + {sum(tr_a.values())} augmentiert + "
        f"{sum(tr_s.values())} synthetisch | val {sum(va.values())} | test {sum(te.values())} | "
        f"Originale gesamt: {s_orig}"
    )
    low = [(CLASSES[i], tr_o[i] + va[i] + te[i]) for i in range(len(CLASSES)) if tr_o[i] + va[i] + te[i] < TARGET]
    if low:
        print(f"Unter Drehbuch-Zielwert {TARGET} Originale: {len(low)} von {len(CLASSES)} Klassen "
              f"(Min: {min(k for _, k in low)}, Max: {max(tr_o[i] + va[i] + te[i] for i in range(len(CLASSES)))})")
    else:
        print(f"Alle {len(CLASSES)} Klassen haben mindestens {TARGET} gelabelte Originale.")
    print(f"Tabelle: {OUT}\nDiagramm: {RESULTS / 'zaehltabelle.png'}")
    print("Naechster Schritt: python src/training/train.py")


if __name__ == "__main__":
    main()
