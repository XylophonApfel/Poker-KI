"""Poker-Logik: Gruppierung erkannter Karten, Handbewertung & Gewinnwahrscheinlichkeit.

Verarbeitet die von YOLO erkannten Spielkarten weiter (Aufgabenstellung 2.5):
1. Gruppiert raeumlich nahe Karten automatisch zu Spielern (2 Karten) und Board (3-5 Karten).
2. Bestimmt die aktuelle Texas-Hold'em-Spielphase (Pre-Flop, Flop, Turn, River).
3. Ermittelt die aktuell beste 5-Karten-Pokerhand (von Hohe Karte bis Royal Flush).
4. Berechnet die Gewinnwahrscheinlichkeit (Equity in %):
   - Bei >= 2 erkannten Spielern: direkter Vergleich (exakt bei Turn/River, Monte-Carlo bei Pre-Flop/Flop).
   - Bei genau 1 erkanntem Spieler: Monte-Carlo-Simulation gegen N unbekannte Gegner (Lastenheft 4.1).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from itertools import combinations
from statistics import median

# Zuordnung der deutschen Kartenwerte zu numerischen Raengen (2 bis Ass = 14)
RANK_MAP = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "10": 10, "bube": 11, "dame": 12, "koenig": 13, "ass": 14,
}
SUITS = ("herz", "karo", "pik", "kreuz")
FULL_DECK = [(r, s) for s in SUITS for r in range(2, 15)]

# Kurzdarstellung fuer lesbare Ausgabe auf dem Bildschirm
SUIT_PRETTY = {"herz": "Herz", "karo": "Karo", "pik": "Pik", "kreuz": "Kreuz"}
RANK_PRETTY = {
    "2": "2", "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8",
    "9": "9", "10": "10", "bube": "B", "dame": "D", "koenig": "K", "ass": "A",
}


def parse_card(label: str) -> tuple[int, str] | None:
    """Wandelt ein Klassen-Label wie 'herz_koenig' in (13, 'herz') um."""
    parts = label.split("_", 1)
    if len(parts) != 2 or parts[0] not in SUITS or parts[1] not in RANK_MAP:
        return None
    return RANK_MAP[parts[1]], parts[0]


def format_card_label(label: str) -> str:
    """Formatiert z. B. 'herz_koenig' lesbar als 'Herz K'."""
    parts = label.split("_", 1)
    if len(parts) != 2:
        return label
    return f"{SUIT_PRETTY.get(parts[0], parts[0])} {RANK_PRETTY.get(parts[1], parts[1])}"


def determine_phase(board_count: int) -> str:
    """Bestimmt die Texas-Hold'em-Spielphase anhand der Anzahl der Gemeinschaftskarten."""
    if board_count == 0:
        return "Pre-Flop"
    if board_count in (1, 2):
        return f"Flop ({board_count}/3)"
    if board_count == 3:
        return "Flop"
    if board_count == 4:
        return "Turn"
    if board_count == 5:
        return "River"
    return f"Unvollstaendig ({board_count} Board)"


def _score_five(cards: list[tuple[int, str]]) -> tuple[tuple[int, ...], str]:
    """Bewertet exakt 5 Karten und liefert (vergleichbares Score-Tupel, deutscher Handname)."""
    ranks = sorted((r for r, _ in cards), reverse=True)
    suits = [s for _, s in cards]
    counts = Counter(ranks)
    # Erst nach Haeufigkeit (z. B. Drilling vor Paar), dann nach Kartenwert sortieren
    by_count = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    freq = [c for _, c in by_count]
    ordered = [r for r, _ in by_count]

    is_flush = len(set(suits)) == 1
    unique_ranks = sorted(set(ranks), reverse=True)
    is_straight = False
    straight_high = 0
    if len(unique_ranks) == 5:
        if unique_ranks[0] - unique_ranks[4] == 4:
            is_straight = True
            straight_high = unique_ranks[0]
        elif unique_ranks == [14, 5, 4, 3, 2]:  # Sonderfall: Wheel-Strasse (Ass-2-3-4-5)
            is_straight = True
            straight_high = 5

    if is_straight and is_flush:
        if straight_high == 14:
            return (9, 14), "Royal Flush"
        return (8, straight_high), "Straight Flush"
    if freq == [4, 1]:
        return (7, *ordered), "Vierling"
    if freq == [3, 2]:
        return (6, *ordered), "Full House"
    if is_flush:
        return (5, *ranks), "Flush"
    if is_straight:
        return (4, straight_high), "Strasse"
    if freq == [3, 1, 1]:
        return (3, *ordered), "Drilling"
    if freq == [2, 2, 1]:
        return (2, *ordered), "Zwei Paare"
    if freq == [2, 1, 1, 1]:
        return (1, *ordered), "Ein Paar"
    return (0, *ranks), "Hohe Karte"


def best_hand(cards: list[tuple[int, str]]) -> tuple[tuple[int, ...], str]:
    """Ermittelt Score und Namen der besten 5er-Hand aus 2 bis 7+ Karten."""
    if not cards:
        return (-1,), "Keine Karten"

    # Vor dem Flop (< 5 Karten) sind nur Paar/Drilling/Vierling/Hohe Karte moeglich
    if len(cards) < 5:
        ranks = sorted((r for r, _ in cards), reverse=True)
        counts = sorted(Counter(ranks).items(), key=lambda x: (x[1], x[0]), reverse=True)
        freq = [c for _, c in counts]
        ordered = [r for r, _ in counts]
        if freq[0] == 4:
            return (7, *ordered), "Vierling"
        if freq[0] == 3:
            return (3, *ordered), "Drilling"
        if len(freq) >= 2 and freq[0] == 2 and freq[1] == 2:
            return (2, *ordered), "Zwei Paare"
        if freq[0] == 2:
            return (1, *ordered), "Ein Paar"
        return (0, *ranks), "Hohe Karte"

    # Bei 5 bis 7 Karten alle 5er-Kombinationen (maximal 21) vergleichen
    best_score: tuple[int, ...] = (-1,)
    best_name = ""
    for combo in combinations(cards, 5):
        score, name = _score_five(list(combo))
        if score > best_score:
            best_score, best_name = score, name
    return best_score, best_name


def _box_gap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    """Kuerzester euklidischer Abstand zwischen zwei Bounding-Box-Kanten (0 bei Ueberlappung)."""
    dx = max(0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dy = max(0, max(b1[1] - b2[3], b2[1] - b1[3]))
    return math.hypot(dx, dy)


def _group_bounds(dets: list[dict]) -> tuple[int, int, int, int]:
    """Berechnet die gemeinsame umschliessende Box fuer eine Kartengruppe."""
    x1 = min(d["box"][0] for d in dets)
    y1 = min(d["box"][1] for d in dets)
    x2 = max(d["box"][2] for d in dets)
    y2 = max(d["box"][3] for d in dets)
    return (x1, y1, x2, y2)


def _simulate_solo_equity(
    hero_cards: list[tuple[int, str]],
    board_cards: list[tuple[int, str]],
    opponents: int,
    simulations: int,
) -> float | None:
    """Monte-Carlo-Simulation fuer genau 1 erkannten Spieler gegen N zufaellige Gegner."""
    opponents = max(1, min(8, opponents))
    known = set(hero_cards) | set(board_cards)
    deck = [c for c in FULL_DECK if c not in known]
    missing_board = max(0, 5 - len(board_cards))
    needed = missing_board + 2 * opponents
    if len(deck) < needed or simulations <= 0:
        return None

    win_share = 0.0
    for _ in range(simulations):
        drawn = random.sample(deck, needed)
        full_board = board_cards + drawn[:missing_board]
        hero_score = best_hand(hero_cards + full_board)[0]

        # Gegnerhaende aus den gezogenen Karten bilden und mit Hero vergleichen
        beaten = False
        ties = 1
        offset = missing_board
        for _ in range(opponents):
            opp_cards = drawn[offset : offset + 2]
            offset += 2
            opp_score = best_hand(opp_cards + full_board)[0]
            if opp_score > hero_score:
                beaten = True
                break
            if opp_score == hero_score:
                ties += 1
        if not beaten:
            win_share += 1.0 / ties

    return round((win_share / simulations) * 100.0, 1)


def _cluster_by_gap(dets: list[dict], max_gap: float) -> list[list[dict]]:
    """Fasst raeumlich benachbarte Karten (Connected Components) zu Gruppen zusammen."""
    n = len(dets)
    visited = [False] * n
    clusters: list[list[dict]] = []
    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        comp: list[dict] = []
        while queue:
            cur = queue.pop()
            comp.append(dets[cur])
            for j in range(n):
                if not visited[j] and _box_gap(dets[cur]["box"], dets[j]["box"]) <= max_gap:
                    visited[j] = True
                    queue.append(j)
        clusters.append(comp)
    return clusters


def group_and_evaluate(
    detections: list[dict],
    distance_factor: float = 0.35,
    simulations: int = 300,
    opponents: int = 1,
    zone_mode: bool = False,
    zone_split_y: float | None = None,
) -> dict:
    """Gruppiert Karten in Spieler (2 Karten) und Board (Gemeinschaftskarten)
    und berechnet Spielphase, aktuelle Pokerhand und Gewinnwahrscheinlichkeit (Equity in %).

    Modi:
      - Freier Modus (zone_mode=False): Gruppierung rein ueber Kartenabstand
        (groesste 3-5er-Gruppe = Board, 2er-Gruppen = Spieler).
      - Zonen-Modus (zone_mode=True, mit zone_split_y):
        Obere Bildzone (Kartenmitte < zone_split_y) = IMMER Board (1 bis 5 Karten,
        wird niemals als Spieler fehlinterpretiert, auch wenn 1 Karte kurz fehlt).
        Untere Bildzone (Kartenmitte >= zone_split_y) = Spieler-Zone (2er-Gruppen = Spieler).
    """
    valid = [d for d in detections if parse_card(d["label"]) is not None]
    if not valid:
        return {
            "board": None,
            "players": [],
            "other": [],
            "phase": "Warte auf Karten",
            "mode": "waiting",
            "opponents": opponents,
        }

    # Referenzgroesse = Median der kleineren Kartenseite (skaliert automatisch mit Kameraabstand)
    card_sizes = [min(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) for d in valid]
    ref_size = max(20.0, float(median(card_sizes)))
    max_gap = ref_size * distance_factor

    player_clusters: list[list[dict]] = []
    other_clusters: list[list[dict]] = []
    board_dets: list[dict] | None = None

    if zone_mode and zone_split_y is not None:
        # Zonen-Modus: Oben = immer Board, Unten = immer Spieler
        top_dets: list[dict] = []
        bottom_dets: list[dict] = []
        for d in valid:
            cy = (d["box"][1] + d["box"][3]) / 2.0
            if cy < zone_split_y:
                top_dets.append(d)
            else:
                bottom_dets.append(d)

        if top_dets:
            # Maximal 5 sicherste Karten im oberen Bereich bilden das Board (von links nach rechts)
            top_sorted = sorted(top_dets, key=lambda d: d["conf"], reverse=True)
            board_dets = sorted(top_sorted[:5], key=lambda d: d["box"][0])
            if len(top_sorted) > 5:
                other_clusters.append(top_sorted[5:])

        # Untere Karten nach Abstand in 2er-Spielerhaende gruppieren
        for c in _cluster_by_gap(bottom_dets, max_gap):
            if len(c) == 2:
                player_clusters.append(c)
            else:
                other_clusters.append(c)
    else:
        # Freier Modus: Zusammenhaengende Kartengruppen im gesamten Bild suchen
        clusters = _cluster_by_gap(valid, max_gap)
        board_candidates = [c for c in clusters if 3 <= len(c) <= 5]
        board_dets = max(board_candidates, key=len) if board_candidates else None

        for c in clusters:
            if c is board_dets:
                continue
            if len(c) == 2:
                player_clusters.append(c)
            else:
                other_clusters.append(c)

    # Spieler stabil von links nach rechts sortieren (fuer konstante Spielernummern)
    player_clusters.sort(key=lambda c: sum((d["box"][0] + d["box"][2]) / 2 for d in c) / len(c))

    board_cards = [parse_card(d["label"]) for d in board_dets] if board_dets else []
    board_info = (
        {"detections": board_dets, "box": _group_bounds(board_dets), "cards": board_cards}
        if board_dets
        else None
    )
    phase = determine_phase(len(board_cards))

    players: list[dict] = []
    for idx, p_dets in enumerate(player_clusters, start=1):
        p_cards = [parse_card(d["label"]) for d in p_dets]
        _, hand_name = best_hand(p_cards + board_cards)
        players.append(
            {
                "id": idx,
                "name": f"Spieler {idx}",
                "detections": p_dets,
                "box": _group_bounds(p_dets),
                "cards": p_cards,
                "hand": hand_name,
                "equity": None,
                "is_leader": False,
            }
        )

    mode = "waiting"

    if len(players) >= 2:
        # Mehrspieler-Modus: bekannte Spielerhaende direkt gegeneinander auswerten
        mode = "multi"
        known = set(board_cards)
        for p in players:
            known.update(p["cards"])
        deck = [c for c in FULL_DECK if c not in known]
        missing = max(0, 5 - len(board_cards))

        wins = [0.0] * len(players)

        if missing == 0:
            # River liegt komplett: exakt 1 Auswertung ohne Zufall
            scores = [best_hand(p["cards"] + board_cards)[0] for p in players]
            best = max(scores)
            winners = [i for i, s in enumerate(scores) if s == best]
            for i in winners:
                wins[i] = 100.0 / len(winners)
        elif missing == 1 and deck:
            # Turn: alle moeglichen River-Karten exakt durchrechnen (~44 Faelle)
            for river in deck:
                full_board = board_cards + [river]
                scores = [best_hand(p["cards"] + full_board)[0] for p in players]
                best = max(scores)
                winners = [i for i, s in enumerate(scores) if s == best]
                share = 1.0 / len(winners)
                for i in winners:
                    wins[i] += share
            wins = [w / len(deck) * 100.0 for w in wins]
        elif len(deck) >= missing:
            # Pre-Flop / Flop: Monte-Carlo-Simulation ueber zufaellige Board-Runouts
            for _ in range(simulations):
                runout = random.sample(deck, missing)
                full_board = board_cards + runout
                scores = [best_hand(p["cards"] + full_board)[0] for p in players]
                best = max(scores)
                winners = [i for i, s in enumerate(scores) if s == best]
                share = 1.0 / len(winners)
                for i in winners:
                    wins[i] += share
            wins = [w / simulations * 100.0 for w in wins]

        max_eq = max(wins)
        for i, p in enumerate(players):
            p["equity"] = round(wins[i], 1)
            p["is_leader"] = wins[i] == max_eq and max_eq > 0

    elif len(players) == 1:
        # Solo-Modus (Lastenheft 4.1): 1 erkannter Spieler gegen N unbekannte Gegner
        mode = "solo"
        eq = _simulate_solo_equity(
            hero_cards=players[0]["cards"],
            board_cards=board_cards,
            opponents=opponents,
            simulations=simulations,
        )
        players[0]["equity"] = eq
        players[0]["is_leader"] = eq is not None and eq >= 50.0

    others = [{"detections": c, "box": _group_bounds(c)} for c in other_clusters]
    return {
        "board": board_info,
        "players": players,
        "other": others,
        "phase": phase,
        "mode": mode,
        "opponents": opponents,
    }
