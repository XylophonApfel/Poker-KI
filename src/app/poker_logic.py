"""Gruppiert erkannte Karten nach Abstand und berechnet Texas-Hold'em-Gewinnchancen."""
import math
import random
from collections import Counter
from itertools import combinations
from statistics import median

RANK_MAP = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
    "9": 9, "10": 10, "bube": 11, "dame": 12, "koenig": 13, "ass": 14,
}
SUITS = ("herz", "karo", "pik", "kreuz")
FULL_DECK = [(r, s) for s in SUITS for r in range(2, 15)]


def parse_card(label: str) -> tuple[int, str] | None:
    """Wandelt z. B. 'herz_koenig' in (13, 'herz') um."""
    parts = label.split("_", 1)
    if len(parts) != 2 or parts[0] not in SUITS or parts[1] not in RANK_MAP:
        return None
    return RANK_MAP[parts[1]], parts[0]


def _score_five(cards: list[tuple[int, str]]) -> tuple[tuple[int, ...], str]:
    ranks = sorted((r for r, _ in cards), reverse=True)
    suits = [s for _, s in cards]
    counts = Counter(ranks)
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
        elif unique_ranks == [14, 5, 4, 3, 2]:  # Ass-2-3-4-5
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

    best_score, best_name = (-1,), ""
    for combo in combinations(cards, 5):
        score, name = _score_five(list(combo))
        if score > best_score:
            best_score, best_name = score, name
    return best_score, best_name


def _box_gap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    """Kuerzester Abstand zwischen zwei Box-Kanten (0 wenn sie sich beruehren/ueberlappen)."""
    dx = max(0, max(b1[0] - b2[2], b2[0] - b1[2]))
    dy = max(0, max(b1[1] - b2[3], b2[1] - b1[3]))
    return math.hypot(dx, dy)


def _group_bounds(dets: list[dict]) -> tuple[int, int, int, int]:
    x1 = min(d["box"][0] for d in dets)
    y1 = min(d["box"][1] for d in dets)
    x2 = max(d["box"][2] for d in dets)
    y2 = max(d["box"][3] for d in dets)
    return (x1, y1, x2, y2)


def group_and_evaluate(
    detections: list[dict],
    distance_factor: float = 0.80,
    simulations: int = 300,
) -> dict:
    """
    Gruppiert Karten nach Abstand in Spieler (2 Karten) und Board (3-5 Karten)
    und berechnet die Gewinnwahrscheinlichkeit (Equity in %) pro Spieler.
    """
    valid = [d for d in detections if parse_card(d["label"]) is not None]
    if not valid:
        return {"board": None, "players": [], "other": []}

    # Referenzgroesse = Median der kleineren Kartenseite (unabhaengig vom Kameraabstand)
    card_sizes = [min(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) for d in valid]
    ref_size = max(20.0, float(median(card_sizes)))
    max_gap = ref_size * distance_factor

    # Zusammenhaengende Gruppen (Connected Components) bilden
    n = len(valid)
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        comp = []
        while queue:
            cur = queue.pop()
            comp.append(valid[cur])
            for j in range(n):
                if not visited[j] and _box_gap(valid[cur]["box"], valid[j]["box"]) <= max_gap:
                    visited[j] = True
                    queue.append(j)
        clusters.append(comp)

    # Rollen zuweisen: 3-5 Karten = Board, 2 Karten = Spieler, Rest = Sonstige
    board_candidates = [c for c in clusters if 3 <= len(c) <= 5]
    board_dets = max(board_candidates, key=len) if board_candidates else None

    player_clusters = []
    other_clusters = []
    for c in clusters:
        if c is board_dets:
            continue
        if len(c) == 2:
            player_clusters.append(c)
        else:
            other_clusters.append(c)

    # Spieler stabil von links nach rechts sortieren
    player_clusters.sort(key=lambda c: sum((d["box"][0] + d["box"][2]) / 2 for d in c) / len(c))

    board_cards = [parse_card(d["label"]) for d in board_dets] if board_dets else []
    board_info = (
        {"detections": board_dets, "box": _group_bounds(board_dets), "cards": board_cards}
        if board_dets
        else None
    )

    players = []
    for idx, p_dets in enumerate(player_clusters, start=1):
        p_cards = [parse_card(d["label"]) for d in p_dets]
        _, hand_name = best_hand(p_cards + board_cards)
        players.append({
            "id": idx,
            "name": f"Spieler {idx}",
            "detections": p_dets,
            "box": _group_bounds(p_dets),
            "cards": p_cards,
            "hand": hand_name,
            "equity": None,
            "is_leader": False,
        })

    # Gewinnchancen nur berechnen, wenn mindestens 2 Spieler erkannt wurden
    if len(players) >= 2:
        known = set(board_cards)
        for p in players:
            known.update(p["cards"])
        deck = [c for c in FULL_DECK if c not in known]
        missing = max(0, 5 - len(board_cards))

        wins = [0.0] * len(players)

        if missing == 0:
            # River liegt komplett: exakt 1 Auswertung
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
            # Preflop / Flop: Monte-Carlo-Simulation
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

    others = [{"detections": c, "box": _group_bounds(c)} for c in other_clusters]
    return {"board": board_info, "players": players, "other": others}