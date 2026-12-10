// Poker-Logik fuer die Handy-App.
// JavaScript-Uebertragung von src/app/poker_logic.py (Gruppierung, Spielphase, Handbewertung),
// damit Handy-App und Desktop-App dieselben Regeln verwenden.

export const RANK_MAP = {
  "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
  "9": 9, "10": 10, "bube": 11, "dame": 12, "koenig": 13, "ass": 14,
};
export const SUITS = ["herz", "karo", "pik", "kreuz"];
const SUIT_PRETTY = { herz: "Herz", karo: "Karo", pik: "Pik", kreuz: "Kreuz" };
const SUIT_SYMBOL = { herz: "♥", karo: "♦", pik: "♠", kreuz: "♣" };
const RANK_PRETTY = {
  "2": "2", "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8",
  "9": "9", "10": "10", "bube": "B", "dame": "D", "koenig": "K", "ass": "A",
};

/** 'herz_koenig' -> {rank: 13, suit: 'herz'} oder null */
export function parseCard(label) {
  const i = label.indexOf("_");
  if (i < 0) return null;
  const suit = label.slice(0, i);
  const rank = label.slice(i + 1);
  if (!SUITS.includes(suit) || !(rank in RANK_MAP)) return null;
  return { rank: RANK_MAP[rank], suit };
}

/** 'herz_koenig' -> 'Herz K' */
export function formatCard(label) {
  const i = label.indexOf("_");
  if (i < 0) return label;
  const suit = label.slice(0, i);
  const rank = label.slice(i + 1);
  return `${SUIT_PRETTY[suit] ?? suit} ${RANK_PRETTY[rank] ?? rank}`;
}

/** Kurzform mit Symbol, z. B. 'K♥' */
export function cardSymbol(label) {
  const i = label.indexOf("_");
  if (i < 0) return label;
  const suit = label.slice(0, i);
  const rank = label.slice(i + 1);
  return `${RANK_PRETTY[rank] ?? rank}${SUIT_SYMBOL[suit] ?? ""}`;
}

export function isRed(label) {
  return label.startsWith("herz_") || label.startsWith("karo_");
}

export function determinePhase(boardCount) {
  if (boardCount === 0) return "Pre-Flop";
  if (boardCount === 1 || boardCount === 2) return `Flop (${boardCount}/3)`;
  if (boardCount === 3) return "Flop";
  if (boardCount === 4) return "Turn";
  if (boardCount === 5) return "River";
  return `Unvollständig (${boardCount} Board)`;
}

function countRanks(ranks) {
  const m = new Map();
  for (const r of ranks) m.set(r, (m.get(r) ?? 0) + 1);
  // Erst nach Haeufigkeit, dann nach Wert absteigend (wie in Python)
  return [...m.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0]);
}

function compareScore(a, b) {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const x = a[i] ?? -Infinity;
    const y = b[i] ?? -Infinity;
    if (x !== y) return x - y;
  }
  return 0;
}

function scoreFive(cards) {
  const ranks = cards.map((c) => c.rank).sort((a, b) => b - a);
  const suits = cards.map((c) => c.suit);
  const byCount = countRanks(ranks);
  const freq = byCount.map(([, c]) => c).join(",");
  const ordered = byCount.map(([r]) => r);

  const isFlush = new Set(suits).size === 1;
  const unique = [...new Set(ranks)].sort((a, b) => b - a);
  let isStraight = false;
  let high = 0;
  if (unique.length === 5) {
    if (unique[0] - unique[4] === 4) {
      isStraight = true;
      high = unique[0];
    } else if (unique.join(",") === "14,5,4,3,2") {
      isStraight = true; // Wheel (A-2-3-4-5)
      high = 5;
    }
  }

  if (isStraight && isFlush) {
    if (high === 14) return [[9, 14], "Royal Flush"];
    return [[8, high], "Straight Flush"];
  }
  if (freq === "4,1") return [[7, ...ordered], "Vierling"];
  if (freq === "3,2") return [[6, ...ordered], "Full House"];
  if (isFlush) return [[5, ...ranks], "Flush"];
  if (isStraight) return [[4, high], "Straße"];
  if (freq === "3,1,1") return [[3, ...ordered], "Drilling"];
  if (freq === "2,2,1") return [[2, ...ordered], "Zwei Paare"];
  if (freq === "2,1,1,1") return [[1, ...ordered], "Ein Paar"];
  return [[0, ...ranks], "Hohe Karte"];
}

function* combinations(arr, k, start = 0, combo = []) {
  if (combo.length === k) {
    yield combo.slice();
    return;
  }
  for (let i = start; i < arr.length; i++) {
    combo.push(arr[i]);
    yield* combinations(arr, k, i + 1, combo);
    combo.pop();
  }
}

/** Beste 5er-Hand aus 1 bis 7+ Karten -> [score, name] */
export function bestHand(cards) {
  if (!cards.length) return [[-1], "Keine Karten"];
  if (cards.length < 5) {
    const ranks = cards.map((c) => c.rank).sort((a, b) => b - a);
    const byCount = countRanks(ranks);
    const freq = byCount.map(([, c]) => c);
    const ordered = byCount.map(([r]) => r);
    if (freq[0] === 4) return [[7, ...ordered], "Vierling"];
    if (freq[0] === 3) return [[3, ...ordered], "Drilling"];
    if (freq.length >= 2 && freq[0] === 2 && freq[1] === 2) return [[2, ...ordered], "Zwei Paare"];
    if (freq[0] === 2) return [[1, ...ordered], "Ein Paar"];
    return [[0, ...ranks], "Hohe Karte"];
  }
  let best = [[-1], ""];
  for (const combo of combinations(cards, 5)) {
    const s = scoreFive(combo);
    if (compareScore(s[0], best[0]) > 0) best = s;
  }
  return best;
}

function boxGap(b1, b2) {
  const dx = Math.max(0, Math.max(b1[0] - b2[2], b2[0] - b1[2]));
  const dy = Math.max(0, Math.max(b1[1] - b2[3], b2[1] - b1[3]));
  return Math.hypot(dx, dy);
}

function groupBounds(dets) {
  return [
    Math.min(...dets.map((d) => d.box[0])),
    Math.min(...dets.map((d) => d.box[1])),
    Math.max(...dets.map((d) => d.box[2])),
    Math.max(...dets.map((d) => d.box[3])),
  ];
}

function clusterByGap(dets, maxGap) {
  const n = dets.length;
  const visited = new Array(n).fill(false);
  const clusters = [];
  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    const queue = [i];
    visited[i] = true;
    const comp = [];
    while (queue.length) {
      const cur = queue.pop();
      comp.push(dets[cur]);
      for (let j = 0; j < n; j++) {
        if (!visited[j] && boxGap(dets[cur].box, dets[j].box) <= maxGap) {
          visited[j] = true;
          queue.push(j);
        }
      }
    }
    clusters.push(comp);
  }
  return clusters;
}

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * Gruppiert Karten wie der "freie Modus" der Desktop-App:
 * groesste 3-5er-Gruppe = Board, 2er-Gruppen = Spieler, Rest = sonstige Karten.
 * Liefert ausserdem die beste Hand aus allen erkannten Karten.
 */
export function groupAndEvaluate(detections, distanceFactor = 0.35) {
  const valid = detections.filter((d) => parseCard(d.label));
  if (!valid.length) {
    return { board: null, players: [], other: [], phase: "Warte auf Karten", overall: null };
  }

  const sizes = valid.map((d) => Math.min(d.box[2] - d.box[0], d.box[3] - d.box[1]));
  const maxGap = Math.max(20, median(sizes)) * distanceFactor;

  const clusters = clusterByGap(valid, maxGap);
  const boardCandidates = clusters.filter((c) => c.length >= 3 && c.length <= 5);
  const boardDets = boardCandidates.length
    ? boardCandidates.reduce((a, b) => (b.length > a.length ? b : a))
    : null;

  const playerClusters = [];
  const otherClusters = [];
  for (const c of clusters) {
    if (c === boardDets) continue;
    if (c.length === 2) playerClusters.push(c);
    else otherClusters.push(c);
  }
  const centerX = (c) => c.reduce((s, d) => s + (d.box[0] + d.box[2]) / 2, 0) / c.length;
  playerClusters.sort((a, b) => centerX(a) - centerX(b));

  const boardSorted = boardDets ? [...boardDets].sort((a, b) => a.box[0] - b.box[0]) : null;
  const boardCards = boardSorted ? boardSorted.map((d) => parseCard(d.label)) : [];

  const players = playerClusters.map((dets, idx) => {
    const cards = dets.map((d) => parseCard(d.label));
    const [, hand] = bestHand([...cards, ...boardCards]);
    return { id: idx + 1, name: `Spieler ${idx + 1}`, detections: dets, box: groupBounds(dets), hand };
  });

  const allCards = valid.map((d) => parseCard(d.label));
  const [, overallHand] = bestHand(allCards);

  return {
    board: boardSorted ? { detections: boardSorted, box: groupBounds(boardSorted) } : null,
    players,
    other: otherClusters.map((c) => ({ detections: c, box: groupBounds(c) })),
    phase: determinePhase(boardCards.length),
    overall: { hand: overallHand, count: valid.length },
  };
}
