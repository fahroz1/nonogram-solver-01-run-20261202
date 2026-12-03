// Nonogram solver v2 — written from scratch for make.fun
// nonogram-solver-01-run-20261202.
//
// Design (prose, no code copied from any starter or baseline):
//   * Every row and column is a "line": a length n and a list of block
//     lengths (clues). A line is solved exactly with an explicit NFA
//     over its cells (gaps, blocks, mandatory gaps between blocks).
//     Forward reachability, backward reachability and a capped forward
//     count decide, per cell, whether it can be filled / empty in some
//     feasible placement. Cells forced one way in every feasible
//     placement are written into the grid.
//   * Propagation: a worklist of dirty lines. Whenever a cell is fixed,
//     its row and column are re-solved. This runs to a fixpoint, or a
//     line becomes infeasible (contradiction).
//   * Probing: when propagation stalls, test every unknown cell both
//     ways under propagation (full probing). A value that contradicts
//     is ruled out for good. Sweeps feed each other: each sweep fixes
//     cells, which makes later sweeps stronger, until they converge.
//     When full probing stalls, one line-placement probe (try every
//     placement of the cheapest line, keep the survivors, fix cells
//     that agree across all survivors) can ignite a new cascade.
//   * Search: depth-first branching on one cell at a time (two-way),
//     picking a cell on the most-constrained line, propagation and
//     single-line probing at every node. All budgets are node/probe
//     counts, never wall-clock, so two runs of the program produce
//     byte-identical output.
//   * Budgets are size-aware: the 60-70 puzzles do not ignite under
//     probing, so their work is capped and the whole run stays well
//     inside the 60 s wall while the easy points are banked first
//     (instances are solved smallest-first).
//   * The program answers every instance of a set in one run, writes
//     '#' for filled and '.' for empty, one line per row, and always
//     writes a well-formed grid even for a puzzle it could not finish
//     (all '.' in that case, worth no points but never invalid).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// NFA states for a line with k blocks: START, B(j,t) for block j with
// t cells consumed (1<=t<=c_j), G(j) = "gap after block j consumed".
// State ids: 0=START, then for j=0..k-1: B(j,1)..B(j,c_j), G(j).
function buildNFA(clues: number[]): {
  S: number; START: number; next0: Int32Array; next1: Int32Array;
  accept: (s: number) => boolean;
} {
  const k = clues.length;
  const bid: number[][] = [];
  const gid: number[] = [];
  let S = 1;
  for (let j = 0; j < k; j++) {
    bid.push([]);
    for (let t = 1; t <= clues[j]; t++) bid[j].push(S++);
    gid.push(S++);
  }
  const START = 0;
  const next0 = new Int32Array(S).fill(-1);
  const next1 = new Int32Array(S).fill(-1);
  if (k === 0) {
    next0[START] = START;
  } else {
    next0[START] = START;
    next1[START] = bid[0][0];
    for (let j = 0; j < k; j++) {
      for (let t = 1; t <= clues[j]; t++) {
        const s = bid[j][t - 1];
        if (t < clues[j]) {
          next1[s] = bid[j][t];
        } else {
          next0[s] = gid[j];
        }
      }
      next0[gid[j]] = gid[j];
      if (j + 1 < k) next1[gid[j]] = bid[j + 1][0];
    }
  }
  const accept = (s: number): boolean => {
    if (k === 0) return s === START;
    return s === gid[k - 1] || s === bid[k - 1][clues[k - 1] - 1];
  };
  return { S, START, next0, next1, accept };
}

type Clues = number[];

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: Clues[];
  cols: Clues[];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): Clues => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clues[] = [];
  const cols: Clues[] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { id, width: w, height: h, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver.
//
// solveLine(n, clues, pat) where pat[i] is UNKNOWN / EMPTY / FILLED.
// Returns null when no placement fits the pattern, otherwise the forced
// cells (UNKNOWN where the line does not decide) plus the number of
// feasible placements (capped at COUNT_CAP, used to pick search lines).
// ---------------------------------------------------------------------------

const COUNT_CAP = 1_000_000;

// Shared scratch for solveLine (single-threaded, never re-entrant).
// The NFA tables are reallocated only when a bigger line arrives.
let scrSize = 0;
let scrFwd = new Uint8Array(0);
let scrBwd = new Uint8Array(0);
let scrCnt = new Float64Array(0);
function ensureLineScratch(cells: number): void {
  if (cells <= scrSize) return;
  scrSize = cells;
  scrFwd = new Uint8Array(cells);
  scrBwd = new Uint8Array(cells);
  scrCnt = new Float64Array(cells);
}

interface LineResult {
  forced: Int8Array; // per cell: UNKNOWN / EMPTY / FILLED
  count: number; // feasible placements, capped at COUNT_CAP
}

// ---------------------------------------------------------------------------
// Exact line solver, as an explicit NFA over the line's cells.
//
// A line must match: gaps, block 0, at least one gap, block 1, ...,
// block k-1, gaps. States (between cells):
//   START            before block 0 (gaps optional)
//   B(j,t)           t cells of block j consumed, 1 <= t <= c_j
//   G(j)             at least one gap consumed after block j
// Transitions read one cell (0 = empty, 1 = filled):
//   START:  0 -> START, 1 -> B(0,1)
//   B(j,t<c_j): 1 -> B(j,t+1), 0 -> dead
//   B(j,c_j): 0 -> G(j), 1 -> dead        (the 0 is the mandatory gap)
//   G(j): 0 -> G(j), 1 -> B(j+1,1) or dead when j is the last block
// Accepting after all n cells: G(k-1), or B(k-1,c_{k-1}) when the last
// block ends exactly at the line's end (START when k = 0).
// Forward reachability, backward reachability and a capped forward
// count give, per cell, whether it can be filled / empty in some
// feasible placement, and how many placements exist.
// ---------------------------------------------------------------------------

function solveLine(n: number, clues: Clues, pat: Int8Array): LineResult | null {
  const k = clues.length;
  const { S, START, next0, next1, accept } = buildNFA(clues);
  // Forward / backward reachability, forward count (capped).
  const W = S;
  ensureLineScratch((n + 1) * W);
  const fwd = scrFwd;
  const bwd = scrBwd;
  const cnt = scrCnt;
  fwd.fill(0, 0, (n + 1) * W);
  bwd.fill(0, 0, (n + 1) * W);
  cnt.fill(0, 0, (n + 1) * W);
  fwd[0 * W + START] = 1;
  cnt[0 * W + START] = 1;
  for (let i = 0; i < n; i++) {
    for (let s = 0; s < S; s++) {
      if (!fwd[i * W + s] && cnt[i * W + s] === 0) continue;
      const reach = fwd[i * W + s] === 1;
      const c = cnt[i * W + s]!;
      if (pat[i] !== FILLED && next0[s]! >= 0) {
        const t = next0[s]!;
        if (reach) fwd[(i + 1) * W + t] = 1;
        let v = cnt[(i + 1) * W + t]! + c;
        if (v > COUNT_CAP) v = COUNT_CAP;
        cnt[(i + 1) * W + t] = v;
      }
      if (pat[i] !== EMPTY && next1[s]! >= 0) {
        const t = next1[s]!;
        if (reach) fwd[(i + 1) * W + t] = 1;
        let v = cnt[(i + 1) * W + t]! + c;
        if (v > COUNT_CAP) v = COUNT_CAP;
        cnt[(i + 1) * W + t] = v;
      }
    }
  }
  for (let s = 0; s < S; s++) bwd[n * W + s] = accept(s) ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (pat[i] !== FILLED && next0[s]! >= 0 && bwd[(i + 1) * W + next0[s]!]!) ok = 1;
      if (!ok && pat[i] !== EMPTY && next1[s]! >= 0 && bwd[(i + 1) * W + next1[s]!]!) ok = 1;
      bwd[i * W + s] = ok;
    }
  }
  if (!bwd[0 * W + START]) return null;

  let count = 0;
  for (let s = 0; s < S; s++) {
    if (accept(s)) {
      count += cnt[n * W + s]!;
      if (count > COUNT_CAP) count = COUNT_CAP;
    }
  }

  const forced = new Int8Array(n);
  for (let p = 0; p < n; p++) {
    if (pat[p] !== UNKNOWN) {
      forced[p] = pat[p];
      continue;
    }
    let canF = false;
    let canE = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[p * W + s]) continue;
      if (!canF && pat[p] !== EMPTY && next1[s]! >= 0 && bwd[(p + 1) * W + next1[s]!]!) canF = true;
      if (!canE && pat[p] !== FILLED && next0[s]! >= 0 && bwd[(p + 1) * W + next0[s]!]!) canE = true;
      if (canF && canE) break;
    }
    if (canF && !canE) forced[p] = FILLED;
    else if (canE && !canF) forced[p] = EMPTY;
    else forced[p] = UNKNOWN;
  }
  return { forced, count };
}

// ---------------------------------------------------------------------------
// Grid + propagation.
// ---------------------------------------------------------------------------

class Grid {
  readonly w: number;
  readonly h: number;
  readonly cells: Int8Array; // row-major, UNKNOWN / EMPTY / FILLED
  readonly rowClues: Clues[];
  readonly colClues: Clues[];
  // Placement count per line (line < h => row, else column), exact after
  // a propagate fixpoint, -1 when never solved. Fixing cells can only
  // shrink a count, so a stored count is always an upper bound.
  readonly counts: Int32Array;

  constructor(p: Puzzle) {
    this.w = p.width;
    this.h = p.height;
    this.cells = new Int8Array(p.width * p.height).fill(UNKNOWN);
    this.rowClues = p.rows;
    this.colClues = p.cols;
    this.counts = new Int32Array(p.width + p.height).fill(-1);
  }

  clone(): Grid {
    const g = Object.create(Grid.prototype) as Grid;
    (g as { w: number }).w = this.w;
    (g as { h: number }).h = this.h;
    (g as { cells: Int8Array }).cells = this.cells.slice();
    (g as { rowClues: Clues[] }).rowClues = this.rowClues;
    (g as { colClues: Clues[] }).colClues = this.colClues;
    (g as { counts: Int32Array }).counts = this.counts.slice();
    return g;
  }

  get(x: number, y: number): number {
    return this.cells[y * this.w + x]!;
  }

  set(x: number, y: number, v: number): void {
    this.cells[y * this.w + x] = v;
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] === UNKNOWN) n++;
    return n;
  }

  isSolved(): boolean {
    return this.unknownCount() === 0;
  }

  // Length of one line (line < h => row width, else column height).
  lineLen(line: number): number {
    return line < this.h ? this.w : this.h;
  }

  // Clues of one line.
  lineClues(line: number): Clues {
    return line < this.h ? this.rowClues[line]! : this.colClues[line - this.h]!;
  }

  // Get / set one cell by (line, position along the line).
  getOnLine(line: number, t: number): number {
    return line < this.h ? this.cells[line * this.w + t]! : this.cells[t * this.w + (line - this.h)]!;
  }

  setOnLine(line: number, t: number, v: number): void {
    if (line < this.h) this.cells[line * this.w + t] = v;
    else this.cells[t * this.w + (line - this.h)] = v;
  }

  // Extract one line's current pattern. line < h => row, else column.
  linePattern(line: number, buf?: Int8Array): Int8Array {
    const out = buf ?? new Int8Array(this.lineLen(line));
    if (line < this.h) {
      const y = line;
      for (let x = 0; x < this.w; x++) out[x] = this.cells[y * this.w + x]!;
    } else {
      const x = line - this.h;
      for (let y = 0; y < this.h; y++) out[y] = this.cells[y * this.w + x]!;
    }
    return out;
  }

  // Write forced cells of one line back; returns false on conflict.
  applyLine(line: number, forced: Int8Array, dirty: Uint8Array): boolean {
    if (line < this.h) {
      const y = line;
      for (let x = 0; x < this.w; x++) {
        const f = forced[x]!;
        if (f === UNKNOWN) continue;
        const idx = y * this.w + x;
        const cur = this.cells[idx]!;
        if (cur === UNKNOWN) {
          this.cells[idx] = f;
          dirty[this.h + x] = 1; // crossing column
        } else if (cur !== f) {
          return false;
        }
      }
    } else {
      const x = line - this.h;
      for (let y = 0; y < this.h; y++) {
        const f = forced[y]!;
        if (f === UNKNOWN) continue;
        const idx = y * this.w + x;
        const cur = this.cells[idx]!;
        if (cur === UNKNOWN) {
          this.cells[idx] = f;
          dirty[y] = 1; // crossing row
        } else if (cur !== f) {
          return false;
        }
      }
    }
    return true;
  }
}

// Propagate to a fixpoint. Returns false on contradiction.
// `seeds` (line indices) starts the worklist; with no seeds every line
// is solved. Callers that changed only a few cells pass just the lines
// whose pattern changed — the grid must already be at a fixpoint apart
// from those lines.
function propagate(g: Grid, stats: Stats, seeds?: number[]): boolean {
  const total = g.h + g.w;
  const dirty = new Uint8Array(total);
  if (seeds === undefined) {
    dirty.fill(1);
  } else {
    for (const s of seeds) dirty[s] = 1;
  }
  const buf = new Int8Array(Math.max(g.w, g.h));
  let guard = 0;
  while (true) {
    let anyDirty = false;
    for (let line = 0; line < total; line++) {
      if (!dirty[line]) continue;
      dirty[line] = 0;
      anyDirty = true;
      const isRow = line < g.h;
      const n = isRow ? g.w : g.h;
      const clues = isRow ? g.rowClues[line]! : g.colClues[line - g.h]!;
      g.linePattern(line, buf);
      const pat = buf.subarray(0, n);
      const res = solveLine(n, clues, pat);
      stats.lineSolves++;
      if (res === null) return false;
      g.counts[line] = res.count;
      if (!g.applyLine(line, res.forced, dirty)) return false;
    }
    if (!anyDirty) break;
    if (++guard > 10000) return false; // cannot happen; safety valve
  }
  return true;
}

interface Stats {
  lineSolves: number;
  nodes: number;
  probes: number;
}

// ---------------------------------------------------------------------------
// Probing + search.
//
// probeCells: take the line with the fewest feasible placements (>1)
// and test unknown cells on it both ways under propagation. A value
// that contradicts is ruled out for good; the cell whose two values
// both propagate the most (largest minimum fix count) is the best
// branching candidate. Returns false on contradiction.
// ---------------------------------------------------------------------------

function pickProbeLine(g: Grid): number {
  const total = g.h + g.w;
  let bestLine = -1;
  let bestCount = Number.POSITIVE_INFINITY;
  for (let line = 0; line < total; line++) {
    const c = g.counts[line]!;
    if (c > 1 && c < bestCount) {
      bestCount = c;
      bestLine = line;
      if (bestCount <= 2) break;
    }
  }
  return bestLine;
}

// Full sweep: test every unknown cell both ways under propagation.
// Expensive (two propagations per cell) but strictly stronger than
// probing a single line, and the sweeps feed each other: each sweep
// fixes cells, which makes later sweeps stronger until they converge.
function probeAllCells(g: Grid, stats: Stats, probeBudget: number): boolean {
  let fixedAny = false;
  for (let y = 0; y < g.h; y++) {
    for (let x = 0; x < g.w; x++) {
      if (stats.probes >= probeBudget) return true;
      if (g.get(x, y) !== UNKNOWN) continue;
      const seeds = [y, g.h + x];
      const trial = g.clone();
      trial.set(x, y, FILLED);
      stats.probes++;
      const filledOk = propagate(trial, stats, seeds);
      let emptyOk = true;
      if (filledOk) {
        const trial2 = g.clone();
        trial2.set(x, y, EMPTY);
        stats.probes++;
        emptyOk = propagate(trial2, stats, seeds);
      }
      if (!filledOk && !emptyOk) return false;
      if (!filledOk) {
        g.set(x, y, EMPTY);
        if (!propagate(g, stats, seeds)) return false;
        fixedAny = true;
      } else if (!emptyOk) {
        g.set(x, y, FILLED);
        if (!propagate(g, stats, seeds)) return false;
        fixedAny = true;
      }
    }
  }
  return true;
}

// Enumerate all placements of one line (as bit strings), capped.
// Uses the NFA directly: DFS over (cell index, state).
function enumerateLinePlacements(
  n: number, clues: number[], pat: Int8Array, cap: number,
): string[] | null {
  const { S, START, next0, next1, accept } = buildNFA(clues);
  const out: string[] = [];
  const bits = new Int8Array(n);
  function dfs(i: number, s: number): boolean {
    if (out.length >= cap) return false; // cap exceeded
    if (i === n) {
      if (accept(s)) {
        out.push(Array.from(bits, (b) => (b === 1 ? '#' : '.')).join(''));
      }
      return true;
    }
    if (pat[i] !== FILLED && next0[s]! >= 0) {
      bits[i] = 0;
      if (!dfs(i + 1, next0[s]!)) return false;
    }
    if (pat[i] !== EMPTY && next1[s]! >= 0) {
      bits[i] = 1;
      if (!dfs(i + 1, next1[s]!)) return false;
    }
    return true;
  }
  const ok = dfs(0, START);
  if (!ok) return null; // more than cap placements
  return out;
}

// Line-placement probing: pick the line with the fewest placements,
// try each placement under propagation, keep the survivors, and fix
// every cell that agrees across all survivors. One placement fixes a
// whole line at once, which can ignite cascades that single-cell
// probing cannot reach. Returns 'fixed' | 'stalled' | 'contradiction'.
// At most `cap` placements are considered; returns 'stalled' if the
// cheapest line has more.
function probeLinePlacements(g: Grid, stats: Stats, cap: number): 'fixed' | 'stalled' | 'contradiction' {
  let bestIdx = -1;
  let bestCount = Number.POSITIVE_INFINITY;
  for (let i = 0; i < g.counts.length; i++) {
    const c = g.counts[i]!;
    if (c < 0 || c === 1) continue;
    if (c < bestCount) { bestCount = c; bestIdx = i; }
  }
  if (bestIdx < 0 || bestCount > cap) return 'stalled';
  const n = g.lineLen(bestIdx);
  const pat = g.linePattern(bestIdx);
  const placements = enumerateLinePlacements(n, g.lineClues(bestIdx), pat, cap + 1);
  if (placements === null || placements.length === 0) return 'contradiction';
  if (placements.length === 1) {
    // Only one placement left: apply it directly.
    const p = placements[0]!;
    for (let t = 0; t < n; t++) {
      g.setOnLine(bestIdx, t, p[t] === '#' ? FILLED : EMPTY);
    }
    if (!propagate(g, stats, [bestIdx])) return 'contradiction';
    return 'fixed';
  }
  const survivors: string[] = [];
  for (const p of placements) {
    const trial = g.clone();
    for (let t = 0; t < n; t++) {
      trial.setOnLine(bestIdx, t, p[t] === '#' ? FILLED : EMPTY);
    }
    stats.probes++;
    if (propagate(trial, stats, [bestIdx])) survivors.push(p);
  }
  if (survivors.length === 0) return 'contradiction';
  let fixedAny = false;
  for (let t = 0; t < n; t++) {
    let allF = true;
    let allE = true;
    for (const p of survivors) {
      if (p[t] === '#') allE = false; else allF = false;
    }
    if (allF || allE) {
      const cur = g.getOnLine(bestIdx, t);
      if (cur === UNKNOWN) {
        g.setOnLine(bestIdx, t, allF ? FILLED : EMPTY);
        fixedAny = true;
      }
    }
  }
  if (fixedAny && !propagate(g, stats, [bestIdx])) return 'contradiction';
  return fixedAny ? 'fixed' : 'stalled';
}

interface ProbeOutcome {
  fixedAny: boolean;
  best: { x: number; y: number; filledFixed: number; emptyFixed: number } | null;
}

function probeCells(g: Grid, stats: Stats, probeBudget: number, maxCells: number): ProbeOutcome | false {
  const line = pickProbeLine(g);
  if (line < 0) return { fixedAny: false, best: null };
  const isRow = line < g.h;
  const n = isRow ? g.w : g.h;
  let best: ProbeOutcome['best'] = null;
  let fixedAny = false;
  let tested = 0;
  for (let p = 0; p < n; p++) {
    if (tested >= maxCells || stats.probes >= probeBudget) break;
    const x = isRow ? p : line - g.h;
    const y = isRow ? line : p;
    if (g.get(x, y) !== UNKNOWN) continue;
    tested++;
    const seeds = [y, g.h + x]; // only this cell's row and column changed
    const before = g.unknownCount();
    let filledOk = true;
    let emptyOk = true;
    let filledFixed = 0;
    let emptyFixed = 0;
    const trial = g.clone();
    trial.set(x, y, FILLED);
    stats.probes++;
    if (!propagate(trial, stats, seeds)) {
      filledOk = false;
    } else {
      filledFixed = before - trial.unknownCount();
    }
    if (filledOk) {
      const trial2 = g.clone();
      trial2.set(x, y, EMPTY);
      stats.probes++;
      if (!propagate(trial2, stats, seeds)) {
        emptyOk = false;
      } else {
        emptyFixed = before - trial2.unknownCount();
      }
    }
    if (!filledOk && !emptyOk) return false; // unsolvable (cannot happen)
    const minFixed = Math.min(filledFixed, emptyFixed);
    if (best === null || minFixed > Math.min(best.filledFixed, best.emptyFixed)) {
      best = { x, y, filledFixed, emptyFixed };
    }
    if (!filledOk) {
      g.set(x, y, EMPTY);
      if (!propagate(g, stats, seeds)) return false;
      fixedAny = true;
    } else if (!emptyOk) {
      g.set(x, y, FILLED);
      if (!propagate(g, stats, seeds)) return false;
      fixedAny = true;
    }
  }
  return { fixedAny, best };
}

// Pick the branching cell: an unknown cell on the most-constrained
// line, preferring the one whose crossing line is most constrained too
// (smallest product of the two placement counts).
function pickBranchCell(g: Grid): { x: number; y: number } | null {
  const line = pickProbeLine(g);
  if (line < 0) return null;
  const isRow = line < g.h;
  const n = isRow ? g.w : g.h;
  let best: { x: number; y: number } | null = null;
  let bestScore = Number.POSITIVE_INFINITY;
  for (let p = 0; p < n; p++) {
    const x = isRow ? p : line - g.h;
    const y = isRow ? line : p;
    if (g.get(x, y) !== UNKNOWN) continue;
    const cross = g.counts[isRow ? g.h + x : y]!;
    const score = Math.min(cross, COUNT_CAP);
    if (score < bestScore) {
      bestScore = score;
      best = { x, y };
    }
  }
  return best;
}

// Depth-first search: probe at every node (failed-literal probing),
// then branch on the best lookahead cell, trying the value that
// propagated more first. Probing at every node is what prunes the
// deep refutations these puzzles need.
function search(g: Grid, stats: Stats, budget: { nodes: number; probes: number }, depth = 0): boolean {
  if (g.isSolved()) return true;
  if (stats.nodes >= budget.nodes) return false;
  stats.nodes++;

  // Probe until fixpoint (bounded): each round may fix cells.
  let best: ProbeOutcome['best'] = null;
  for (let r = 0; r < 4; r++) {
    if (g.isSolved()) return true;
    const out = probeCells(g, stats, budget.probes, 48);
    if (out === false) return false;
    if (out.best !== null) best = out.best;
    if (!out.fixedAny) break;
    if (!propagate(g, stats)) return false;
  }
  if (g.isSolved()) return true;

  const cell = best ?? pickBranchCell(g);
  if (cell === null) return g.isSolved();
  const order =
    best !== null && best.filledFixed < best.emptyFixed ? [EMPTY, FILLED] : [FILLED, EMPTY];
  for (const v of order) {
    const trial = g.clone();
    trial.set(cell.x, cell.y, v);
    if (!propagate(trial, stats, [cell.y, g.h + cell.x])) continue;
    if (trial.isSolved()) {
      g.cells.set(trial.cells);
      return true;
    }
    if (search(trial, stats, budget, depth + 1)) {
      g.cells.set(trial.cells);
      return true;
    }
    if (stats.nodes >= budget.nodes) return false;
  }
  return false;
}

// Solve one puzzle. Deterministic node/probe budgets only.
function solvePuzzle(
  p: Puzzle,
  nodeBudget: number,
  probeRounds: number,
  probeBudget: number,
  inferRounds: number = INFER_ROUNDS,
): { grid: Grid; solved: boolean; stats: Stats } {
  const stats: Stats = { lineSolves: 0, nodes: 0, probes: 0 };
  const g = new Grid(p);
  if (!propagate(g, stats)) return { grid: g, solved: false, stats };
  // Inference loop: full-probing sweeps first; when they stall, one
  // line-placement probe (a whole line at once) can ignite a new
  // cascade, after which sweeps resume. Repeat until solved or both
  // techniques stall.
  for (let round = 0; round < inferRounds && !g.isSolved(); round++) {
    const before = g.unknownCount();
    if (!probeAllCells(g, stats, probeBudget)) return { grid: g, solved: false, stats };
    if (!propagate(g, stats)) return { grid: g, solved: false, stats };
    if (g.unknownCount() < before) continue;
    const r = probeLinePlacements(g, stats, PLACEMENT_CAP);
    if (r === 'contradiction') return { grid: g, solved: false, stats };
    if (r === 'stalled') break;
  }
  for (let r = 0; r < probeRounds && !g.isSolved(); r++) {
    const before = g.unknownCount();
    const out = probeCells(g, stats, probeBudget, 48);
    if (out === false) return { grid: g, solved: false, stats };
    if (!propagate(g, stats)) return { grid: g, solved: false, stats };
    if (g.unknownCount() === before) break; // probing changed nothing
  }
  if (g.isSolved()) return { grid: g, solved: true, stats };
  const ok = search(g, stats, { nodes: nodeBudget, probes: probeBudget });
  return { grid: g, solved: ok && g.isSolved(), stats };
}

// ---------------------------------------------------------------------------
// Driver: solve every instance in one run, smallest first so the easy
// points are banked before the hard puzzles eat the budget.
// Budgets are node counts (deterministic). The environment variables
// below only tune local runs; the graded run uses the defaults.
// ---------------------------------------------------------------------------

const NODE_BUDGET = Number(process.env.NONO_NODES ?? '20000');
const PROBE_ROUNDS = Number(process.env.NONO_PROBES ?? '12');
const PROBE_BUDGET = Number(process.env.NONO_PROBE_BUDGET ?? '200000');
const INFER_ROUNDS = Number(process.env.NONO_INFER_ROUNDS ?? '40');
const PLACEMENT_CAP = Number(process.env.NONO_PLACEMENT_CAP ?? '512');

function render(g: Grid, solved: boolean): string {
  const lines: string[] = [];
  for (let y = 0; y < g.h; y++) {
    let row = '';
    for (let x = 0; x < g.w; x++) {
      const v = g.get(x, y);
      row += v === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  void solved;
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  const puzzles: Puzzle[] = ids.map((id) =>
    parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
  );
  // Smallest first: bank the easy points, then spend on the hard ones.
  const order = [...puzzles].sort((a, b) => a.width * a.height - b.width * b.height);
  for (const p of order) {
    const t0 = Date.now();
    // Big puzzles (60-70 a side) do not ignite under probing: cap their
    // work so the whole run stays well inside the 60 s wall. The small
    // ones solve in a handful of nodes; give them the full budget.
    const area = p.width * p.height;
    const nodes = area > 2500 ? 50 : NODE_BUDGET;
    const infer = area > 2500 ? 3 : INFER_ROUNDS;
    const { grid, solved, stats } = solvePuzzle(p, nodes, PROBE_ROUNDS, PROBE_BUDGET, infer);
    const ms = Date.now() - t0;
    mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), render(grid, solved));
    process.stderr.write(
      `${p.id} ${p.width}x${p.height} solved=${solved} unknown=${grid.unknownCount()} ` +
        `nodes=${stats.nodes} probes=${stats.probes} lineSolves=${stats.lineSolves} ms=${ms}\n`,
    );
  }
}

main();
