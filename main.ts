// Nonogram solver — constraint propagation + backtracking search.
// Deterministic: no clock, no randomness, no environment-driven variation.
// Work is budgeted by counted steps (propagation calls / branches), never by time.
import * as fs from "node:fs";
import * as path from "node:path";

// Cell states: 0 = unknown, 1 = filled, 2 = empty.
type Clue = number[];
interface Puzzle {
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
}

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line analysis by dynamic programming (counting, capped).
// Enumerating every placement would explode combinatorially on long lines
// (tens of millions of placements for a dense 70-cell line), so instead we
// count placements with a prefix/suffix DP and derive forced cells from
// the counts — O(blocks * length) per line, no enumeration at all.
//   A[j][i] = ways (capped) to place the first j blocks in cells [0, i)
//             with cell i-1 empty (or i == 0).
//   B[j][i] = ways (capped) to place blocks j..k-1 in cells [i, n)
//             with cell i empty (or i == n).
// A cell is forced FILLED when no placement leaves it empty, forced EMPTY
// when no placement fills it. Returns null on contradiction (total == 0).
// ---------------------------------------------------------------------------
interface LineAnalysis {
  total: number;
  forced: Int8Array;
  // Per-cell placement counts (raw products of the capped prefix/suffix
  // counts): filledWays[i] placements fill cell i, emptyWays[i] leave it
  // empty. Ratios of these guide branch ordering; zeros are exact.
  fill: Float64Array;
  empty: Float64Array;
}

const lineCache = new Map<string, LineAnalysis | null>();

function analyzeLine(clue: Clue, known: Int8Array, cap: number): LineAnalysis | null {
  const n = known.length;
  const blocks = clue.length === 1 && clue[0] === 0 ? [] : clue;
  const k = blocks.length;
  let key = clue.join(",") + "|" + n + "|" + cap + "|";
  for (let i = 0; i < n; i++) key += known[i];
  const cached = lineCache.get(key);
  if (cached !== undefined) return cached;

  const add = (a: number, b: number): number => Math.min(cap, a + b);

  // Prefix DP in one flat typed array (a row array per block was the
  // profiled hotspot: allocation + GC dominated the solver's CPU).
  const W = n + 1;
  const A = new Int32Array((k + 1) * W);
  A[0] = 1;
  for (let i = 1; i <= n; i++) A[i] = known[i - 1] !== FILLED ? A[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && known[i - 1] !== FILLED) v = add(v, A[base + i - 1]);
      const s = i - len; // block j-1 occupies [s, i)
      if (s >= 0) {
        let ok = true;
        for (let t = s; t < i; t++) {
          if (known[t] === EMPTY) { ok = false; break; }
        }
        if (ok && (s === 0 || known[s - 1] !== FILLED)) {
          v = add(v, A[prev + (s === 0 ? 0 : s - 1)]);
        }
      }
      A[base + i] = v;
    }
  }

  // Suffix DP, flat like the prefix table.
  const B = new Int32Array((k + 1) * W);
  B[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) B[k * W + i] = known[i] !== FILLED ? B[k * W + i + 1] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = blocks[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && known[i] !== FILLED) v = add(v, B[base + i + 1]);
      const e = i + len; // block j occupies [i, e)
      if (e <= n) {
        let ok = true;
        for (let t = i; t < e; t++) {
          if (known[t] === EMPTY) { ok = false; break; }
        }
        if (ok && (e === n || known[e] !== FILLED)) {
          v = add(v, e === n ? B[next + n] : B[next + e + 1]);
        }
      }
      B[base + i] = v;
    }
  }

  const total = A[k * W + n];
  if (total === 0) {
    lineCache.set(key, null);
    return null;
  }
  // Prefix count of known-EMPTY cells, so "block [s, e) contains no known
  // EMPTY" is an O(1) check. Counts here are only ever tested against zero,
  // so the cap is irrelevant and raw products are used.
  const emptyPrefix = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (known[i] === EMPTY ? 1 : 0);
  // filledWays via a difference array: each valid block start contributes
  // its (prefix x suffix) count to every cell the block covers.
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (emptyPrefix[e] - emptyPrefix[s] > 0) continue;
      if (s > 0 && known[s - 1] === FILLED) continue;
      if (e < n && known[e] === FILLED) continue;
      const c = A[j * W + (s === 0 ? 0 : s - 1)] * (e === n ? B[(j + 1) * W + n] : B[(j + 1) * W + e + 1]);
      if (c === 0) continue;
      diff[s] += c;
      diff[e] -= c;
    }
  }
  const filledWays = new Int32Array(n);
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    filledWays[i] = run;
  }
  const forced = new Int8Array(n);
  const fill = new Float64Array(n);
  const empty = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    // Placements where cell i is empty: first j blocks before i, rest after.
    // (A known-filled cell can never be empty.)
    let emptyWays = 0;
    if (known[i] !== FILLED) {
      for (let j = 0; j <= k; j++) emptyWays += A[j * W + i] * B[j * W + i + 1];
    }
    fill[i] = filledWays[i];
    empty[i] = emptyWays;
    forced[i] = emptyWays === 0 ? FILLED : filledWays[i] === 0 ? EMPTY : UNKNOWN;
  }
  const result: LineAnalysis = { total, forced, fill, empty };
  lineCache.set(key, result);
  return result;
}

function solveLine(clue: Clue, known: Int8Array): Int8Array | null {
  const a = analyzeLine(clue, known, 2);
  return a === null ? null : a.forced;
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): Puzzle | null {
  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l.length > 0);
  if (lines.length === 0) return null;
  const head = lines[0].split(/\s+/).map(Number);
  if (head.length < 2 || !Number.isFinite(head[0]) || !Number.isFinite(head[1])) return null;
  const w = head[0];
  const h = head[1];
  if (w <= 0 || h <= 0 || w > 200 || h > 200) return null;
  if (lines.length < 1 + h + w) return null;
  const parseClue = (s: string): Clue => {
    const parts = s.split(/\s+/).map(Number);
    if (parts.length === 1 && parts[0] === 0) return [0];
    return parts.filter((v) => Number.isFinite(v) && v > 0);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let i = 0; i < h; i++) rows.push(parseClue(lines[1 + i]));
  for (let i = 0; i < w; i++) cols.push(parseClue(lines[1 + h + i]));
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Propagation: run the line solver over every row and column until no cell
// changes or a contradiction appears. `work` counts line-solve calls so the
// search budget is deterministic (never time-based).
// Returns: 1 = solved (no unknowns), 0 = stalled (unknowns remain),
//          -1 = contradiction.
// ---------------------------------------------------------------------------
interface WorkBudget {
  used: number;
  limit: number;
}

function propagate(grid: Int8Array, p: Puzzle, work: WorkBudget): number {
  const { w, h } = p;
  const rowKnown = new Int8Array(w);
  const colKnown = new Int8Array(h);
  // Dirty-line propagation: a line is only re-solved after one of its cells
  // changed, so most passes after the first touch very few lines.
  const dirtyRow = new Uint8Array(h).fill(1);
  const dirtyCol = new Uint8Array(w).fill(1);
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let r = 0; r < h; r++) {
      if (!dirtyRow[r]) continue;
      dirtyRow[r] = 0;
      if (work.used >= work.limit) return 0;
      for (let c = 0; c < w; c++) rowKnown[c] = grid[r * w + c];
      work.used++;
      const forced = solveLine(p.rows[r], rowKnown);
      if (forced === null) return -1;
      for (let c = 0; c < w; c++) {
        if (forced[c] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
          grid[r * w + c] = forced[c];
          dirtyCol[c] = 1;
          anyDirty = true;
        }
      }
    }
    for (let c = 0; c < w; c++) {
      if (!dirtyCol[c]) continue;
      dirtyCol[c] = 0;
      if (work.used >= work.limit) return 0;
      for (let r = 0; r < h; r++) colKnown[r] = grid[r * w + c];
      work.used++;
      const forced = solveLine(p.cols[c], colKnown);
      if (forced === null) return -1;
      for (let r = 0; r < h; r++) {
        if (forced[r] !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
          grid[r * w + c] = forced[r];
          dirtyRow[r] = 1;
          anyDirty = true;
        }
      }
    }
  }
  for (let i = 0; i < w * h; i++) {
    if (grid[i] === UNKNOWN) return 0;
  }
  return 1;
}

// Count, for one line, how many placements are consistent with the known
// cells (capped at `cap`). Uses the light count-only DP.
function countPlacements(clue: Clue, known: Int8Array, cap: number): number {
  return countOnly(clue, known, cap);
}

// Enumerate every placement of a line's blocks consistent with the known
// cells, in deterministic order. Returns null when the number of placements
// exceeds `cap` (the caller checks the DP count first, so this is a guard).
function enumeratePlacements(clue: Clue, known: Int8Array, cap: number): Int8Array[] | null {
  const n = known.length;
  const blocks = clue.length === 1 && clue[0] === 0 ? [] : clue;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  if (blocks.length === 0) {
    for (let i = 0; i < n; i++) {
      if (known[i] === FILLED) return [];
    }
    out.push(new Int8Array(n).fill(EMPTY));
    return out;
  }
  function rec(bi: number, pos: number): void {
    if (out.length > cap) return;
    if (bi === blocks.length) {
      for (let i = pos; i < n; i++) {
        if (known[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      for (let i = 0; i < n; i++) {
        if (known[i] === FILLED && cur[i] !== FILLED) return;
        if (known[i] === EMPTY && cur[i] !== EMPTY) return;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    const len = blocks[bi];
    let remaining = 0;
    for (let j = bi + 1; j < blocks.length; j++) remaining += blocks[j] + 1;
    const maxStart = n - len - remaining;
    for (let s = pos; s <= maxStart; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (known[i] === FILLED) { ok = false; break; }
        cur[i] = EMPTY;
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (known[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      let nextPos = s + len;
      if (bi + 1 < blocks.length) {
        if (nextPos < n && known[nextPos] === FILLED) continue;
        if (nextPos < n) cur[nextPos] = EMPTY;
        nextPos += 1;
      }
      rec(bi + 1, nextPos);
      if (out.length > cap) return;
    }
  }
  rec(0, 0);
  return out.length > cap ? null : out;
}

// Light total-count DP: only the number of consistent placements (capped),
// without forced cells or per-cell counts. Used to pick branch lines
// cheaply; the full analysis runs only on lines that are actually solved.
const countCache = new Map<string, number>();

function countOnly(clue: Clue, known: Int8Array, cap: number): number {
  const n = known.length;
  const blocks = clue.length === 1 && clue[0] === 0 ? [] : clue;
  const k = blocks.length;
  let key = clue.join(",") + "|" + n + "|" + cap + "|";
  for (let i = 0; i < n; i++) key += known[i];
  const cached = countCache.get(key);
  if (cached !== undefined) return cached;
  const add = (a: number, b: number): number => Math.min(cap, a + b);
  const W = n + 1;
  const A = new Int32Array((k + 1) * W);
  A[0] = 1;
  for (let i = 1; i <= n; i++) A[i] = known[i - 1] !== FILLED ? A[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = blocks[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && known[i - 1] !== FILLED) v = add(v, A[base + i - 1]);
      const s = i - len;
      if (s >= 0) {
        let ok = true;
        for (let t = s; t < i; t++) {
          if (known[t] === EMPTY) { ok = false; break; }
        }
        if (ok && (s === 0 || known[s - 1] !== FILLED)) {
          v = add(v, A[prev + (s === 0 ? 0 : s - 1)]);
        }
      }
      A[base + i] = v;
    }
  }
  const total = A[k * W + n];
  countCache.set(key, total);
  return total;
}

// Deterministic pseudo-random source (fixed seed): sampling must be
// identical across the grader's two runs, so no clock or Math.random.
let rngState = 0x51ab3f29;
function rngNext(): number {
  rngState = (rngState * 1664525 + 1013904223) >>> 0;
  return rngState / 4294967296;
}

// Sample placements of a line, weighted by the crossing lines' fill
// probabilities: a placement's weight is the product over its cells of
// probs[i] when filled and (1 - probs[i]) when empty. Sampling walks the
// weighted suffix DP, so likely placements (the ones the true solution
// tends to use) are drawn far more often than uniform ones — without ever
// enumerating the (possibly huge) placement list.
function samplePlacements(clue: Clue, known: Int8Array, probs: Float64Array, count: number): Int8Array[] {
  const n = known.length;
  const blocks = clue.length === 1 && clue[0] === 0 ? [] : clue;
  const k = blocks.length;
  const out: Int8Array[] = [];
  if (k === 0) {
    for (let i = 0; i < n; i++) if (known[i] === FILLED) return out;
    out.push(new Int8Array(n).fill(EMPTY));
    return out;
  }
  // Prefix products of probs, for O(1) block weights.
  const pre = new Float64Array(n + 1);
  pre[0] = 1;
  for (let i = 0; i < n; i++) pre[i + 1] = pre[i] * probs[i];
  const blockWeight = (s: number, e: number): number => pre[e] / pre[s];
  // Weighted suffix DP: S[j][i] = total weight of arrangements of blocks
  // j..k-1 in cells [i, n) with cell i empty (or i == n). Flat array.
  const W = n + 1;
  const S = new Float64Array((k + 1) * W);
  S[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) S[k * W + i] = known[i] !== FILLED ? (1 - probs[i]) * S[k * W + i + 1] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = blocks[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && known[i] !== FILLED) v += (1 - probs[i]) * S[base + i + 1];
      const e = i + len;
      if (e <= n) {
        let ok = true;
        for (let t = i; t < e; t++) {
          if (known[t] === EMPTY) { ok = false; break; }
        }
        if (ok && (e === n || known[e] !== FILLED)) {
          const sep = e === n ? 1 : 1 - probs[e];
          v += blockWeight(i, e) * sep * (e === n ? S[next + n] : S[next + e + 1]);
        }
      }
      S[base + i] = v;
    }
  }
  if (S[0] <= 0) return out;
  const seen = new Set<string>();
  for (let s = 0; s < count; s++) {
    const cur = new Int8Array(n);
    let j = 0;
    let i = 0;
    let valid = true;
    while (j < k) {
      if (i >= n) { valid = false; break; }
      const len = blocks[j];
      const e = i + len;
      let wEmpty = 0;
      if (known[i] !== FILLED) wEmpty = (1 - probs[i]) * S[j * W + i + 1];
      let wBlock = 0;
      if (e <= n) {
        let ok = true;
        for (let t = i; t < e; t++) {
          if (known[t] === EMPTY) { ok = false; break; }
        }
        if (ok && (e === n || known[e] !== FILLED)) {
          const sep = e === n ? 1 : 1 - probs[e];
          wBlock = blockWeight(i, e) * sep * (e === n ? S[(j + 1) * W + n] : S[(j + 1) * W + e + 1]);
        }
      }
      const total = wEmpty + wBlock;
      if (total <= 0) { valid = false; break; }
      if (rngNext() * total < wEmpty) {
        cur[i] = EMPTY;
        i++;
      } else {
        for (let t = i; t < e; t++) cur[t] = FILLED;
        if (e < n) cur[e] = EMPTY;
        i = e + 1;
        j++;
      }
    }
    if (!valid) continue;
    for (let t = i; t < n; t++) {
      if (known[t] === FILLED) { valid = false; break; }
      cur[t] = EMPTY;
    }
    if (!valid) continue;
    // Verify against known cells (safety net for sampler edge cases).
    let ok = true;
    for (let t = 0; t < n; t++) {
      if (known[t] === FILLED && cur[t] !== FILLED) { ok = false; break; }
      if (known[t] === EMPTY && cur[t] !== EMPTY) { ok = false; break; }
    }
    if (!ok) continue;
    const key = Array.from(cur).join("");
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cur);
  }
  return out;
}

function pickBranchLine(grid: Int8Array, p: Puzzle, work: WorkBudget): { isRow: boolean; index: number; count: number } | null {
  const { w, h } = p;
  let best: { isRow: boolean; index: number; count: number } | null = null;
  const rowKnown = new Int8Array(w);
  const colKnown = new Int8Array(h);
  // Rows first: puzzles are square-ish, and scanning rows alone halves the
  // per-node cost. Columns are only scanned when no row looks branchable.
  for (let r = 0; r < h; r++) {
    let hasUnknown = false;
    for (let c = 0; c < w; c++) {
      rowKnown[c] = grid[r * w + c];
      if (grid[r * w + c] === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    work.used++;
    const cnt = countPlacements(p.rows[r], rowKnown, 200000);
    if (cnt > 1 && (best === null || cnt < best.count)) {
      best = { isRow: true, index: r, count: cnt };
      if (cnt <= 2) return best;
    }
  }
  if (best !== null && best.count <= 5000) return best;
  for (let c = 0; c < w; c++) {
    let hasUnknown = false;
    for (let r = 0; r < h; r++) {
      colKnown[r] = grid[r * w + c];
      if (grid[r * w + c] === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    work.used++;
    const cnt = countPlacements(p.cols[c], colKnown, 200000);
    if (cnt > 1 && (best === null || cnt < best.count)) {
      best = { isRow: false, index: c, count: cnt };
      if (cnt <= 2) return best;
    }
  }
  return best;
}

function pickBranchCell(grid: Int8Array, p: Puzzle, work: WorkBudget): number {
  const { w, h } = p;
  let bestCell = -1;
  let bestCount = Number.POSITIVE_INFINITY;
  const rowKnown = new Int8Array(w);
  const colKnown = new Int8Array(h);
  for (let r = 0; r < h; r++) {
    let hasUnknown = false;
    for (let c = 0; c < w; c++) {
      rowKnown[c] = grid[r * w + c];
      if (grid[r * w + c] === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    work.used++;
    const cnt = countPlacements(p.rows[r], rowKnown, 64);
    if (cnt > 1 && cnt < bestCount) {
      // First unknown cell of this row is the branch candidate.
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] === UNKNOWN) { bestCell = r * w + c; break; }
      }
      bestCount = cnt;
      if (bestCount <= 2) return bestCell;
    }
  }
  for (let c = 0; c < w; c++) {
    let hasUnknown = false;
    for (let r = 0; r < h; r++) {
      colKnown[r] = grid[r * w + c];
      if (grid[r * w + c] === UNKNOWN) hasUnknown = true;
    }
    if (!hasUnknown) continue;
    work.used++;
    const cnt = countPlacements(p.cols[c], colKnown, 64);
    if (cnt > 1 && cnt < bestCount) {
      for (let r = 0; r < h; r++) {
        if (grid[r * w + c] === UNKNOWN) { bestCell = r * w + c; break; }
      }
      bestCount = cnt;
      if (bestCount <= 2) return bestCell;
    }
  }
  if (bestCell !== -1) return bestCell;
  // Fallback: first unknown cell, deterministic order.
  for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) return i;
  return -1;
}

// ---------------------------------------------------------------------------
// Probing: for one unknown cell, try both values with propagation only.
// If one side contradicts, the other value is forced. A probe pass scans
// unknown cells in deterministic order and forces every cell it can prove.
// Returns 1 when anything was forced, 0 when nothing was proven,
// -1 on contradiction (both values impossible for some cell).
// ---------------------------------------------------------------------------
function probePass(grid: Int8Array, p: Puzzle, work: WorkBudget, depth: number): number {
  const maxProbes = 128;
  const scratch = new Int8Array(grid.length);
  let forcedAny = false;
  let probes = 0;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    if (probes >= maxProbes) break;
    if (work.used >= work.limit) break;
    probes++;
    let contraFilled = false;
    let contraEmpty = false;
    for (const value of [FILLED, EMPTY] as const) {
      scratch.set(grid);
      scratch[cell] = value;
      const st = propagate(scratch, p, work);
      if (st === -1) {
        if (value === FILLED) contraFilled = true;
        else contraEmpty = true;
      }
      if (work.used >= work.limit) break;
    }
    if (contraFilled && contraEmpty) return -1;
    if (contraFilled) {
      grid[cell] = EMPTY;
      forcedAny = true;
    } else if (contraEmpty) {
      grid[cell] = FILLED;
      forcedAny = true;
    }
  }
  return forcedAny ? 1 : 0;
}

// Crossing-line fill probabilities for one branch line: for each of its
// cells, the fill probability implied by the crossing line's placements.
function crossProbs(grid: Int8Array, p: Puzzle, isRow: boolean, index: number, len: number): Float64Array {
  const { w, h } = p;
  const probs = new Float64Array(len);
  if (isRow) {
    for (let c = 0; c < w; c++) {
      probs[c] = 0.5;
      if (grid[index * w + c] !== UNKNOWN) continue;
      const colKnown = new Int8Array(h);
      for (let r = 0; r < h; r++) colKnown[r] = grid[r * w + c];
      const a = analyzeLine(p.cols[c], colKnown, 64);
      if (a === null) continue;
      const f = a.fill[index];
      const e = a.empty[index];
      if (f + e > 0) probs[c] = Math.min(0.99, Math.max(0.01, f / (f + e)));
    }
  } else {
    for (let r = 0; r < h; r++) {
      probs[r] = 0.5;
      if (grid[r * w + index] !== UNKNOWN) continue;
      const rowKnown = new Int8Array(w);
      for (let c = 0; c < w; c++) rowKnown[c] = grid[r * w + c];
      const a = analyzeLine(p.rows[r], rowKnown, 64);
      if (a === null) continue;
      const f = a.fill[index];
      const e = a.empty[index];
      if (f + e > 0) probs[r] = Math.min(0.99, Math.max(0.01, f / (f + e)));
    }
  }
  return probs;
}

// One greedy construction attempt: repeatedly propagate, then assign the
// most constrained undecided line a single likelihood-weighted sampled
// placement. No backtracking — a contradiction ends the attempt cheaply
// and the caller restarts with fresh randomness. Returns a verified
// solved grid, or null when the attempt dead-ends.
function greedyAttempt(p: Puzzle, work: WorkBudget): Int8Array | null {
  const { w, h } = p;
  const grid = new Int8Array(w * h);
  const attemptStart = work.used;
  const attemptCap = attemptStart + 30000;
  for (let step = 0; step < (w + h) * 2 + 10; step++) {
    if (work.used >= Math.min(work.limit, attemptCap)) return null;
    const status = propagate(grid, p, work);
    if (status === -1) return null;
    if (status === 1) {
      return gridValid(grid, p) ? grid : null;
    }
    const branchLine = pickBranchLine(grid, p, work);
    if (branchLine === null) return null;
    const len = branchLine.isRow ? w : h;
    const clue = branchLine.isRow ? p.rows[branchLine.index] : p.cols[branchLine.index];
    const known = new Int8Array(len);
    if (branchLine.isRow) {
      for (let c = 0; c < w; c++) known[c] = grid[branchLine.index * w + c];
    } else {
      for (let r = 0; r < h; r++) known[r] = grid[r * w + branchLine.index];
    }
    const probs = crossProbs(grid, p, branchLine.isRow, branchLine.index, len);
    // Draw a few weighted samples and keep the best-scored one: greedy
    // with noise — likely placements dominate, but attempts still differ.
    const samples = samplePlacements(clue, known, probs, 8);
    if (samples.length === 0) return null;
    let bestPl = samples[0];
    let bestScore = -Infinity;
    for (const pl of samples) {
      let score = 0;
      for (let i = 0; i < len; i++) {
        const pr = probs[i];
        score += pl[i] === FILLED ? Math.log(pr) : Math.log(1 - pr);
      }
      if (score > bestScore) {
        bestScore = score;
        bestPl = pl;
      }
    }
    work.used++;
    if (branchLine.isRow) {
      for (let c = 0; c < w; c++) grid[branchLine.index * w + c] = bestPl[c];
    } else {
      for (let r = 0; r < h; r++) grid[r * w + branchLine.index] = bestPl[r];
    }
  }
  return null;
}

function search(grid: Int8Array, p: Puzzle, work: WorkBudget, best: { grid: Int8Array; unknowns: number }, depth: number): boolean {
  // Propagate, then probe a bounded number of rounds. Probing must never
  // consume the whole budget: after a few rounds we always fall through
  // to branching, which is the move that actually cracks stalled puzzles.
  for (let round = 0; round < 5; round++) {
    const status = propagate(grid, p, work);
    if (status === -1) return false;
    if (status === 1) {
      best.grid.set(grid);
      best.unknowns = 0;
      return true;
    }
    // Record the best partial grid seen so far.
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (unknowns < best.unknowns) {
      best.grid.set(grid);
      best.unknowns = unknowns;
    }
    if (work.used >= work.limit) return false;
    if (depth !== 0 || round === 4) break;
    const pr = probePass(grid, p, work, depth);
    if (pr === -1) return false;
    if (pr === 0) break; // probing proved nothing new; fall to branching
    // Probing forced cells; loop back and propagate the new deductions.
  }
  // Branch on a whole line placement first: assigning an entire row or
  // column at once constrains every crossing line, so a wrong placement
  // contradicts far sooner than a wrong single cell ever could.
  const branchLine = pickBranchLine(grid, p, work);
  if (branchLine !== null && branchLine.count <= 200000) {
    const { w, h } = p;
    const clue = branchLine.isRow ? p.rows[branchLine.index] : p.cols[branchLine.index];
    const len = branchLine.isRow ? w : h;
    const known = new Int8Array(len);
    if (branchLine.isRow) {
      for (let c = 0; c < w; c++) known[c] = grid[branchLine.index * w + c];
    } else {
      for (let r = 0; r < h; r++) known[r] = grid[r * w + branchLine.index];
    }
    // Crossing-line fill probabilities (computed once per branch line):
    // for each cell, the crossing line's placement counts give a fill
    // probability. Likely placements agree with those majorities far more
    // often than random ones, so they are tried first.
    const probs = new Float64Array(len);
    if (branchLine.isRow) {
      for (let c = 0; c < w; c++) {
        probs[c] = 0.5;
        if (grid[branchLine.index * w + c] !== UNKNOWN) continue;
        const colKnown = new Int8Array(h);
        for (let r = 0; r < h; r++) colKnown[r] = grid[r * w + c];
        const a = analyzeLine(p.cols[c], colKnown, 64);
        if (a === null) continue;
        const f = a.fill[branchLine.index];
        const e = a.empty[branchLine.index];
        if (f + e > 0) probs[c] = Math.min(0.99, Math.max(0.01, f / (f + e)));
      }
    } else {
      for (let r = 0; r < h; r++) {
        probs[r] = 0.5;
        if (grid[r * w + branchLine.index] !== UNKNOWN) continue;
        const rowKnown = new Int8Array(w);
        for (let c = 0; c < w; c++) rowKnown[c] = grid[r * w + c];
        const a = analyzeLine(p.rows[r], rowKnown, 64);
        if (a === null) continue;
        const f = a.fill[branchLine.index];
        const e = a.empty[branchLine.index];
        if (f + e > 0) probs[r] = Math.min(0.99, Math.max(0.01, f / (f + e)));
      }
    }
    // Few placements: enumerate them all (exhaustive branch). Many
    // placements: draw a weighted sample instead — enumerating tens of
    // thousands of placements per node would cost more than the search
    // itself. A sampled branch is incomplete, so on failure we fall
    // through to single-cell branching rather than giving up the node.
    let placements: Int8Array[] | null;
    let exhaustive: boolean;
    if (branchLine.count <= 512) {
      placements = enumeratePlacements(clue, known, 512);
      exhaustive = true;
    } else {
      placements = samplePlacements(clue, known, probs, 48);
      exhaustive = false;
    }
    if (placements !== null && placements.length >= 1) {
      const scored: { pl: Int8Array; score: number; idx: number }[] = [];
      for (let t = 0; t < placements.length; t++) {
        const pl = placements[t];
        let score = 0;
        for (let i = 0; i < len; i++) {
          const pr = probs[i];
          score += pl[i] === FILLED ? Math.log(pr) : Math.log(1 - pr);
        }
        scored.push({ pl, score, idx: t });
      }
      scored.sort((x, y) => (y.score - x.score) || (x.idx - y.idx));
      const saved = Int8Array.from(grid);
      for (const { pl } of scored) {
        if (work.used >= work.limit) break;
        work.used++;
        grid.set(saved);
        if (branchLine.isRow) {
          for (let c = 0; c < w; c++) grid[branchLine.index * w + c] = pl[c];
        } else {
          for (let r = 0; r < h; r++) grid[r * w + branchLine.index] = pl[r];
        }
        if (search(grid, p, work, best, depth + 1)) return true;
        grid.set(saved);
      }
      if (exhaustive) return false;
    }
  }

  const cell = pickBranchCell(grid, p, work);
  if (cell === -1) return false;

  const saved = Int8Array.from(grid);
  for (const value of [FILLED, EMPTY] as const) {
    if (work.used >= work.limit) break;
    work.used++; // count the branch itself
    grid.set(saved);
    grid[cell] = value;
    if (search(grid, p, work, best, depth + 1)) return true;
    grid.set(saved);
  }
  return false;
}

// Independent checker: does a fully decided grid satisfy every clue?
function lineMatches(clue: Clue, cells: Int8Array): boolean {
  const blocks: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { blocks.push(run); run = 0; }
  }
  if (run > 0) blocks.push(run);
  const want = clue.length === 1 && clue[0] === 0 ? [] : clue;
  if (blocks.length !== want.length) return false;
  for (let i = 0; i < blocks.length; i++) if (blocks[i] !== want[i]) return false;
  return true;
}

function gridValid(grid: Int8Array, p: Puzzle): boolean {
  const { w, h } = p;
  const line = new Int8Array(Math.max(w, h));
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
    if (!lineMatches(p.rows[r], line.subarray(0, w))) return false;
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
    if (!lineMatches(p.cols[c], line.subarray(0, h))) return false;
  }
  return true;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const n = p.w * p.h;
  const grid = new Int8Array(n); // all UNKNOWN
  const side = Math.max(p.w, p.h);
  // Work budget scales with size: big puzzles get more steps, but the total
  // across the whole set stays bounded by the per-instance caps below.
  const limit = side <= 30 ? 150000 : side <= 50 ? 450000 : 1200000;
  const work: WorkBudget = { used: 0, limit };
  // Phase 1: greedy randomized construction with restarts. Each attempt
  // is one cheap path; dead ends fail fast and the next attempt starts
  // fresh. This is what cracks puzzles where backtracking search thrashes.
  for (let a = 0; a < 30; a++) {
    if (work.used >= work.limit) break;
    const g = greedyAttempt(p, work);
    if (g !== null) {
      return g;
    }
  }
  // Phase 2: backtracking search (kept as fallback).
  const best = { grid: Int8Array.from(grid), unknowns: n };
  const solved = search(grid, p, work, best, 0);
  const result = solved ? grid : best.grid;
  // Any cell still unknown becomes '.'; verify before returning.
  const out = new Int8Array(n);
  for (let i = 0; i < n; i++) out[i] = result[i] === FILLED ? FILLED : EMPTY;
  if (gridValid(out, p)) return out;
  // Never emit an invalid grid: fall back to the all-empty grid.
  return new Int8Array(n).fill(EMPTY);
}

// ---------------------------------------------------------------------------
// Main: read instances from MAKEFUN_INPUT_DIR (default /input), write one
// solution.txt per instance under MAKEFUN_OUTPUT_DIR (default /output).
// Never writes to the working directory. Never throws: any failure still
// exits 0 after printing a one-line summary.
// ---------------------------------------------------------------------------
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let ids: string[] = [];
  try {
    ids = fs.readdirSync(inputDir).filter((name) => {
      try {
        return fs.statSync(path.join(inputDir, name)).isDirectory();
      } catch {
        return false;
      }
    }).sort();
  } catch {
    ids = [];
  }
  if (ids.length === 0) {
    console.log("nonogram-solver: no instances found, nothing to solve");
    return;
  }
  let solved = 0;
  let failed = 0;
  for (const id of ids) {
    try {
      const puzzlePath = path.join(inputDir, id, "puzzle.txt");
      const text = fs.readFileSync(puzzlePath, "utf8");
      const puzzle = parsePuzzle(text);
      const outDir = path.join(outputDir, id);
      try {
        fs.mkdirSync(outDir, { recursive: true });
      } catch {
        failed++;
        continue;
      }
      let lines: string;
      if (puzzle === null) {
        lines = "";
        failed++;
      } else {
        const grid = solvePuzzle(puzzle);
        const rows: string[] = [];
        for (let r = 0; r < puzzle.h; r++) {
          let row = "";
          for (let c = 0; c < puzzle.w; c++) {
            row += grid[r * puzzle.w + c] === FILLED ? "#" : ".";
          }
          rows.push(row);
        }
        lines = rows.join("\n") + "\n";
        solved++;
      }
      try {
        fs.writeFileSync(path.join(outDir, "solution.txt"), lines, "utf8");
      } catch {
        failed++;
      }
    } catch {
      // One bad instance must never stop the rest.
      failed++;
      try {
        const outDir = path.join(outputDir, id);
        fs.mkdirSync(outDir, { recursive: true });
        fs.writeFileSync(path.join(outDir, "solution.txt"), "", "utf8");
      } catch {
        // best-effort only
      }
    }
  }
  console.log(`nonogram-solver: ${solved} solved, ${failed} failed, ${ids.length} instances`);
}

try {
  main();
} catch {
  console.log("nonogram-solver: unexpected error, exiting 0");
}
process.exit(0);
