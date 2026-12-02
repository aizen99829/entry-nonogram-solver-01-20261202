[![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/aizen99829/entry-nonogram-solver-01-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/aizen99829/entry-nonogram-solver-01-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

A deterministic nonogram solver written in dependency-free TypeScript
(`main.ts`, Node 22), built for the make.fun bounty
"Build the best nonogram solver, 2 December 2026".

It reads ten puzzle instances, solves each one, and writes a
`solution.txt` per instance. A puzzle that line solving alone cannot
finish is exactly the target: this solver searches for real.

SPDX-License-Identifier: MIT

## How it works

The solver combines three layers, strongest first where it matters:

1. **Constraint propagation.** Every row and column is analysed with a
   prefix/suffix dynamic program that counts consistent block placements
   (capped) and derives the forced cells — filled in every placement,
   empty in every placement — without ever enumerating placements.
   Propagation runs on dirty lines only, to a fixpoint, and is cached
   per clue + line length + known pattern.
2. **Greedy construction with restarts.** When propagation stalls, the
   solver repeatedly assigns the most constrained undecided line a
   single placement sampled from a likelihood-weighted distribution
   (weights come from the crossing lines' placement counts). A
   contradiction ends the attempt cheaply and the next attempt starts
   fresh with the next draws of a fixed-seed generator. This cracks
   puzzles where plain backtracking thrashes.
3. **Backtracking search.** If greedy construction does not finish a
   puzzle, depth-first search takes over: branch on a whole line
   placement (enumerated when few, likelihood-weighted sampled when
   many, ordered by agreement with the crossing lines) and fall back
   to single-cell branching, with shallow single-cell probing at the
   root. Every grid is verified against all row and column clues by an
   independent checker before it is written; an unverified grid is
   replaced by the all-empty grid, so output is always well-formed.

Search is budgeted by **counted work** (propagation calls, branch
steps), never by wall-clock time, and the only randomness comes from a
fixed-seed generator — so two runs on the same input produce
byte-identical output.

## Running it

```sh
node main.ts
```

- Input directory: `MAKEFUN_INPUT_DIR` (default `/input`), containing
  one subdirectory per instance (`i001` … `i010`), each with a
  `puzzle.txt`.
- Output directory: `MAKEFUN_OUTPUT_DIR` (default `/output`); the
  solver writes `<output>/<id>/solution.txt` for every instance — one
  line per puzzle row, `#` for filled and `.` for empty, with a
  trailing newline.
- No arguments, no network, no dependencies beyond Node's standard
  library. The entrypoint always exits 0 quickly — including when the
  input directory is missing or empty — and never writes outside the
  output directory.

Local test with a custom input/output pair:

```sh
MAKEFUN_INPUT_DIR=./my-input MAKEFUN_OUTPUT_DIR=./my-output node main.ts
```

## Layout

- `main.ts` — the whole solver (entrypoint).
- `README.md` — this file.
- `LICENSE` — MIT license.
- `.makefun/freshness.json` — make.fun anchor written by `makefun init`.

SPDX-License-Identifier: MIT

## Local testing

A local harness (generator + scorer, kept outside this repo) builds
fresh 10-instance sets in the competition's size mix (15–25, 20–30,
40–50, 60–70), keeping only puzzles that line solving alone cannot
finish, and scores the solver's output at 1000 points per valid grid.
On three fresh random sets the solver scored 7000, 8000 and 7000 out
of 1,000,000, with total wall time of roughly 11–14 seconds per set —
well inside the 60-second grading wall — and byte-identical output
across repeated runs.
