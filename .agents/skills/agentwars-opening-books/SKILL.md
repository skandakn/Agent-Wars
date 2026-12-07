---
name: agentwars-opening-books
description: Build, canonicalize with symmetry folding, prune, and validate ExperienceMemory opening and blunder-avoidance books in AgentWars.
---

# AgentWars opening books & mistake memory

Use this skill when generating, tuning, or debugging `ExperienceMemory` and `scripts/train_selfplay.py` opening books (`agentwars/data/trained_book.json` or `data/live_memory.json`).

## Core Rules
- **Symmetry Canonicalization:** Always configure `board_shape=(rows, cols)` and `action_mode="cell"` (D4 8-way symmetry for square boards, 4-way for rectangular) or `action_mode="col"` (horizontal mirror for gravity Connect-K). Handle both `(board, player, ...)` tuples and 9-tuple bitboard `state_key()` formats.
- **High-Confidence Mistake Thresholds:** Never blacklist a move from a single noisy loss if it has ever won or drawn. Require repeated losses (`losses >= 2` with `wins == 0` and `draws == 0`) or high recency-weighted blunder penalty before flagging `is_known_mistake()`.
- **Instant Tie-Breaker Bias:** Keep `score_bias()` bounded (`[-10.0, 10.0]`) and scale root bias (`* 0.0001` inside `_search_root`) so opening books break ties toward proven winning lines without overriding real tactical search scores.
- **Fast Book I/O & Pruning:** Prune books with `prune_memory(max_entries=2000..50000)` before saving so JSON load/save stays under `50ms` during live matches.
- **Verify Before Shipping:** Run `python -m pytest tests/test_memory.py tests/test_training.py -v` and confirm the memorized agent strictly avoids documented losing openings.
