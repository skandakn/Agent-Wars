---
name: agentwars-bitboard-optimization
description: Accelerate Python grid GameState adapters using integer bitboards, precomputed masks, and zero-allocation evaluation loops.
---

# AgentWars bitboard optimization

Use this skill when optimizing `LiveGameState`, `ConnectKState`, `GridKState`, or any newly revealed competition board game for maximum Python nodes/second.

## Optimization Playbook
- **Dual Bitboard Representation:** Store player occupancy as two Python `int` bitmasks (`_plus_bits`, `_minus_bits`) alongside the immutable `tuple` board (or reconstruct only on leaf/render). Bitwise operations (`&`, `|`, `<<`, `>>`) check winning `win_k` line masks in $O(1)$ per window without list indexing.
- **Module-Level Geometry Caches:** Precompute and cache `_WINDOW_MASKS_CACHE[(rows, cols, win_k)]` and `_CELL_ORDER_CACHE[(rows, cols)]` at module level instead of inside `__init__()`, keeping `apply_action()` near-zero overhead.
- **Compact Transposition Keys:** Include rule dimensions, bitboards, active player, `moves_played`, `last_move`, and `consecutive_passes` in `state_key()` so TT lookups avoid hashing full tuples while staying collision-free. Ensure `make_grid_symmetry_fn()` in `agentwars/core/memory.py` can decode the key format.
- **Single-Pass Move Ordering:** Score wins, blocks, and forks across all window masks in ONE pass over `_windows`, rather than scanning windows per candidate action ($O(\text{windows} \cdot k)$ instead of $O(N^2 \cdot k)$).
- **Benchmarking:** Verify speed with `tests/test_live_eval.py` (target `< 50ms` for 1,000 `7x7` board evaluations).
