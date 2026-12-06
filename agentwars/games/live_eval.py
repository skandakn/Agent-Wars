"""Zero-allocation tactical threat-pattern & fork-geometry evaluator for LiveGameState."""

from __future__ import annotations

from threading import local
from typing import Sequence

_SCRATCH = local()
_END_MASKS_CACHE: dict[tuple[int, int, int], tuple[tuple[int, int], ...]] = {}


class _ScratchBuffers:
    __slots__ = ("capacity", "stamp", "own_hits", "opp_hits", "generation")

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.stamp = [0] * capacity
        self.own_hits = [0] * capacity
        self.opp_hits = [0] * capacity
        self.generation = 0


def _get_window_end_pairs(
    rows: int,
    cols: int,
    win_k: int,
    windows: Sequence[Sequence[int]],
    window_masks: Sequence[int],
) -> tuple[tuple[int, int], ...]:
    key = (rows, cols, win_k)
    cached = _END_MASKS_CACHE.get(key)
    if cached is None:
        last = win_k - 1
        cached = tuple(
            (mask, (1 << window[0]) | (1 << window[last]))
            for mask, window in zip(window_masks, windows)
        )
        _END_MASKS_CACHE[key] = cached
    return cached


def evaluate_live_board(
    board: Sequence[int],
    rows: int,
    cols: int,
    win_k: int,
    player: int,
    windows: Sequence[Sequence[int]],
    own_bits: int = -1,
    opp_bits: int = -1,
    window_masks: Sequence[int] | None = None,
) -> float:
    """Evaluate a grid board from ``player``'s perspective in O(len(windows) * win_k).

    Features:
    - Open-ended threats (``_XX_``) scored substantially higher than half-blocked
      threats (``OXX_`` / edge-adjacent).
    - Split threats (``XX_X`` / ``X_XX``) detected and rewarded.
    - Multi-window fork intersections tracked via generation-stamped scratch buffers
      with zero heap allocations per call.
    - Active-player tempo bonus.
    """
    n = rows * cols
    scratch = getattr(_SCRATCH, "buffers", None)
    if scratch is None or n > scratch.capacity:
        scratch = _ScratchBuffers(max(512, n))
        _SCRATCH.buffers = scratch

    stamp = scratch.stamp
    own_hits = scratch.own_hits
    opp_hits = scratch.opp_hits
    gen = scratch.generation + 1
    if gen >= 1_000_000_000:
        stamp[:] = [0] * scratch.capacity
        gen = 1
    scratch.generation = gen

    use_bitboards = (
        window_masks is not None and own_bits >= 0 and opp_bits >= 0
    )
    if use_bitboards:
        window_data = _get_window_end_pairs(
            rows, cols, win_k, windows, window_masks
        )
        occupied_bits = own_bits | opp_bits
    else:
        window_data = tuple((window, ()) for window in windows)
        occupied_bits = 0

    opp = -player
    k = win_k
    k_minus_1 = k - 1
    k_minus_2 = k - 2
    score = 12.0
    own_threats = 0
    opp_threats = 0
    own_forks = 0
    opp_forks = 0

    center_col = cols >> 1
    for r in range(rows):
        c_cell = board[r * cols + center_col]
        if c_cell == player:
            score += 3.5
        elif c_cell == opp:
            score -= 3.5

    for window, end_mask in window_data:
        if use_bitboards:
            window_mask = window
            mine = (window_mask & own_bits).bit_count()
            theirs = (window_mask & opp_bits).bit_count()
            empty_bits = window_mask & ~occupied_bits
            e1 = -1
            e2 = -1
            if mine == k_minus_2 or theirs == k_minus_2:
                first_empty = empty_bits & -empty_bits
                e1 = first_empty.bit_length() - 1
                remaining_empty = empty_bits ^ first_empty
                e2 = remaining_empty.bit_length() - 1 if remaining_empty else -1
            if mine == k_minus_1 or theirs == k_minus_1:
                e1 = empty_bits.bit_length() - 1
        else:
            mine = 0
            theirs = 0
            e1 = -1
            e2 = -1
            for idx in window:
                cell = board[idx]
                if cell == player:
                    mine += 1
                elif cell == opp:
                    theirs += 1
                elif e1 == -1:
                    e1 = idx
                else:
                    e2 = idx

        if theirs == 0:
            if mine == 0:
                continue
            if mine == k:
                return 1_000_000.0
            if mine == k_minus_1:
                own_threats += 1
                if use_bitboards:
                    score += 145.0 if (1 << e1) & end_mask == 0 else 115.0
                elif e1 != window[0] and e1 != window[k_minus_1]:
                    score += 145.0
                else:
                    score += 115.0
                if stamp[e1] != gen:
                    stamp[e1] = gen
                    own_hits[e1] = 1
                    opp_hits[e1] = 0
                else:
                    own_hits[e1] += 1
                    if own_hits[e1] == 2:
                        own_forks += 1
            elif mine == k_minus_2 and k_minus_2 >= 1:
                if use_bitboards:
                    score += 48.0 if (occupied_bits & end_mask) == 0 else 16.0
                elif board[window[0]] == 0 and board[window[k_minus_1]] == 0:
                    score += 48.0
                else:
                    score += 16.0
                if e1 != -1:
                    if stamp[e1] != gen:
                        stamp[e1] = gen
                        own_hits[e1] = 1
                        opp_hits[e1] = 0
                    else:
                        own_hits[e1] += 1
                        if own_hits[e1] == 2:
                            own_forks += 1
                if e2 != -1:
                    if stamp[e2] != gen:
                        stamp[e2] = gen
                        own_hits[e2] = 1
                        opp_hits[e2] = 0
                    else:
                        own_hits[e2] += 1
                        if own_hits[e2] == 2:
                            own_forks += 1
            else:
                score += 2.5 * mine
        elif mine == 0:
            if theirs == k:
                return -1_000_000.0
            if theirs == k_minus_1:
                opp_threats += 1
                if use_bitboards:
                    score -= 175.0 if (1 << e1) & end_mask == 0 else 140.0
                elif e1 != window[0] and e1 != window[k_minus_1]:
                    score -= 175.0
                else:
                    score -= 140.0
                if stamp[e1] != gen:
                    stamp[e1] = gen
                    own_hits[e1] = 0
                    opp_hits[e1] = 1
                else:
                    opp_hits[e1] += 1
                    if opp_hits[e1] == 2:
                        opp_forks += 1
            elif theirs == k_minus_2 and k_minus_2 >= 1:
                if use_bitboards:
                    score -= 58.0 if (occupied_bits & end_mask) == 0 else 19.5
                elif board[window[0]] == 0 and board[window[k_minus_1]] == 0:
                    score -= 58.0
                else:
                    score -= 19.5
                if e1 != -1:
                    if stamp[e1] != gen:
                        stamp[e1] = gen
                        own_hits[e1] = 0
                        opp_hits[e1] = 1
                    else:
                        opp_hits[e1] += 1
                        if opp_hits[e1] == 2:
                            opp_forks += 1
                if e2 != -1:
                    if stamp[e2] != gen:
                        stamp[e2] = gen
                        own_hits[e2] = 0
                        opp_hits[e2] = 1
                    else:
                        opp_hits[e2] += 1
                        if opp_hits[e2] == 2:
                            opp_forks += 1
            else:
                score -= 3.0 * theirs

    if own_threats:
        score += 260.0 * own_threats
    if opp_threats >= 2:
        score -= 420.0 * opp_threats
    elif opp_threats == 1:
        score -= 150.0

    if own_forks:
        score += 85.0 * own_forks
    if opp_forks:
        score -= 100.0 * opp_forks

    return score
