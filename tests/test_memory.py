"""Tests for ExperienceMemory symmetry, pruning, and UCB opening book."""

from __future__ import annotations

import time

from agentwars.core.memory import ExperienceMemory, make_grid_symmetry_fn
from agentwars.games.grid_k import GridKState
from agentwars.games.live_game import LiveGameState


def test_make_grid_symmetry_fn_preserves_2tuple_and_3tuple_keys():
    sym = make_grid_symmetry_fn(3, 3, action_mode="cell")

    # 2-tuple (board, player) from GridKState
    g = GridKState(3, 3, 3).apply_action(0)  # top-left
    g_rot = GridKState(3, 3, 3).apply_action(2)  # top-right (90-deg CW)
    k1, a1 = sym(g.state_key(), 4)
    k2, a2 = sym(g_rot.state_key(), 4)
    assert len(k1) == 2
    assert k1 == k2
    assert a1 == a2 == 4

    # 3-tuple (board, player, consecutive_passes) from LiveGameState
    s_pass0 = LiveGameState(rows=3, cols=3, win_k=3, consecutive_passes=0).apply_action(0)
    s_pass0_rot = LiveGameState(rows=3, cols=3, win_k=3, consecutive_passes=0).apply_action(8)
    s_pass1 = LiveGameState(
        rows=3,
        cols=3,
        win_k=3,
        board=s_pass0.board,
        player=s_pass0.current_player(),
        consecutive_passes=1,
    )

    ck_0a, ca_0a = sym(s_pass0.state_key(), 1)
    ck_0b, ca_0b = sym(s_pass0_rot.state_key(), 7)
    ck_1, _ = sym(s_pass1.state_key(), 1)

    assert len(ck_0a) == 3
    assert ck_0a[2] == 0
    assert ck_1[2] == 1
    assert ck_0a == ck_0b
    assert ca_0a == ca_0b
    assert ck_0a != ck_1


def test_live_game_state_symmetry_doubles_learning():
    mem = ExperienceMemory(board_shape=(3, 3), action_mode="cell")
    s0 = LiveGameState(rows=3, cols=3, win_k=3)
    # Record wins when playing corner 0 on empty 3x3 LiveGameState
    for _ in range(3):
        mem.record_game([(s0.state_key(), 0, 1)], winner=1, my_player=1)

    # All 4 symmetric corners on empty board should share the winning bias
    for corner in (0, 2, 6, 8):
        assert mem.get_bias(s0.state_key(), corner) > 0


def test_prune_memory_keeps_high_value_and_bounds_size():
    mem = ExperienceMemory()
    for i in range(150):
        sk = ((i,), 1, 0)
        mem.record_game([(sk, i % 5, 1)], winner=1, my_player=1)

    # Give state 42 extra visits so it must survive pruning
    hot_key = ((42,), 1, 0)
    for _ in range(5):
        mem.record_game([(hot_key, 2, 1)], winner=1, my_player=1)

    removed = mem.prune_memory(max_entries=25)
    assert removed == 125
    assert len(mem) == 25
    assert mem.get_bias(hot_key, 2) > 0

    assert mem.prune_memory(max_entries=0) == 25
    assert len(mem) == 0


def test_suggest_book_move_ucb_and_speed():
    mem = ExperienceMemory(board_shape=(5, 5), action_mode="cell")
    s0 = LiveGameState(rows=5, cols=5, win_k=4)
    sk = s0.state_key()
    legal = s0.legal_actions()

    # Empty book -> None
    assert mem.suggest_book_move(sk, legal) is None

    # Move 6 has only 2 visits (< min_visits=3) -> ignored
    for _ in range(2):
        mem.record_game([(sk, 6, 1)], winner=1, my_player=1)
    assert mem.suggest_book_move(sk, legal, min_visits=3) is None

    # Move 12 (center) has 4 wins, 0 losses -> selected
    for _ in range(4):
        mem.record_game([(sk, 12, 1)], winner=1, my_player=1)
    # Move 0 has 4 losses -> rejected
    for _ in range(4):
        mem.record_game([(sk, 0, 1)], winner=-1, my_player=1)

    t0 = time.perf_counter()
    suggested = mem.suggest_book_move(sk, legal, min_visits=3, min_win_rate=0.55)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert suggested == 12
    assert elapsed_ms < 1.0, f"Book lookup took {elapsed_ms:.3f}ms"


def test_wilson_lower_bound_rejects_low_sample_lucky_wins():
    mem = ExperienceMemory()
    s0 = LiveGameState(rows=4, cols=4, win_k=3)
    sk = s0.state_key()
    legal = s0.legal_actions()

    # Move 5 has 2 wins, 1 loss (naive win_rate = 0.667 >= 0.55, but Wilson LB < 0.55)
    mem.record_game([(sk, 5, 1)], winner=1, my_player=1)
    mem.record_game([(sk, 5, 1)], winner=1, my_player=1)
    mem.record_game([(sk, 5, 1)], winner=-1, my_player=1)
    assert mem.suggest_book_move(sk, legal, min_visits=3, min_win_rate=0.55) is None

    # Move 6 has 8 wins, 1 loss (high confidence -> Wilson LB > 0.55)
    for _ in range(8):
        mem.record_game([(sk, 6, 1)], winner=1, my_player=1)
    mem.record_game([(sk, 6, 1)], winner=-1, my_player=1)
    assert mem.suggest_book_move(sk, legal, min_visits=3, min_win_rate=0.55) == 6


def test_opponent_tracker_estimates_greedy_and_blundering_bots():
    from agentwars.core.baselines import GreedyHeuristicAgent
    from agentwars.core.opponents import OpponentTracker

    # 1. Greedy bot observed on LiveGameState(4, 4, 3)
    tracker = OpponentTracker()
    greedy = GreedyHeuristicAgent()
    s = LiveGameState(rows=4, cols=4, win_k=3)
    for _ in range(3):
        if s.is_terminal():
            break
        act = greedy.choose_action(s, time_limit=0.1)
        tracker.observe(s, act)
        s = s.apply_action(act)

    assert tracker.moves_observed == 3
    assert tracker.greediness() >= 0.66
    assert tracker.estimated_strength() in ("greedy", "tactical")

    # 2. Blundering opponent missing a 1-ply win -> blunder_rate > 0 & 'sharp' style
    tracker.reset()
    win_board = (
        1, 1, 0,
        -1, -1, 0,
        0, 0, 0,
    )
    s_win = LiveGameState(3, 3, 3, board=win_board, player=1, moves_played=4)
    tracker.observe(s_win, 6)  # Misses win at 2 AND allows -1 win at 5
    tracker.observe(s_win, 7)
    assert tracker.blunder_rate() == 1.0
    assert tracker.estimated_strength() == "random"
    assert tracker.recommended_style() == "sharp"
