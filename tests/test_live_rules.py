"""Parity and edge-case tests for LiveGameState and parse_raw_state."""

from __future__ import annotations

import pytest

from agentwars.games.live_game import LiveGameState, normalize_player, parse_raw_state


def test_player_normalization():
    assert normalize_player(1) == 1
    assert normalize_player("P1") == 1
    assert normalize_player(2) == -1
    assert normalize_player(-1) == -1
    assert normalize_player("P2") == -1
    with pytest.raises(ValueError):
        normalize_player(99)


def test_legal_actions_and_apply_action():
    state = LiveGameState(rows=3, cols=3, win_k=3)
    assert state.current_player() == 1
    assert state.legal_actions() == list(range(9))

    nxt = state.apply_action(4)
    assert nxt.current_player() == -1
    assert 4 not in nxt.legal_actions()
    assert nxt.moves_played == 1
    assert state.state_key() != nxt.state_key()

    with pytest.raises(ValueError):
        nxt.apply_action(4)
    with pytest.raises(ValueError):
        nxt.apply_action(99)


def test_win_and_draw_detection():
    # Player 1 wins top row
    s = LiveGameState()
    for move in (0, 3, 1, 4, 2):
        s = s.apply_action(move)
    assert s.is_terminal()
    assert s.winner() == 1
    assert s.legal_actions() == []

    # Draw board
    draw_board = (
        1, -1, 1,
        1, -1, -1,
        -1, 1, 1,
    )
    draw_state = LiveGameState(board=draw_board, player=1, moves_played=9)
    assert draw_state.is_terminal()
    assert draw_state.winner() == 0
    assert draw_state.evaluate(1) == 0.0


def test_parse_raw_state_2d_and_1d():
    raw_2d = {
        "board": [
            [1, 0, 2],
            [0, 1, 0],
            [0, 0, 0],
        ],
        "player": 2,
        "win_k": 3,
    }
    s = parse_raw_state(raw_2d)
    assert s.rows == 3 and s.cols == 3
    assert s.current_player() == -1
    assert s.board == (1, 0, -1, 0, 1, 0, 0, 0, 0)
    assert not s.is_terminal()


def test_parse_raw_state_aliases_and_strict_validation():
    # 1. Alias fields: grid, active_player, win_length
    raw_aliases_2d = {
        "grid": [
            ["X", 0, "O"],
            [0, "X", 0],
            [0, 0, 0],
        ],
        "active_player": "P2",
        "win_length": 3,
    }
    s2 = parse_raw_state(raw_aliases_2d)
    assert s2.rows == 3 and s2.cols == 3 and s2.win_k == 3
    assert s2.current_player() == -1
    assert s2.board == (1, 0, -1, 0, 1, 0, 0, 0, 0)

    # 2. 1D aliases: cells, height, width, turn, k
    raw_aliases_1d = {
        "cells": [0] * 16,
        "height": 4,
        "width": 4,
        "turn": "P1",
        "k": 3,
    }
    s1 = parse_raw_state(raw_aliases_1d)
    assert s1.rows == 4 and s1.cols == 4 and s1.win_k == 3
    assert s1.current_player() == 1

    # 3. Strict validation rejects ragged 2D boards and 1D length mismatches
    with pytest.raises(ValueError, match="Ragged"):
        parse_raw_state({"board": [[1, 0], [0]], "player": 1})

    with pytest.raises(ValueError, match="does not match"):
        parse_raw_state({"board": [0] * 10, "rows": 3, "cols": 3, "player": 1})

    with pytest.raises(ValueError):
        parse_raw_state({"board": [], "player": 1})


def test_run_live_smoke_all_formats(tmp_path):
    from scripts.run_live import run_smoke_all_formats

    res = run_smoke_all_formats(
        time_limit=0.15,
        memory_path=str(tmp_path / "smoke_mem.json"),
        match_log_dir=tmp_path / "logs",
    )
    assert res["1d_int"] == 2
    assert res["2d_int"] == 2
    assert res["tuple"] == (0, 2)
    assert res["dict"] == {"row": 0, "col": 2}
    assert res["algebraic"] == "c1"
