from __future__ import annotations

import pytest

from scripts.play_pit import state_from_pit


def test_state_from_pit_maps_agent_seat_and_board():
    payload = {
        "state": {
            "game": "connect4",
            "you": "b",
            "ply": 1,
            "observation": {
                "rows": 6,
                "columns": 7,
                "grid": ["......."] * 5 + ["......R"],
                "heights": [0, 0, 0, 0, 0, 0, 1],
                "last_move": {"column": 7, "row": 1},
            },
        }
    }
    state = state_from_pit(payload)
    assert state.current_player() == 1
    assert state.board[-1] == -1
    assert state.heights[-1] == 1
    assert state.last_move == (5, 6)
    assert state.legal_actions() == [0, 1, 2, 3, 4, 5, 6]


def test_state_from_pit_maps_red_seat_to_agent():
    payload = {
        "state": {
            "game": "connect4",
            "you": "w",
            "ply": 0,
            "observation": {
                "rows": 6,
                "columns": 7,
                "grid": ["......."] * 6,
                "heights": [0] * 7,
                "last_move": None,
            },
        }
    }
    state = state_from_pit(payload)
    assert state.current_player() == 1
    assert not any(state.board)


def test_state_from_pit_rejects_bad_observations():
    with pytest.raises(ValueError):
        state_from_pit({"state": {"game": "chess"}})
