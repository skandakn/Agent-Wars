"""Tests for 50 diverse opponent archetypes and 9-game Championship Gate."""

from __future__ import annotations

from agentwars.core.opponents import build_50_opponents, build_elite_50_opponents
from scripts.gauntlet_50 import (
    ALL_9_GAMES,
    FULL_SUITE_GAMES,
    run_championship_gate,
    run_gauntlet,
)


def test_50_unique_opponents_exist():
    opps = build_50_opponents()
    assert len(opps) == 50
    assert len({o.name for o in opps}) == 50

    elite = build_elite_50_opponents()
    assert len(elite) == 50
    assert len({o.name for o in elite}) == 50


def test_champion_dominates_50_opponents_on_live3(tmp_path):
    res = run_gauntlet(
        game="live3",
        rounds=2,
        games_per_bot=2,
        time_limit=0.06,
        memory_path=str(tmp_path / "gauntlet_mem.json"),
    )
    assert res["win_rate"] >= 0.70
    assert res["elo"] > 1200.0
    assert res["p95_ms"] < 250.0
    assert res["p99_ms"] < 350.0
    assert res["zero_timeout_compliant"] is True
    assert res["learned_states"] > 0


def test_championship_gate_hybrid_vs_alphabeta_and_9_adapters(tmp_path):
    assert len(ALL_9_GAMES) == 9
    gate = run_championship_gate(
        games=("live3", "nim"),
        rounds=1,
        games_per_bot=1,
        time_limit=0.04,
        memory_dir=tmp_path / "gate",
        opponent_limit=10,
    )
    assert gate["games"] == ["live3", "nim"]
    for kind in ("hybrid", "alphabeta"):
        s = gate["summary"][kind]
        assert s["avg_win_rate"] >= 0.70
        assert s["zero_timeout_compliant"] is True
        assert s["max_p99_ms"] < 350.0


def test_full_suite_gate_4_games_elo_and_latency(tmp_path):
    assert FULL_SUITE_GAMES == ("live5", "connect4", "othello", "breakthrough")
    gate = run_championship_gate(
        games=FULL_SUITE_GAMES,
        rounds=1,
        games_per_bot=1,
        time_limit=0.04,
        memory_dir=tmp_path / "full_suite",
        opponent_limit=4,
    )
    assert gate["games"] == list(FULL_SUITE_GAMES)
    for kind in ("hybrid", "alphabeta"):
        s = gate["summary"][kind]
        assert s["avg_elo"] >= 1100.0
        assert s["max_p95_ms"] < 250.0
        assert s["max_p99_ms"] < 350.0
        assert s["zero_timeout_compliant"] is True


def test_champion_dominates_elite_50_on_connect4(tmp_path):
    res = run_gauntlet(
        game="connect4",
        rounds=1,
        games_per_bot=2,
        time_limit=0.06,
        memory_path=str(tmp_path / "elite_c4.json"),
        elite=True,
    )
    assert res["win_rate"] >= 0.55
