"""Tests for 50 diverse opponent archetypes and Countermove-upgraded search."""

from __future__ import annotations

from agentwars.core.opponents import build_50_opponents, build_elite_50_opponents
from scripts.gauntlet_50 import run_gauntlet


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
    assert res["win_rate"] >= 0.75
    assert res["learned_states"] > 0


def test_full_suite_gauntlet_elo_and_latency_compliance(tmp_path):
    from scripts.gauntlet_50 import run_full_suite
    from scripts.web_arena import HTML_PAGE

    res = run_full_suite(
        games=("live5", "connect4", "othello", "breakthrough"),
        rounds=1,
        games_per_bot=2,
        time_limit=0.05,
        memory_path=str(tmp_path / "full_gauntlet.json"),
        max_opponents=6,
    )
    assert set(res["games"].keys()) == {"live5", "connect4", "othello", "breakthrough"}
    assert res["avg_win_rate"] >= 0.55
    assert res["avg_elo"] >= 1150.0
    assert res["compliant_3_55s"] is True
    assert res["max_ms"] < 3550.0

    for g_stats in res["games"].values():
        assert g_stats["p99_ms"] >= g_stats["p95_ms"]
        assert g_stats["compliant_3_55s"] == 1.0

    assert "/api/elo" in HTML_PAGE
    assert "eloBody" in HTML_PAGE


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
