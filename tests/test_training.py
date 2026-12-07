"""Smoke tests for Virtual League, Multi-Size Self-Play Trainer, and Web Arena."""

from __future__ import annotations

import json

from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState
from scripts.benchmark_suite import run_auto_tuner
from scripts.train_selfplay import make_multi_live_symmetry_fn, train_selfplay
from scripts.virtual_league import percentile, run_virtual_league, update_elo
from scripts.web_arena import get_elo, get_history, index, load_match_history_summary


def test_elo_and_percentile_math():
    r1, r2 = update_elo(1200.0, 1200.0, score_a=1.0, k_factor=32.0)
    assert r1 == 1216.0
    assert r2 == 1184.0

    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 95.0) >= 48.0
    assert percentile(vals, 99.0) >= 49.5
    assert percentile([], 95.0) == 0.0


def test_virtual_league_5x5_and_6x6_brackets():
    agents = [
        GreedyHeuristicAgent(name="Greedy"),
        RandomAgent(name="Random", seed=7),
    ]
    report = run_virtual_league(games_per_pair=2, time_limit=0.05, agents=agents)
    assert report["brackets"] == ["LiveGrid-5x5-k4", "LiveGrid-6x6-k4"]
    assert len(report["leaderboard"]) == 2
    assert len(report["matches"]) == 4

    for row in report["leaderboard"]:
        assert "elo" in row
        assert "p95_ms" in row
        assert "p99_ms" in row
        assert row["p99_ms"] >= row["p95_ms"] >= row["avg_ms"]


def test_train_selfplay_multi_size_book(tmp_path):
    book_path = str(tmp_path / "trained_book.json")
    mem = train_selfplay(
        game="all",
        output_path=book_path,
        greedy_games=2,
        mcts_games=2,
        selfplay_games=2,
        max_depth=3,
        time_limit=0.04,
        max_entries=500,
        eval_games=0,
    )
    assert len(mem) > 0
    raw = json.loads(open(book_path, "r", encoding="utf-8").read())
    assert len(raw) == len(mem)

    sym = make_multi_live_symmetry_fn()
    for n in (3, 4, 5, 6):
        s = LiveGameState(rows=n, cols=n, win_k=min(n, 4)).apply_action(0)
        s_rot = LiveGameState(rows=n, cols=n, win_k=min(n, 4)).apply_action(n - 1)
        k1, _ = sym(s.state_key(), 0)
        k2, _ = sym(s_rot.state_key(), n - 1)
        assert k1 == k2

    c4_l = ConnectKState(6, 7, 4).apply_action(0)
    c4_r = ConnectKState(6, 7, 4).apply_action(6)
    ck1, _ = sym(c4_l.state_key(), 1)
    ck2, _ = sym(c4_r.state_key(), 5)
    assert ck1 == ck2


def test_auto_tuner_spsa_and_grid_outputs_json(tmp_path):
    out_file = tmp_path / "tuned_params.json"
    cfg = run_auto_tuner(
        output_path=out_file,
        iterations=1,
        games_per_eval=2,
        time_limit=0.03,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert "mcts" in loaded and "hybrid" in loaded and "alphabeta" in loaded
    assert "exploration" in loaded["mcts"] and "rollout_depth" in loaded["mcts"]
    assert "mcts_branch_threshold" in loaded["hybrid"] and "endgame_threshold" in loaded["hybrid"]
    assert "max_depth" in loaded["alphabeta"] and "aspiration_window" in loaded["alphabeta"]
    assert cfg == loaded


def test_web_arena_telemetry_endpoints(tmp_path, monkeypatch):
    import scripts.virtual_league as vl

    monkeypatch.setattr(
        vl,
        "default_league_agents",
        lambda book_path=None: [
            GreedyHeuristicAgent(name="Greedy"),
            RandomAgent(name="Random", seed=7),
        ],
    )

    log_dir = tmp_path / "match_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "20261206_000001.jsonl").write_text(
        json.dumps(
            {
                "my_player": 1,
                "winner": 1,
                "turns": [{"action": 12, "elapsed_ms": 14.5}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary = load_match_history_summary(log_dir=log_dir)
    assert summary["total_matches"] == 1
    assert summary["wins"] == 1

    assert "AgentWars" in index()

    data = get_elo(refresh=True, games_per_pair=1, time_limit=0.02)
    assert "leaderboard" in data
    assert len(data["brackets"]) == 2

    hist = get_history()
    assert "total_matches" in hist
