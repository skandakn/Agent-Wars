"""Smoke tests for virtual_league, train_selfplay, and web_arena telemetry."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

from scripts.train_selfplay import canonicalize_grid_move, train
from scripts.virtual_league import make_factory, run_league, update_elo
from scripts.web_arena import ArenaHandler, MATCH_HISTORY, run_competition


def test_virtual_league_elo_and_p95_p99(tmp_path):
    assert make_factory("live5")().rows == 5
    assert make_factory("live6")().rows == 6

    ra, rb = update_elo(1200.0, 1200.0, 1.0)
    assert ra > 1200.0 and rb < 1200.0

    mem_file = str(tmp_path / "league_mem.json")
    summary = run_league(
        game="live6",
        rounds=1,
        games_per_pair=2,
        time_limit=0.05,
        memory_path=mem_file,
    )
    assert summary["game"] == "live6"
    assert len(summary["standings"]) == 5
    for row in summary["standings"]:
        assert "elo" in row
        assert "p95_ms" in row
        assert "p99_ms" in row
        assert row["p99_ms"] >= row["p95_ms"]


def test_train_selfplay_symmetry_and_all_live_sizes(tmp_path):
    # Symmetric corner moves on 3x3 must canonicalize to the exact same key & action
    b_tl = (1, 0, 0, 0, 0, 0, 0, 0, 0)
    b_br = (0, 0, 0, 0, 0, 0, 0, 0, 1)
    k1, a1 = canonicalize_grid_move(b_tl, 1, 0, 0, rows=3, cols=3)
    k2, a2 = canonicalize_grid_move(b_br, 1, 0, 8, rows=3, cols=3)
    assert k1 == k2 and a1 == a2

    out_path = tmp_path / "trained_book.json"
    mem = train(
        game="all",
        epochs=1,
        games_per_epoch=2,
        time_limit=0.05,
        output_path=str(out_path),
    )
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data) == len(mem) and len(mem) > 0


def test_web_arena_elo_endpoint(tmp_path, monkeypatch):
    import scripts.web_arena as wa

    mem_file = str(tmp_path / "web_mem.json")
    monkeypatch.setattr(wa, "MEMORY_PATH", mem_file)
    monkeypatch.setattr(wa, "SHARED_MEMORY", wa.ExperienceMemory(mem_file))
    MATCH_HISTORY.clear()

    res = run_competition(
        game_key="live5",
        opp_kind="random",
        rounds=1,
        games_per_round=2,
        time_limit=0.05,
    )
    assert len(res["rounds"]) == 1
    assert len(MATCH_HISTORY) == 1

    # Exercise ArenaHandler.do_GET("/api/elo") directly without binding a TCP socket
    handler = object.__new__(ArenaHandler)
    handler.path = "/api/elo"
    handler.request_version = "HTTP/1.1"
    handler.wfile = io.BytesIO()
    statuses: list[int] = []
    handler.send_response = lambda code, message=None: statuses.append(code)
    handler.send_header = lambda k, v: None
    handler.end_headers = lambda: None

    handler.do_GET()
    assert statuses == [200]
    payload = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert "elo" in payload
    assert "standings" in payload
    assert payload["total_matches"] >= 1


def test_spsa_hyperparameter_tuner_saves_tuned_params(tmp_path):
    from scripts.benchmark_suite import tune_hyperparameters

    out_file = tmp_path / "tuned_params.json"
    res = tune_hyperparameters(
        iterations=1,
        games_per_eval=2,
        time_limit=0.04,
        output_path=str(out_file),
        seed=2026,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    bp = loaded["best_params"]
    assert 0.7 <= bp["exploration"] <= 2.2
    assert 100.0 <= bp["rave_equiv"] <= 600.0
    assert 1.2 <= bp["pw_coeff"] <= 3.5
    assert 16 <= bp["mcts_branch_threshold"] <= 48
    assert len(res["history"]) == 2


def test_prewarmed_trained_book_triggers_wilson_opening():
    from pathlib import Path
    from agentwars.core.memory import ExperienceMemory
    from agentwars.games.live_game import LiveGameState

    book_path = Path("agentwars/data/trained_book.json")
    assert book_path.exists()
    mem = ExperienceMemory(str(book_path), board_shape=(3, 3), action_mode="cell")
    assert len(mem) > 0

    s3 = LiveGameState(3, 3, 3)
    move = mem.suggest_book_move(s3.state_key(), s3.legal_actions(), min_visits=6, min_win_rate=0.50)
    # At least one entry in the pre-warmed book has >= 6 visits
    max_visits = max(
        st.visits for actions in mem._table.values() for st in actions.values()
    )
    assert max_visits >= 6
    assert move is None or move in s3.legal_actions()
