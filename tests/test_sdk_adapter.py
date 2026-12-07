"""Tests for CompetitionRunner SDK adapter and live runner scaffolding."""

from __future__ import annotations

import json
import logging
import time

import pytest

from agentwars.core.base import BaseAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.sdk_adapter import CompetitionRunner
from scripts.replay_losses import ingest_match_log
from scripts.run_live import (
    TRAINED_BOOK_PATH,
    build_runner,
    get_required_config,
    load_env_file,
    run_dry_run,
    run_mock_server,
)


def _parse_connect4(raw):
    return ConnectKState(
        rows=6,
        cols=7,
        win_k=4,
        board=tuple(raw["board"]),
        heights=tuple(raw["heights"]),
        player=raw["player"],
    )


def test_competition_runner_never_crashes_and_learns(tmp_path, caplog):
    mem_path = str(tmp_path / "live.json")
    runner = CompetitionRunner(
        parser=_parse_connect4, memory_path=mem_path, time_limit=0.2
    )
    try:
        with caplog.at_level(logging.INFO, logger="agentwars.sdk"):
            runner.reset_match(my_player=1)
            raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
            move = runner.play(raw_state, valid_actions=[0, 1, 2, 3, 4, 5, 6])
            assert move in [0, 1, 2, 3, 4, 5, 6]
            runner.finish_match(winner=1)

        assert any("elapsed_ms=" in rec.message for rec in caplog.records)

        # Bad parser should safely fall back to valid_actions[0] instead of crashing
        bad_runner = CompetitionRunner(
            parser=lambda _: 1 / 0, memory_path=mem_path, time_limit=0.2
        )
        try:
            assert bad_runner.play(raw_state, valid_actions=[3, 4]) == 3
        finally:
            bad_runner.close()
    finally:
        runner.close()


class _HangingAgent(BaseAgent):
    name = "HangingAgent"

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        time.sleep(1.5)
        return valid_actions[-1]


def test_competition_runner_hard_timeout_fallback(tmp_path):
    mem_path = str(tmp_path / "timeout.json")
    runner = CompetitionRunner(
        parser=_parse_connect4,
        agent=_HangingAgent(),
        memory_path=mem_path,
        time_limit=0.05,
        hard_timeout_slack=0.05,
    )
    try:
        raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
        t0 = time.perf_counter()
        move = runner.play(raw_state, valid_actions=[2, 5])
        elapsed = time.perf_counter() - t0
        assert move == 2
        assert elapsed < 0.5
    finally:
        runner.close()


def test_env_loading_and_dry_run(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'AGENTWARS_API_TOKEN="secret-test-token"\n'
        "AGENTWARS_SERVER_URL=https://mock.agentwars.local\n"
        "AGENTWARS_TIME_LIMIT=3.4\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("AGENTWARS_API_TOKEN", raising=False)
    monkeypatch.delenv("AGENTWARS_SERVER_URL", raising=False)
    monkeypatch.delenv("AGENTWARS_TIME_LIMIT", raising=False)

    loaded = load_env_file(env_file)
    assert loaded["AGENTWARS_API_TOKEN"] == "secret-test-token"

    token, url, limit = get_required_config()
    assert token == "secret-test-token"
    assert url == "https://mock.agentwars.local"
    assert limit == 3.4

    # Placeholder token must be rejected
    monkeypatch.setenv("AGENTWARS_API_TOKEN", "your_team_api_token_here")
    with pytest.raises(RuntimeError):
        get_required_config()

    move = run_dry_run(time_limit=0.1)
    assert move in [0, 1, 2, 3, 4, 5, 6]


def test_competition_runner_jsonl_logging_and_replay_compatibility(tmp_path):
    mem_path = str(tmp_path / "live.json")
    log_dir = tmp_path / "match_logs"
    runner = CompetitionRunner(
        parser=lambda raw: _parse_connect4(raw),
        memory_path=mem_path,
        time_limit=0.2,
        match_log_dir=log_dir,
    )
    try:
        runner.reset_match(my_player=1)
        raw_state = {
            "rows": 3,
            "cols": 3,
            "win_k": 3,
            "board": [0] * 9,
            "heights": [0, 0, 0, 0, 0, 0, 0],
            "player": 1,
        }
        # Use LiveGameState-compatible raw_state for replay_losses.py
        from agentwars.games.live_game import parse_raw_state

        runner.parser = parse_raw_state
        move = runner.play(raw_state, valid_actions=[0, 1, 2, 3, 4])
        assert move in [0, 1, 2, 3, 4]
        runner.finish_match(winner=-1)

        log_path = runner.last_match_log_path
        assert log_path is not None and log_path.exists()
        assert log_path.suffix == ".jsonl"

        record = json.loads(log_path.read_text(encoding="utf-8").strip())
        assert record["winner"] == -1
        assert len(record["turns"]) == 1
        turn = record["turns"][0]
        assert turn["raw_state"] == raw_state
        assert turn["valid_actions"] == [0, 1, 2, 3, 4]
        assert turn["action"] == move
        assert isinstance(turn["elapsed_ms"], float)
        assert turn["winner"] == -1

        # Verify scripts/replay_losses.py can ingest the generated JSONL directly
        replayed_mem = str(tmp_path / "replayed.json")
        assert ingest_match_log(log_path, memory_path=replayed_mem) == 1
    finally:
        runner.close()


class _RecordingBudgetAgent(BaseAgent):
    name = "RecordingBudgetAgent"

    def __init__(self) -> None:
        self.calls: list[float] = []

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        self.calls.append(time_limit)
        return valid_actions[0]


def test_adaptive_turn_budgeting(tmp_path):
    agent = _RecordingBudgetAgent()
    runner = CompetitionRunner(
        parser=_parse_connect4,
        agent=agent,
        memory_path=str(tmp_path / "mem.json"),
        time_limit=1.0,
        hard_timeout_slack=0.1,
        match_log_dir=tmp_path / "logs",
    )
    try:
        raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
        # Forced single move -> instant return without calling choose_action
        t0 = time.perf_counter()
        assert runner.play(raw_state, valid_actions=[3]) == 3
        assert (time.perf_counter() - t0) < 0.05
        assert agent.calls == []

        # 2 valid actions -> reduced budget (0.4 * 1.0 = 0.4s)
        runner.play(raw_state, valid_actions=[2, 4])
        assert agent.calls[-1] == pytest.approx(0.4)

        # >4 valid actions -> full budget (1.0s)
        runner.play(raw_state, valid_actions=[0, 1, 2, 3, 4, 5])
        assert agent.calls[-1] == pytest.approx(1.0)
    finally:
        runner.close()


def test_build_runner_loads_trained_book_and_mock_server(tmp_path):
    mem_path = str(tmp_path / "fresh_live.json")
    runner = build_runner(
        time_limit=0.15,
        memory_path=mem_path,
        match_log_dir=tmp_path / "logs",
    )
    try:
        if TRAINED_BOOK_PATH.exists():
            assert len(runner.memory) > 0
    finally:
        runner.close()

    summary = run_mock_server(
        time_limit=0.1,
        memory_path=str(tmp_path / "mock_mem.json"),
        match_log_dir=tmp_path / "mock_logs",
    )
    assert summary["turns"] > 0
    assert summary["match_log"] is not None


def test_auto_loss_replay_self_heals_under_50ms(tmp_path):
    from agentwars.games.live_game import LiveGameState, parse_raw_state

    mem_path = str(tmp_path / "self_heal.json")
    log_dir = tmp_path / "logs"
    runner = CompetitionRunner(
        parser=parse_raw_state,
        memory_path=mem_path,
        time_limit=0.15,
        match_log_dir=log_dir,
    )
    try:
        raw_state = {"rows": 3, "cols": 3, "win_k": 3, "board": [0] * 9, "player": 1}
        # Play 2 lost matches with the same opening move so it becomes a known mistake
        for _ in range(2):
            runner.reset_match(my_player=1)
            chosen = runner.play(raw_state, valid_actions=[0, 1, 2, 3, 4])
            t0 = time.perf_counter()
            runner.finish_match(winner=-1)
            heal_ms = (time.perf_counter() - t0) * 1000.0
            assert heal_ms < 50.0, f"Loss replay + save exceeded 50ms: {heal_ms:.2f}ms"

        # Next match must block the repeated losing move
        runner.reset_match(my_player=1)
        sk = LiveGameState(rows=3, cols=3, win_k=3).state_key()
        assert runner.memory.is_known_mistake(sk, chosen)
    finally:
        runner.close()


def test_overlapping_play_calls_under_cpu_load_no_deadlock(tmp_path):
    import threading

    runner = CompetitionRunner(
        parser=_parse_connect4,
        agent=_HangingAgent(),
        memory_path=str(tmp_path / "overlap.json"),
        time_limit=0.05,
        hard_timeout_slack=0.05,
        match_log_dir=tmp_path / "logs",
    )
    try:
        raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
        results: list[int] = []
        t1 = threading.Thread(
            target=lambda: results.append(runner.play(raw_state, valid_actions=[1, 2]))
        )
        t1.start()
        time.sleep(0.01)
        t0 = time.perf_counter()
        second = runner.play(raw_state, valid_actions=[4, 5])
        assert (time.perf_counter() - t0) < 0.05
        assert second == 4
        t1.join(timeout=1.0)
        assert results == [1]
    finally:
        runner.close()


class _TimeoutOnceAgent(BaseAgent):
    name = "TimeoutOnceAgent"

    def __init__(self) -> None:
        self.calls = 0

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.3)
        return valid_actions[-1]


def test_watchdog_recovery_after_hard_timeout(tmp_path):
    runner = CompetitionRunner(
        parser=_parse_connect4,
        agent=_TimeoutOnceAgent(),
        memory_path=str(tmp_path / "watchdog.json"),
        time_limit=0.05,
        hard_timeout_slack=0.03,
        match_log_dir=tmp_path / "logs",
    )
    raw_state = {"board": [0] * 42, "heights": [0] * 7, "player": 1}
    try:
        assert runner.play(raw_state, valid_actions=[1, 5]) == 1
        assert runner.play(raw_state, valid_actions=[2, 6]) == 2
        time.sleep(0.35)
        assert runner.play(raw_state, valid_actions=[3, 4]) == 4
    finally:
        runner.close()
