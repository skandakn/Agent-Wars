"""Live AgentWars 2026 competition runner & SDK integration entry point.

Reads credentials strictly from environment variables or a gitignored `.env`
file (never hardcoded). Run `--dry-run` to validate the full runner pipeline
locally before wiring the official SDK callback.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

# Ensure repo root is importable when invoked as `python scripts/run_live.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.baselines import GreedyHeuristicAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState
from agentwars.sdk_adapter import CompetitionRunner

TRAINED_BOOK_PATH = REPO_ROOT / "agentwars" / "data" / "trained_book.json"


def load_env_file(env_path: Optional[Path] = None) -> dict[str, str]:
    """Load key=value pairs from `.env` into os.environ without overwriting set vars."""
    path = env_path or (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def configure_logging(log_file: Optional[Path] = None) -> logging.Logger:
    """Configure console + file structured logging for live match diagnostics."""
    log_target = log_file or (REPO_ROOT / "logs" / "live_agent.log")
    log_target.parent.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_target, encoding="utf-8"),
        ],
        force=True,
    )
    return logging.getLogger("agentwars.live")


def get_required_config() -> tuple[str, str, float]:
    """Read token, server URL, and turn time budget from environment."""
    load_env_file()
    token = os.environ.get("AGENTWARS_API_TOKEN", "").strip()
    server_url = os.environ.get("AGENTWARS_SERVER_URL", "").strip()
    try:
        time_limit = float(os.environ.get("AGENTWARS_TIME_LIMIT", "3.4"))
    except ValueError as exc:
        raise RuntimeError("AGENTWARS_TIME_LIMIT must be a number between 0.05 and 4.5") from exc

    if not token or token == "your_team_api_token_here":
        raise RuntimeError(
            "AGENTWARS_API_TOKEN is not set. Put it in a gitignored `.env` file "
            "or export it in your shell."
        )
    if not math.isfinite(time_limit) or not 0.05 <= time_limit <= 4.5:
        raise RuntimeError("AGENTWARS_TIME_LIMIT must be a finite number between 0.05 and 4.5")
    return token, server_url, time_limit


def default_parse_state(raw_state: Any) -> ConnectKState:
    """Placeholder parser until Member 2 pushes `agentwars.games.live_game.parse_raw_state`."""
    try:
        from agentwars.games.live_game import parse_raw_state  # type: ignore

        return parse_raw_state(raw_state)
    except ImportError:
        return ConnectKState(
            rows=raw_state.get("rows", 6),
            cols=raw_state.get("cols", 7),
            win_k=raw_state.get("win_k", 4),
            board=tuple(raw_state["board"]),
            heights=tuple(raw_state["heights"]),
            player=raw_state.get("player", 1),
        )


def build_runner(
    time_limit: float = 3.4,
    memory_path: Optional[str] = None,
    book_path: Optional[str | Path] = None,
    match_log_dir: Optional[str | Path] = None,
) -> CompetitionRunner:
    """Construct the competition runner backed by ExperienceMemory + HybridPortfolioAgent."""
    mem_file = memory_path or str(REPO_ROOT / "data" / "live_memory.json")
    curated_book = Path(book_path) if book_path is not None else TRAINED_BOOK_PATH
    log_dir = match_log_dir if match_log_dir is not None else (REPO_ROOT / "data" / "match_logs")

    runner = CompetitionRunner(
        parser=default_parse_state,
        memory_path=mem_file,
        time_limit=time_limit,
        match_log_dir=log_dir,
    )
    if not os.path.exists(mem_file) and curated_book.exists():
        runner.memory.load(str(curated_book))
        logging.getLogger("agentwars.live").info(
            "Loaded curated opening book | path=%s | entries=%d",
            curated_book,
            len(runner.memory),
        )
    runner.agent = HybridPortfolioAgent(
        name="LiveHybridChampion", max_depth=12, memory=runner.memory
    )
    return runner


def run_dry_run(time_limit: float = 0.25) -> Any:
    """Smoke-test the full match lifecycle locally without needing the live server."""
    log = configure_logging()
    runner = build_runner(time_limit=time_limit)
    try:
        runner.reset_match(my_player=1)
        sample_state = {"rows": 3, "cols": 3, "win_k": 3, "board": [0] * 9, "player": 1}
        valid = [0, 1, 2, 3, 4, 5, 6]
        move = runner.play(sample_state, valid)
        runner.finish_match(winner=1)
        log.info("Dry-run succeeded | chosen_move=%r", move)
        return move
    finally:
        runner.close()


def run_mock_server(
    time_limit: float = 0.25,
    memory_path: Optional[str] = None,
    match_log_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Multi-turn local mock-server smoke test against GreedyHeuristicAgent."""
    log = configure_logging()
    runner = build_runner(
        time_limit=time_limit,
        memory_path=memory_path,
        match_log_dir=match_log_dir,
    )
    opp = GreedyHeuristicAgent(name="MockServerOpponent")
    state = LiveGameState(rows=5, cols=5, win_k=4)
    turns = 0
    try:
        runner.reset_match(my_player=1)
        while not state.is_terminal():
            if state.current_player() == 1:
                raw_state = {
                    "rows": state.rows,
                    "cols": state.cols,
                    "win_k": state.win_k,
                    "board": list(state.board),
                    "player": 1,
                    "moves_played": state.moves_played,
                    "last_move": state.last_move,
                    "consecutive_passes": state.consecutive_passes,
                }
                action = runner.play(raw_state, valid_actions=state.legal_actions())
            else:
                action = opp.choose_action(state, time_limit=time_limit)
            state = state.apply_action(action)
            turns += 1

        winner = state.winner()
        runner.finish_match(winner=winner)
        log.info(
            "Mock-server match complete | winner=%s | turns=%d | log=%s",
            winner,
            turns,
            runner.last_match_log_path,
        )
        return {
            "winner": winner,
            "turns": turns,
            "match_log": str(runner.last_match_log_path)
            if runner.last_match_log_path is not None
            else None,
        }
    finally:
        runner.close()


def run_smoke_all_formats(
    time_limit: float = 0.25,
    memory_path: Optional[str] = None,
    match_log_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Verify CompetitionRunner.play() across 1D, 2D, tuple, dict, and algebraic formats."""
    log = configure_logging()
    runner = build_runner(
        time_limit=time_limit,
        memory_path=memory_path,
        match_log_dir=match_log_dir,
    )
    results: dict[str, Any] = {}
    try:
        runner.reset_match(my_player=1)
        # Winning move is row 0, col 2 (index 2, "c1")
        raw_1d = {"cells": [1, 1, 0, -1, -1, 0, 0, 0, 0], "height": 3, "width": 3, "turn": 1, "k": 3}
        raw_2d = {"grid": [[1, 1, 0], [-1, -1, 0], [0, 0, 0]], "active_player": "P1", "win_length": 3}

        results["1d_int"] = runner.play(raw_1d, valid_actions=[8, 5, 2])
        results["2d_int"] = runner.play(raw_2d, valid_actions=[7, 6, 2])
        results["tuple"] = runner.play(raw_2d, valid_actions=[(2, 2), (1, 2), (0, 2)])
        results["dict"] = runner.play(
            raw_2d,
            valid_actions=[{"row": 2, "col": 2}, {"row": 1, "col": 2}, {"row": 0, "col": 2}],
        )
        results["algebraic"] = runner.play(raw_2d, valid_actions=["c3", "c2", "c1"])

        assert results["1d_int"] == 2
        assert results["2d_int"] == 2
        assert results["tuple"] == (0, 2)
        assert results["dict"] == {"row": 0, "col": 2}
        assert results["algebraic"] == "c1"
        log.info("All-formats smoke passed | results=%r", results)
        return results
    finally:
        runner.close()


def run_live() -> None:
    """Connect to the official AgentWars SDK and play live matches."""
    log = configure_logging()
    token, server_url, time_limit = get_required_config()
    runner = build_runner(time_limit=time_limit)
    log.info(
        "Live runner initialized | server_url_configured=%s | time_limit=%.2fs",
        bool(server_url),
        time_limit,
    )

    # TODO(member-1): Wire the official AgentWars SDK client once released at 9:00 AM:
    # Example pattern:
    #   client = AgentWarsClient(token=token, server_url=server_url)
    #   client.on_match_start(lambda info: runner.reset_match(my_player=info["player"]))
    #   client.on_turn(lambda state, valid_actions: runner.play(state, valid_actions))
    #   client.on_match_end(lambda result: runner.finish_match(winner=result["winner"]))
    #   client.run()
    runner.close()
    raise NotImplementedError(
        "Official AgentWars SDK transport not yet wired. Paste the SDK docs/package "
        "into `scripts/run_live.py` or run `python scripts/run_live.py --dry-run`."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AgentWars 2026 live SDK runner")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a local match lifecycle check without connecting to the live server",
    )
    parser.add_argument(
        "--mock-server",
        action="store_true",
        help="Run a full multi-turn local mock-server match and verify JSONL logging",
    )
    parser.add_argument(
        "--smoke-all-formats",
        action="store_true",
        help="Smoke-test 1D, 2D, (row,col) tuple, dict, and algebraic action formats",
    )
    args = parser.parse_args()
    if args.dry_run:
        run_dry_run()
    elif args.mock_server:
        run_mock_server()
    elif args.smoke_all_formats:
        run_smoke_all_formats()
    else:
        run_live()


if __name__ == "__main__":
    main()
