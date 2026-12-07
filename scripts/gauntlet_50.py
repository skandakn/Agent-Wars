"""50-Opponent Adversarial Gauntlet & 9-Game Championship Gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.base import BaseAgent
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.core.opponents import build_50_opponents, build_elite_50_opponents
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState
from scripts.virtual_league import percentile, update_elo

ALL_9_GAMES: tuple[str, ...] = (
    "live3",
    "live5",
    "connect4",
    "connect7",
    "othello",
    "breakthrough",
    "dotsboxes",
    "mancala",
    "nim",
)
FULL_SUITE_GAMES: tuple[str, ...] = (
    "live5",
    "connect4",
    "othello",
    "breakthrough",
)
TIMEOUT_LIMIT_MS = 3550.0

ALL_GAMES = (
    "live3",
    "live5",
    "gomoku9",
    "connect4",
    "connect7",
    "othello",
    "breakthrough",
    "dotsboxes",
    "mancala",
    "nim",
)


def make_factory(game: str):
    factories = {
        "live3": lambda: LiveGameState(3, 3, 3),
        "live5": lambda: LiveGameState(5, 5, 4),
        "gomoku9": lambda: LiveGameState(9, 9, 5),
        "connect4": lambda: ConnectKState(6, 7, 4),
        "connect7": lambda: ConnectKState(7, 9, 5),
        "othello": lambda: OthelloState(6),
        "breakthrough": lambda: BreakthroughState(6, 6),
        "dotsboxes": lambda: DotsAndBoxesState(3, 3),
        "mancala": lambda: MancalaState(),
        "nim": lambda: NimState((3, 5, 7)),
    }
    if game not in factories:
        raise ValueError(f"Unknown game: {game}")
    return factories[game]


def _make_champion(agent_kind: str, memory: ExperienceMemory) -> BaseAgent:
    if agent_kind == "hybrid":
        return HybridPortfolioAgent(name="HybridChampion", max_depth=16, memory=memory)
    if agent_kind == "alphabeta":
        return AlphaBetaAgent(name="AlphaBetaChampion", max_depth=12, memory=memory)
    raise ValueError(f"Unknown agent_kind: {agent_kind!r}")


def run_gauntlet(
    game: str = "connect4",
    rounds: int = 2,
    games_per_bot: int = 2,
    time_limit: float = 0.08,
    memory_path: str = "data/live_memory.json",
    agent_kind: str = "hybrid",
    opponents: Sequence[BaseAgent] | None = None,
    elite: bool = False,
) -> dict[str, Any]:
    factory = make_factory(game)
    mem = ExperienceMemory(memory_path)
    champion = _make_champion(agent_kind, mem)
    if opponents is not None:
        opp_pool = list(opponents)
    elif elite:
        opp_pool = build_elite_50_opponents()
    else:
        opp_pool = build_50_opponents()
    tier = "ELITE-50" if elite else f"{len(opp_pool)}-BOT"

    last_wr = 0.0
    elo = 1200.0
    all_avg_latencies: list[float] = []
    max_lat = 0.0

    for rnd in range(1, rounds + 1):
        tot_w = tot_d = tot_l = 0
        avg_latencies: list[float] = []
        round_max_lat = 0.0
        tough_bots: list[str] = []

        for opp in opp_pool:
            st = run_arena(
                factory,
                champion,
                opp,
                num_games=games_per_bot,
                time_limit=time_limit,
                learn=True,
            )
            tot_w += st.p1_wins
            tot_d += st.draws
            tot_l += st.p2_wins
            avg_latencies.append(st.p1_avg_ms)
            all_avg_latencies.append(st.p1_avg_ms)
            round_max_lat = max(round_max_lat, st.p1_max_ms)
            max_lat = max(max_lat, st.p1_max_ms)
            elo, _ = update_elo(elo, 1200.0, st.p1_win_rate, k_factor=16.0)
            if st.p2_wins > st.p1_wins:
                tough_bots.append(f"{opp.name}({st.p1_wins}-{st.draws}-{st.p2_wins})")

        mem.prune_memory(max_entries=50_000)
        mem.save(memory_path)

        total_games = tot_w + tot_d + tot_l
        last_wr = (tot_w + 0.5 * tot_d) / max(1, total_games)
        mean_ms = sum(avg_latencies) / max(1, len(avg_latencies))
        print(
            f"{tier} Round {rnd}/{rounds} [{game} | {champion.name}, {total_games} games]: "
            f"W={tot_w} D={tot_d} L={tot_l} | WinRate={last_wr:.1%} | Elo={elo:.1f} | "
            f"avg={mean_ms:.2f}ms max={round_max_lat:.2f}ms | mem_states={len(mem)}"
        )
        if tough_bots:
            print(f"  Losses against: {', '.join(tough_bots[:8])}")

    p95_ms = percentile(all_avg_latencies, 95.0)
    p99_ms = percentile(all_avg_latencies, 99.0)
    return {
        "game": game,
        "agent": champion.name,
        "win_rate": last_wr,
        "elo": round(elo, 1),
        "p95_ms": round(p95_ms, 2),
        "p99_ms": round(p99_ms, 2),
        "max_ms": round(max_lat, 2),
        "zero_timeout_compliant": max_lat < TIMEOUT_LIMIT_MS,
        "learned_states": float(len(mem)),
    }


def run_championship_gate(
    games: Sequence[str] = ALL_9_GAMES,
    rounds: int = 1,
    games_per_bot: int = 1,
    time_limit: float = 0.05,
    memory_dir: str | Path = "data/gauntlet",
    opponent_limit: int | None = None,
) -> dict[str, Any]:
    """Score HybridPortfolioAgent vs AlphaBetaAgent across game adapters against 50 opponents."""
    opps = build_50_opponents()
    if opponent_limit is not None:
        opps = opps[:opponent_limit]

    base_dir = Path(memory_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {"hybrid": {}, "alphabeta": {}}

    for kind in ("hybrid", "alphabeta"):
        for g in games:
            mem_file = str(base_dir / f"{kind}_{g}.json")
            results[kind][g] = run_gauntlet(
                game=g,
                rounds=rounds,
                games_per_bot=games_per_bot,
                time_limit=time_limit,
                memory_path=mem_file,
                agent_kind=kind,
                opponents=opps,
            )

    summary = {}
    for kind in ("hybrid", "alphabeta"):
        rows = list(results[kind].values())
        summary[kind] = {
            "avg_win_rate": round(sum(r["win_rate"] for r in rows) / max(1, len(rows)), 4),
            "avg_elo": round(sum(r["elo"] for r in rows) / max(1, len(rows)), 1),
            "max_p95_ms": max((r["p95_ms"] for r in rows), default=0.0),
            "max_p99_ms": max((r["p99_ms"] for r in rows), default=0.0),
            "max_ms": max((r["max_ms"] for r in rows), default=0.0),
            "zero_timeout_compliant": all(r["zero_timeout_compliant"] for r in rows),
        }
    return {"games": list(games), "results": results, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="50-Opponent Adversarial Gauntlet")
    parser.add_argument(
        "--game",
        default="connect4",
        choices=[*ALL_9_GAMES, "all"],
    )
    parser.add_argument("--agent", default="hybrid", choices=["hybrid", "alphabeta", "both"])
    parser.add_argument(
        "--full-suite",
        action="store_true",
        help="Benchmark HybridPortfolioAgent vs AlphaBetaAgent across live5, connect4, othello, breakthrough",
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--games-per-bot", type=int, default=2)
    parser.add_argument("--time-limit", type=float, default=0.08)
    parser.add_argument("--memory", default="data/live_memory.json")
    parser.add_argument("--elite", action="store_true", help="Use 50 Elite opponents")
    args = parser.parse_args()
    if args.full_suite:
        gate = run_championship_gate(
            games=FULL_SUITE_GAMES,
            rounds=args.rounds,
            games_per_bot=args.games_per_bot,
            time_limit=args.time_limit,
        )
        print("Full-Suite Gate Summary:", gate["summary"])
    elif args.game == "all" or args.agent == "both":
        selected_games = ALL_9_GAMES if args.game == "all" else (args.game,)
        gate = run_championship_gate(
            games=selected_games,
            rounds=args.rounds,
            games_per_bot=args.games_per_bot,
            time_limit=args.time_limit,
        )
        print("Championship Gate Summary:", gate["summary"])
    else:
        run_gauntlet(
            game=args.game,
            rounds=args.rounds,
            games_per_bot=args.games_per_bot,
            time_limit=args.time_limit,
            memory_path=args.memory,
            agent_kind=args.agent,
            elite=args.elite,
        )
