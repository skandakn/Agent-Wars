"""Virtual round-robin league with Elo ratings, p95/p99 latency, and mistake learning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import play_match
from agentwars.core.base import BaseAgent
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState


def make_factory(game: str):
    if game == "live":
        return lambda: LiveGameState(rows=3, cols=3, win_k=3)
    if game == "live5":
        return lambda: LiveGameState(rows=5, cols=5, win_k=4)
    if game == "gomoku9":
        return lambda: LiveGameState(rows=9, cols=9, win_k=5)
    if game == "live6":
        return lambda: LiveGameState(rows=6, cols=6, win_k=4)
    if game == "connect4":
        return lambda: ConnectKState(rows=6, cols=7, win_k=4)
    if game == "connect7":
        return lambda: ConnectKState(rows=7, cols=9, win_k=5)
    if game == "othello":
        return lambda: OthelloState(size=6)
    if game == "breakthrough":
        return lambda: BreakthroughState(6, 6)
    if game == "dotsboxes":
        return lambda: DotsAndBoxesState(3, 3)
    if game == "mancala":
        return lambda: MancalaState()
    if game == "nim":
        return lambda: NimState((3, 5, 7))
    raise ValueError(f"Unknown game: {game}")


def update_elo(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    """Update Elo ratings for players A and B given A's score (1.0, 0.5, or 0.0)."""
    expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    delta = k * (score_a - expected_a)
    return ra + delta, rb - delta


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def run_league(
    game: str = "live5",
    rounds: int = 3,
    games_per_pair: int = 6,
    time_limit: float = 0.12,
    memory_path: str = "data/live_memory.json",
) -> dict[str, Any]:
    factory = make_factory(game)
    mem = ExperienceMemory(memory_path)
    champion = AlphaBetaAgent(name="ChampionAB", max_depth=10, memory=mem)

    bots: list[BaseAgent] = [
        champion,
        AlphaBetaAgent(name="SparringAB-6", max_depth=6),
        MCTSAgent(name="MCTS-Bot", seed=17),
        GreedyHeuristicAgent(name="Greedy-Bot"),
        RandomAgent(name="Random-Bot", seed=99),
    ]

    elo: dict[str, float] = {b.name: 1200.0 for b in bots}
    final_standings: list[dict[str, Any]] = []

    for rnd in range(1, rounds + 1):
        points = {b.name: 0 for b in bots}
        wins = {b.name: 0 for b in bots}
        draws = {b.name: 0 for b in bots}
        losses = {b.name: 0 for b in bots}
        latencies: dict[str, list[float]] = {b.name: [] for b in bots}

        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                a, b = bots[i], bots[j]
                learn = a is champion or b is champion
                for g in range(games_per_pair):
                    a_is_p1 = (g % 2) == 0
                    p1, p2 = (a, b) if a_is_p1 else (b, a)
                    winner, t1, t2 = play_match(
                        factory, p1, p2, time_limit=time_limit, learn=learn
                    )
                    latencies[p1.name].extend(t1)
                    latencies[p2.name].extend(t2)

                    if winner == 1:
                        wins[p1.name] += 1
                        losses[p2.name] += 1
                        points[p1.name] += 3
                        score_p1 = 1.0
                    elif winner == -1:
                        wins[p2.name] += 1
                        losses[p1.name] += 1
                        points[p2.name] += 3
                        score_p1 = 0.0
                    else:
                        draws[p1.name] += 1
                        draws[p2.name] += 1
                        points[p1.name] += 1
                        points[p2.name] += 1
                        score_p1 = 0.5

                    elo[p1.name], elo[p2.name] = update_elo(
                        elo[p1.name], elo[p2.name], score_p1
                    )

        mem.prune_memory(max_entries=50_000)
        mem.save(memory_path)

        print(f"\n=== Virtual League Round {rnd}/{rounds} ({game}, memory_states={len(mem)}) ===")
        ordered_bots = sorted(
            bots,
            key=lambda b: (elo[b.name], points[b.name], wins[b.name]),
            reverse=True,
        )
        final_standings = []
        for rank, b in enumerate(ordered_bots, 1):
            times = latencies[b.name]
            avg_ms = sum(times) / max(1, len(times))
            p95_ms = _percentile(times, 0.95)
            p99_ms = _percentile(times, 0.99)
            row = {
                "rank": rank,
                "name": b.name,
                "elo": round(elo[b.name], 1),
                "points": points[b.name],
                "wins": wins[b.name],
                "draws": draws[b.name],
                "losses": losses[b.name],
                "avg_ms": round(avg_ms, 2),
                "p95_ms": round(p95_ms, 2),
                "p99_ms": round(p99_ms, 2),
            }
            final_standings.append(row)
            print(
                f"#{rank} {b.name:14s} | Elo:{row['elo']:6.1f} | Pts:{row['points']:3d} | "
                f"W:{row['wins']:2d} D:{row['draws']:2d} L:{row['losses']:2d} | "
                f"avg={row['avg_ms']:6.2f}ms p95={row['p95_ms']:6.2f}ms p99={row['p99_ms']:6.2f}ms"
            )

    return {
        "game": game,
        "rounds": rounds,
        "elo": {k: round(v, 1) for k, v in elo.items()},
        "standings": final_standings,
        "memory_states": len(mem),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run virtual bot league with Elo & mistake learning")
    parser.add_argument(
        "--game",
        default="live5",
        choices=["live", "live5", "live6", "gomoku9", "connect4", "connect7", "othello", "breakthrough", "dotsboxes", "mancala", "nim"],
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--time-limit", type=float, default=0.12)
    parser.add_argument("--memory", default="data/live_memory.json")
    args = parser.parse_args()
    run_league(
        game=args.game,
        rounds=args.rounds,
        games_per_pair=args.games,
        time_limit=args.time_limit,
        memory_path=args.memory,
    )
