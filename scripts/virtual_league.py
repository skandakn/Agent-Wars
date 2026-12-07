"""Elo Gauntlet & Multi-Bracket Virtual League for AgentWars 2026."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import play_match, run_arena
from agentwars.core.base import BaseAgent, GameState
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


def expected_score(rating_a: float, rating_b: float) -> float:
    """Standard Elo expected score for player A against player B."""
    return 1.0 / (1.0 + math.pow(10.0, (rating_b - rating_a) / 400.0))


def update_elo(
    rating_a: float,
    rating_b: float,
    score_a: float,
    k_factor: float = 32.0,
) -> tuple[float, float]:
    """Return updated (rating_a, rating_b) after a game with outcome score_a in {0, 0.5, 1}."""
    exp_a = expected_score(rating_a, rating_b)
    exp_b = 1.0 - exp_a
    score_b = 1.0 - score_a
    new_a = rating_a + k_factor * (score_a - exp_a)
    new_b = rating_b + k_factor * (score_b - exp_b)
    return new_a, new_b


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for a list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


@dataclass
class LeagueEntry:
    name: str
    elo: float = 1200.0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def avg_ms(self) -> float:
        return sum(self.latencies_ms) / max(1, len(self.latencies_ms))

    @property
    def p95_ms(self) -> float:
        return percentile(self.latencies_ms, 95.0)

    @property
    def p99_ms(self) -> float:
        return percentile(self.latencies_ms, 99.0)

    @property
    def max_ms(self) -> float:
        return max(self.latencies_ms) if self.latencies_ms else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "elo": round(self.elo, 1),
            "games": self.games,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "avg_ms": round(self.avg_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "p99_ms": round(self.p99_ms, 2),
            "max_ms": round(self.max_ms, 2),
        }


def default_league_agents(book_path: Path | None = None) -> list[BaseAgent]:
    book = book_path or (REPO_ROOT / "agentwars" / "data" / "trained_book.json")
    mem = ExperienceMemory(str(book) if book.exists() else None, board_shape=(5, 5), action_mode="cell")
    return [
        AlphaBetaAgent(name="AlphaBeta-Book", max_depth=6, memory=mem),
        AlphaBetaAgent(name="AlphaBeta-Raw", max_depth=6),
        MCTSAgent(name="MCTS", seed=7),
        GreedyHeuristicAgent(name="Greedy"),
        RandomAgent(name="Random", seed=42),
    ]


def run_virtual_league(
    games_per_pair: int = 2,
    time_limit: float = 0.08,
    agents: list[BaseAgent] | None = None,
    brackets: list[tuple[str, Callable[[], GameState]]] | None = None,
) -> dict[str, Any]:
    """Run Elo gauntlet across 5x5 and 6x6 LiveGameState brackets."""
    roster = agents if agents is not None else default_league_agents()
    bracket_list = brackets or [
        ("LiveGrid-5x5-k4", lambda: LiveGameState(rows=5, cols=5, win_k=4)),
        ("LiveGrid-6x6-k4", lambda: LiveGameState(rows=6, cols=6, win_k=4)),
    ]

    standings: dict[str, LeagueEntry] = {ag.name: LeagueEntry(name=ag.name) for ag in roster}
    match_records: list[dict[str, Any]] = []

    for bracket_name, state_fn in bracket_list:
        for i in range(len(roster)):
            for j in range(i + 1, len(roster)):
                a = roster[i]
                b = roster[j]
                for g in range(games_per_pair):
                    a_is_p1 = (g % 2) == 0
                    p1, p2 = (a, b) if a_is_p1 else (b, a)
                    winner, t1, t2 = play_match(
                        state_fn, p1, p2, time_limit=time_limit, learn=False
                    )
                    standings[p1.name].latencies_ms.extend(t1)
                    standings[p2.name].latencies_ms.extend(t2)

                    if winner == 1:
                        score_p1 = 1.0
                        standings[p1.name].wins += 1
                        standings[p2.name].losses += 1
                    elif winner == -1:
                        score_p1 = 0.0
                        standings[p1.name].losses += 1
                        standings[p2.name].wins += 1
                    else:
                        score_p1 = 0.5
                        standings[p1.name].draws += 1
                        standings[p2.name].draws += 1

                    new_r1, new_r2 = update_elo(
                        standings[p1.name].elo, standings[p2.name].elo, score_p1
                    )
                    standings[p1.name].elo = new_r1
                    standings[p2.name].elo = new_r2

                    match_records.append(
                        {
                            "bracket": bracket_name,
                            "p1": p1.name,
                            "p2": p2.name,
                            "winner": p1.name if winner == 1 else (p2.name if winner == -1 else "Draw"),
                            "p1_avg_ms": round(sum(t1) / max(1, len(t1)), 2),
                            "p2_avg_ms": round(sum(t2) / max(1, len(t2)), 2),
                        }
                    )

    leaderboard = sorted(
        (entry.to_dict() for entry in standings.values()),
        key=lambda row: row["elo"],
        reverse=True,
    )
    summary = {
        "top_agent": leaderboard[0]["name"] if leaderboard else None,
        "top_elo": leaderboard[0]["elo"] if leaderboard else 1200.0,
        "max_p95_ms": max((r["p95_ms"] for r in leaderboard), default=0.0),
        "max_p99_ms": max((r["p99_ms"] for r in leaderboard), default=0.0),
        "zero_timeout_compliant": all(r["max_ms"] < 3550.0 for r in leaderboard),
    }
    return {
        "brackets": [name for name, _ in bracket_list],
        "leaderboard": leaderboard,
        "matches": match_records,
        "summary": summary,
    }


def print_league_report(report: dict[str, Any]) -> None:
    print(f"=== Virtual League Gauntlet ({', '.join(report['brackets'])}) ===")
    for row in report["leaderboard"]:
        print(
            f"{row['name']:15s} | Elo={row['elo']:6.1f} | "
            f"W-D-L={row['wins']}-{row['draws']}-{row['losses']} | "
            f"avg={row['avg_ms']:6.2f}ms p95={row['p95_ms']:6.2f}ms "
            f"p99={row['p99_ms']:6.2f}ms max={row['max_ms']:6.2f}ms"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run virtual bot league with Elo & mistake learning")
    parser.add_argument(
        "--game",
        default="live5",
        choices=["live", "live5", "live6", "gomoku9", "connect4", "connect7", "othello", "breakthrough", "dotsboxes", "mancala", "nim"],
    )
    parser.add_argument("--elo", action="store_true", help="Run Elo gauntlet on 5x5 + 6x6 LiveGameState")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--time-limit", type=float, default=0.12)
    parser.add_argument("--memory", default="data/live_memory.json")
    args = parser.parse_args()
    if args.elo:
        report = run_virtual_league(games_per_pair=args.games, time_limit=args.time_limit)
        print_league_report(report)
    else:
        run_league(
            game=args.game,
            rounds=args.rounds,
            games_per_pair=args.games,
            time_limit=args.time_limit,
            memory_path=args.memory,
        )
