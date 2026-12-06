"""50-Opponent Adversarial Gauntlet with Elo, p95/p99 latency, and full-suite gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import play_match
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.opponents import build_50_opponents, build_elite_50_opponents
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState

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


def _update_elo(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    delta = k * (score_a - expected_a)
    return ra + delta, rb - delta


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def run_gauntlet(
    game: str = "connect4",
    rounds: int = 2,
    games_per_bot: int = 2,
    time_limit: float = 0.08,
    memory_path: str = "data/live_memory.json",
    max_opponents: int = 50,
    elite: bool = False,
) -> dict[str, float]:
    factory = make_factory(game)
    mem = ExperienceMemory(memory_path)
    champion = HybridPortfolioAgent(name="HybridChampion", max_depth=16, memory=mem)
    pool = build_elite_50_opponents() if elite else build_50_opponents()
    opponents = pool[:max_opponents]
    tier = "ELITE-50" if elite else f"{len(opponents)}-BOT"

    champ_elo = 1200.0
    opp_elos = {opp.name: 1200.0 for opp in opponents}
    last_wr = 0.0
    p95_ms = 0.0
    p99_ms = 0.0
    max_lat = 0.0

    for rnd in range(1, rounds + 1):
        tot_w = tot_d = tot_l = 0
        champ_latencies: list[float] = []
        tough_bots: list[str] = []

        for opp in opponents:
            w = d = l = 0
            for g in range(games_per_bot):
                champ_is_p1 = (g % 2) == 0
                p1, p2 = (champion, opp) if champ_is_p1 else (opp, champion)
                winner, t1, t2 = play_match(
                    factory, p1, p2, time_limit=time_limit, learn=True
                )
                champ_latencies.extend(t1 if champ_is_p1 else t2)
                if (winner == 1 and champ_is_p1) or (winner == -1 and not champ_is_p1):
                    w += 1
                    score_c = 1.0
                elif winner == 0 or winner is None:
                    d += 1
                    score_c = 0.5
                else:
                    l += 1
                    score_c = 0.0
                champ_elo, opp_elos[opp.name] = _update_elo(
                    champ_elo, opp_elos[opp.name], score_c
                )

            tot_w += w
            tot_d += d
            tot_l += l
            if l > w:
                tough_bots.append(f"{opp.name}({w}-{d}-{l})")

        mem.prune_memory(max_entries=50_000)
        mem.save(memory_path)

        total_games = tot_w + tot_d + tot_l
        last_wr = (tot_w + 0.5 * tot_d) / max(1, total_games)
        mean_ms = sum(champ_latencies) / max(1, len(champ_latencies))
        p95_ms = _percentile(champ_latencies, 0.95)
        p99_ms = _percentile(champ_latencies, 0.99)
        max_lat = max(champ_latencies) if champ_latencies else 0.0
        print(
            f"{tier} Round {rnd}/{rounds} [{game}, {total_games} games]: "
            f"W={tot_w} D={tot_d} L={tot_l} | WinRate={last_wr:.1%} | Elo={champ_elo:.1f} | "
            f"avg={mean_ms:.2f}ms p95={p95_ms:.2f}ms p99={p99_ms:.2f}ms max={max_lat:.2f}ms | "
            f"mem_states={len(mem)}"
        )
        if tough_bots:
            print(f"  Losses against: {', '.join(tough_bots[:8])}")

    return {
        "win_rate": last_wr,
        "elo": round(champ_elo, 1),
        "p95_ms": round(p95_ms, 2),
        "p99_ms": round(p99_ms, 2),
        "max_ms": round(max_lat, 2),
        "compliant_3_55s": float(max_lat < 3550.0),
        "learned_states": float(len(mem)),
    }


def run_full_suite(
    games: tuple[str, ...] = ("live5", "connect4", "othello", "breakthrough"),
    rounds: int = 1,
    games_per_bot: int = 2,
    time_limit: float = 0.06,
    memory_path: str = "data/live_memory.json",
    max_opponents: int = 50,
) -> dict[str, Any]:
    """Benchmark HybridPortfolioAgent across multiple games against the opponent pool."""
    per_game: dict[str, dict[str, float]] = {}
    for g in games:
        per_game[g] = run_gauntlet(
            game=g,
            rounds=rounds,
            games_per_bot=games_per_bot,
            time_limit=time_limit,
            memory_path=memory_path,
            max_opponents=max_opponents,
        )

    avg_wr = sum(v["win_rate"] for v in per_game.values()) / max(1, len(per_game))
    avg_elo = sum(v["elo"] for v in per_game.values()) / max(1, len(per_game))
    max_ms = max((v["max_ms"] for v in per_game.values()), default=0.0)
    return {
        "games": per_game,
        "avg_win_rate": round(avg_wr, 4),
        "avg_elo": round(avg_elo, 1),
        "max_ms": round(max_ms, 2),
        "compliant_3_55s": max_ms < 3550.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="50-Opponent Adversarial Gauntlet")
    parser.add_argument(
        "--game",
        default="connect4",
        choices=list(ALL_GAMES) + ["all"],
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--games-per-bot", type=int, default=2)
    parser.add_argument("--time-limit", type=float, default=0.08)
    parser.add_argument("--memory", default="data/live_memory.json")
    parser.add_argument("--max-opponents", type=int, default=50)
    parser.add_argument("--elite", action="store_true", help="Use 50 Elite opponents")
    parser.add_argument("--full-suite", action="store_true", help="Run across live5, connect4, othello, breakthrough")
    args = parser.parse_args()
    if args.full_suite:
        run_full_suite(
            rounds=args.rounds,
            games_per_bot=args.games_per_bot,
            time_limit=args.time_limit,
            memory_path=args.memory,
            max_opponents=args.max_opponents,
        )
    else:
        targets = ALL_GAMES if args.game == "all" else (args.game,)
        for g in targets:
            run_gauntlet(
                game=g,
                rounds=args.rounds,
                games_per_bot=args.games_per_bot,
                time_limit=args.time_limit,
                memory_path=args.memory,
                max_opponents=args.max_opponents,
                elite=args.elite,
            )
