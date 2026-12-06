"""Championship benchmark suite and SPSA hyperparameter tuner across all games."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.metrics import SearchMetrics
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState


class MeasuredPortfolioAgent(HybridPortfolioAgent):
    """Collect per-decision engine metrics for benchmark output."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.search_samples: list[SearchMetrics] = []

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        action = super().choose_action(state, valid_actions, time_limit)
        self.search_samples.append(self.last_search)
        return action


def _clamp_params(params: dict[str, float]) -> dict[str, Any]:
    return {
        "exploration": round(min(2.2, max(0.7, params["exploration"])), 4),
        "rave_equiv": round(min(600.0, max(100.0, params["rave_equiv"])), 2),
        "pw_coeff": round(min(3.5, max(1.2, params["pw_coeff"])), 4),
        "mcts_branch_threshold": int(
            round(min(48.0, max(16.0, params["mcts_branch_threshold"])))
        ),
    }


def _evaluate_params(
    params: dict[str, Any], games_per_eval: int, time_limit: float
) -> float:
    mcts = MCTSAgent(
        name="TunedMCTS",
        exploration=params["exploration"],
        rave_equiv=params["rave_equiv"],
        pw_coeff=params["pw_coeff"],
        seed=17,
    )
    hybrid = HybridPortfolioAgent(
        name="TunedHybrid",
        max_depth=8,
        mcts_branch_threshold=params["mcts_branch_threshold"],
    )
    hybrid.mcts = MCTSAgent(
        name="TunedHybrid-MCTS",
        exploration=params["exploration"],
        rave_equiv=params["rave_equiv"],
        pw_coeff=params["pw_coeff"],
        memory=hybrid.memory,
        seed=17,
    )

    greedy = GreedyHeuristicAgent(name="Greedy")
    sparring = AlphaBetaAgent(name="SparringAB-6", max_depth=6)

    st_oth = run_arena(
        lambda: OthelloState(6), mcts, greedy, num_games=games_per_eval, time_limit=time_limit, learn=False
    )
    st_live = run_arena(
        lambda: LiveGameState(5, 5, 4), hybrid, sparring, num_games=games_per_eval, time_limit=time_limit, learn=False
    )
    avg_wr = 0.5 * (st_oth.p1_win_rate + st_live.p1_win_rate)
    latency_pen = 0.0002 * max(st_oth.p1_avg_ms, st_live.p1_avg_ms)
    return avg_wr - latency_pen


def tune_hyperparameters(
    iterations: int = 4,
    games_per_eval: int = 4,
    time_limit: float = 0.06,
    output_path: str = "data/tuned_params.json",
    seed: int = 2026,
) -> dict[str, Any]:
    """Run SPSA hyperparameter tuning for MCTSAgent and HybridPortfolioAgent."""
    rng = random.Random(seed)
    theta: dict[str, float] = {
        "exploration": 1.414,
        "rave_equiv": 300.0,
        "pw_coeff": 2.0,
        "mcts_branch_threshold": 36.0,
    }
    scales: dict[str, float] = {
        "exploration": 0.25,
        "rave_equiv": 80.0,
        "pw_coeff": 0.4,
        "mcts_branch_threshold": 6.0,
    }

    best_params = _clamp_params(theta)
    best_score = _evaluate_params(best_params, games_per_eval, time_limit)
    history: list[dict[str, Any]] = [
        {"iteration": 0, "params": best_params, "score": round(best_score, 4)}
    ]

    for it in range(1, iterations + 1):
        c_k = 1.0 / (it ** 0.25)
        a_k = 0.5 / (it ** 0.6)
        delta = {k: rng.choice((-1.0, 1.0)) for k in theta}

        plus_raw = {k: theta[k] + c_k * scales[k] * delta[k] for k in theta}
        minus_raw = {k: theta[k] - c_k * scales[k] * delta[k] for k in theta}
        plus_p = _clamp_params(plus_raw)
        minus_p = _clamp_params(minus_raw)

        score_plus = _evaluate_params(plus_p, games_per_eval, time_limit)
        score_minus = _evaluate_params(minus_p, games_per_eval, time_limit)

        for p, s in ((plus_p, score_plus), (minus_p, score_minus)):
            if s > best_score:
                best_score = s
                best_params = p

        grad_diff = score_plus - score_minus
        for k in theta:
            theta[k] += a_k * scales[k] * grad_diff / (2.0 * c_k * delta[k])
        theta = {k: float(v) for k, v in _clamp_params(theta).items()}

        cand_p = _clamp_params(theta)
        cand_s = _evaluate_params(cand_p, games_per_eval, time_limit)
        if cand_s > best_score:
            best_score = cand_s
            best_params = cand_p
        history.append(
            {"iteration": it, "params": best_params, "score": round(best_score, 4)}
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "best_params": best_params,
        "best_score": round(best_score, 4),
        "history": history,
    }
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_benchmark(time_limit: float = 0.15, games: int = 6) -> None:
    suites = [
        ("LiveGrid-3x3", lambda: LiveGameState(3, 3, 3)),
        ("LiveGrid-5x5-k4", lambda: LiveGameState(5, 5, 4)),
        ("Gomoku-9x9-k5", lambda: LiveGameState(9, 9, 5)),
        ("Connect4-6x7", lambda: ConnectKState(6, 7, 4)),
        ("Connect7-7x9-k5", lambda: ConnectKState(7, 9, 5)),
        ("Othello-6x6", lambda: OthelloState(6)),
        ("Breakthrough-6x6", lambda: BreakthroughState(6, 6)),
        ("DotsAndBoxes-3x3", lambda: DotsAndBoxesState(3, 3)),
        ("Mancala-6pits", lambda: MancalaState()),
        ("Nim-3-5-7", lambda: NimState((3, 5, 7))),
    ]

    for title, factory in suites:
        print(f"\n=== {title} (games={games}, budget={time_limit:.2f}s/move) ===")
        champ = MeasuredPortfolioAgent(name="HybridAB-LMR", max_depth=12)
        mcts = MCTSAgent(name="MCTS", seed=11)
        greedy = GreedyHeuristicAgent(name="Greedy")
        rnd = RandomAgent(name="Random", seed=23)

        for baseline in (rnd, greedy, mcts):
            champ.search_samples.clear()
            st = run_arena(
                factory, champ, baseline, num_games=games, time_limit=time_limit, learn=False
            )
            print(
                f"{champ.name:14s} vs {baseline.name:10s} | "
                f"W:{st.p1_wins:2d} D:{st.draws:2d} L:{st.p2_wins:2d} "
                f"({st.p1_win_rate:5.1%}) | "
                f"avg={st.p1_avg_ms:6.2f}ms max={st.p1_max_ms:6.2f}ms"
            )
            alpha = [m for m in champ.search_samples if m.engine == "alpha-beta"]
            mcts_samples = [m for m in champ.search_samples if m.engine == "mcts"]
            if alpha:
                depth = mean(m.completed_depth for m in alpha)
                nps = mean(m.nodes_per_second for m in alpha)
                print(f"  Alpha-Beta decisions={len(alpha)} depth={depth:.2f} nodes/s={nps:.0f}")
            if mcts_samples:
                ips = mean(m.iterations_per_second for m in mcts_samples)
                print(f"  MCTS decisions={len(mcts_samples)} simulations/s={ips:.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgentWars benchmark & SPSA tuner")
    parser.add_argument("--time-limit", type=float, default=0.15)
    parser.add_argument("--games", type=int, default=6)
    parser.add_argument("--tune", action="store_true", help="Run SPSA parameter tuner")
    parser.add_argument("--tune-iters", type=int, default=4)
    parser.add_argument("--tune-out", default="data/tuned_params.json")
    args = parser.parse_args()
    if args.tune:
        res = tune_hyperparameters(
            iterations=args.tune_iters,
            games_per_eval=args.games,
            time_limit=args.time_limit,
            output_path=args.tune_out,
        )
        print("Tuned best_params:", res["best_params"], "score:", res["best_score"])
    else:
        run_benchmark(time_limit=args.time_limit, games=args.games)
