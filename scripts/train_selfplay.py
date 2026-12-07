"""Progressive self-play trainer for AgentWars opening & blunder-avoidance book."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Hashable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import play_match, run_arena
from agentwars.core.base import GameState
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory, make_grid_symmetry_fn
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState
from agentwars.games.othello import OthelloState

LIVE_SPECS: dict[str, tuple[int, int, int]] = {
    "live": (3, 3, 3),
    "live4": (4, 4, 3),
    "live5": (5, 5, 4),
    "live6": (6, 6, 4),
}
DEFAULT_BOOK_PATH = str(REPO_ROOT / "agentwars" / "data" / "trained_book.json")


def make_game_factory(game: str):
    if game in LIVE_SPECS:
        rows, cols, win_k = LIVE_SPECS[game]
        return lambda r=rows, c=cols, k=win_k: LiveGameState(rows=r, cols=c, win_k=k)
    if game == "connect4":
        return lambda: ConnectKState(rows=6, cols=7, win_k=4)
    raise ValueError(f"Unknown game: {game}")


def canonicalize_grid_move(
    board: tuple[int, ...],
    player: int,
    consecutive_passes: int,
    action: int,
    rows: int,
    cols: int,
) -> tuple[Hashable, int]:
    """Map a grid `(board, player, consecutive_passes)` + `action` to its D4/D2 canonical form."""
    n = rows * cols
    if len(board) != n or not (0 <= action < n):
        return (board, player, consecutive_passes), action

    ar, ac = divmod(action, cols)
    transforms: list[Callable[[int, int], tuple[int, int]]] = [
        lambda r, c: (r, c),
        lambda r, c: (r, cols - 1 - c),
        lambda r, c: (rows - 1 - r, c),
        lambda r, c: (rows - 1 - r, cols - 1 - c),
    ]
    if rows == cols:
        transforms.extend(
            [
                lambda r, c: (c, r),
                lambda r, c: (c, rows - 1 - r),
                lambda r, c: (cols - 1 - c, r),
                lambda r, c: (cols - 1 - c, rows - 1 - r),
            ]
        )

    best_board: Optional[tuple[int, ...]] = None
    best_action = action
    for fn in transforms:
        cand = [0] * n
        for r in range(rows):
            for c in range(cols):
                nr, nc = fn(r, c)
                cand[nr * cols + nc] = board[r * cols + c]
        cand_t = tuple(cand)
        nar, nac = fn(ar, ac)
        n_act = nar * cols + nac
        if best_board is None or cand_t < best_board or (cand_t == best_board and n_act < best_action):
            best_board = cand_t
            best_action = n_act

    assert best_board is not None
    return (best_board, player, consecutive_passes), best_action


class SymmetryMemoryProxy(ExperienceMemory):
    """ExperienceMemory wrapper that canonicalizes LiveGameState keys on record."""

    def __init__(self, filepath: Optional[str], rows: int, cols: int) -> None:
        super().__init__(filepath)
        self._rows = rows
        self._cols = cols

    def record_game(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        canon_history: list[tuple[Hashable, Any, int]] = []
        for sk, act, pl in history:
            if isinstance(sk, tuple) and len(sk) == 3 and isinstance(act, int):
                board, p_tok, passes = sk
                c_sk, c_act = canonicalize_grid_move(
                    board, p_tok, passes, act, self._rows, self._cols
                )
                canon_history.append((c_sk, c_act, pl))
            else:
                canon_history.append((sk, act, pl))
        super().record_game(canon_history, winner, my_player)

_LIVE_SIZES: tuple[tuple[str, int, int, int], ...] = (
    ("live3", 3, 3, 3),
    ("live4", 4, 4, 4),
    ("live5", 5, 5, 4),
    ("live6", 6, 6, 4),
)

def make_multi_live_symmetry_fn() -> Callable[[Hashable, Any], tuple[Hashable, Any]]:
    """Canonicalize 3x3..6x6 LiveGameState (D4) and 6x7 ConnectKState (mirror) keys."""
    by_len = {
        rows * cols: make_grid_symmetry_fn(rows, cols, action_mode="cell")
        for _, rows, cols, _ in _LIVE_SIZES
    }
    by_len[42] = make_grid_symmetry_fn(6, 7, action_mode="col")

    def canonicalize(state_key: Hashable, action: Any) -> tuple[Hashable, Any]:
        if not isinstance(state_key, tuple) or not state_key:
            return state_key, action
        if isinstance(state_key[0], tuple):
            fn = by_len.get(len(state_key[0]))
            if fn is not None:
                return fn(state_key, action)
        elif (
            len(state_key) >= 7
            and isinstance(state_key[0], int)
            and isinstance(state_key[1], int)
        ):
            rows, cols = state_key[0], state_key[1]
            fn = by_len.get(rows * cols)
            if fn is not None:
                plus_bits, minus_bits = state_key[3], state_key[4]
                board = tuple(
                    1 if (plus_bits >> i) & 1 else (-1 if (minus_bits >> i) & 1 else 0)
                    for i in range(rows * cols)
                )
                c_key, c_act = fn((board, state_key[5]), action)
                c_board = c_key[0]
                new_plus = new_minus = 0
                for i, v in enumerate(c_board):
                    if v == 1:
                        new_plus |= 1 << i
                    elif v == -1:
                        new_minus |= 1 << i
                return (rows, cols, state_key[2], new_plus, new_minus, *state_key[5:]), c_act
        return state_key, action

    return canonicalize


def _game_specs(
    game: str,
) -> tuple[list[tuple[str, Callable[[], GameState]]], Callable[[Hashable, Any], tuple[Hashable, Any]]]:
    if game == "all":
        specs: list[tuple[str, Callable[[], GameState]]] = [
            (
                label,
                (lambda r=r, c=c, k=k: LiveGameState(rows=r, cols=c, win_k=k)),
            )
            for label, r, c, k in _LIVE_SIZES
        ]
        specs.append(("connect4", lambda: ConnectKState(rows=6, cols=7, win_k=4)))
        return specs, make_multi_live_symmetry_fn()
    if game == "live":
        return [("live3", lambda: LiveGameState(rows=3, cols=3, win_k=3))], make_grid_symmetry_fn(3, 3, "cell")
    if game == "live4":
        return [("live4", lambda: LiveGameState(rows=4, cols=4, win_k=4))], make_grid_symmetry_fn(4, 4, "cell")
    if game == "live5":
        return [("live5", lambda: LiveGameState(rows=5, cols=5, win_k=4))], make_grid_symmetry_fn(5, 5, "cell")
    if game == "live6":
        return [("live6", lambda: LiveGameState(rows=6, cols=6, win_k=4))], make_grid_symmetry_fn(6, 6, "cell")
    if game == "connect4":
        return [("connect4", lambda: ConnectKState(rows=6, cols=7, win_k=4))], make_grid_symmetry_fn(6, 7, "col")
    if game == "othello":
        return [("othello", lambda: OthelloState(size=6))], make_grid_symmetry_fn(6, 6, "cell")
    raise ValueError(f"Unknown game: {game!r}")


def train(
    game: str = "all",
    epochs: int = 2,
    games_per_epoch: int = 8,
    time_limit: float = 0.08,
    output_path: str = DEFAULT_BOOK_PATH,
) -> ExperienceMemory:
    """Train the symmetry-canonicalized book against rotating opponents."""
    games_to_run = list(LIVE_SPECS.keys()) if game == "all" else [game]
    root_mem = ExperienceMemory(output_path)
    opponents = [
        RandomAgent(seed=42),
        GreedyHeuristicAgent(),
        MCTSAgent(seed=7),
        AlphaBetaAgent(name="SparringAB", max_depth=6),
    ]

    for g_name in games_to_run:
        factory = make_game_factory(g_name)
        rows, cols, _ = LIVE_SPECS.get(g_name, (6, 7, 4))
        proxy = SymmetryMemoryProxy(output_path, rows=rows, cols=cols)
        proxy._table = root_mem._table
        learner = AlphaBetaAgent(name="LearnerAB", max_depth=8, memory=proxy)

        for epoch in range(1, epochs + 1):
            opp = opponents[(epoch - 1) % len(opponents)]
            wins = draws = losses = 0
            times: list[float] = []
            for g in range(games_per_epoch):
                learner_is_p1 = (g % 2) == 0
                p1, p2 = (learner, opp) if learner_is_p1 else (opp, learner)
                winner, t1, t2 = play_match(
                    factory, p1, p2, time_limit=time_limit, learn=True
                )
                times.extend(t1 if learner_is_p1 else t2)
                if (winner == 1 and learner_is_p1) or (winner == -1 and not learner_is_p1):
                    wins += 1
                elif winner == 0 or winner is None:
                    draws += 1
                else:
                    losses += 1

            root_mem.prune_memory(max_entries=50_000)
            root_mem.save(output_path)
            avg_ms = sum(times) / max(1, len(times))
            print(
                f"[{g_name}] Epoch {epoch}/{epochs} vs {opp.name}: "
                f"W={wins} D={draws} L={losses} | avg={avg_ms:.2f}ms | states={len(root_mem)}"
            )

    return root_mem


def train_selfplay(
    game: str = "all",
    output_path: str = DEFAULT_BOOK_PATH,
    greedy_games: int = 8,
    mcts_games: int = 6,
    selfplay_games: int = 6,
    max_depth: int = 6,
    time_limit: float = 0.08,
    max_entries: int = 2000,
    eval_games: int = 6,
) -> ExperienceMemory:
    specs, sym_fn = _game_specs(game)
    memory = ExperienceMemory(filepath=None, symmetry_fn=sym_fn)
    ab_learner = AlphaBetaAgent(
        name="AlphaBetaLearner", max_depth=max_depth, memory=memory
    )

    for label, initial_fn in specs:
        print(f"=== Progressive Self-Play Training ({label}) ===")

        # Epoch 1: AlphaBeta vs GreedyHeuristicAgent
        greedy = GreedyHeuristicAgent(name="GreedyHeuristic")
        s1 = run_arena(
            initial_fn, ab_learner, greedy, num_games=greedy_games, time_limit=time_limit, learn=True
        )
        print(
            f"[{label} | AB vs Greedy] AB wins={s1.p1_wins}, Greedy wins={s1.p2_wins}, "
            f"draws={s1.draws}, win_rate={s1.p1_win_rate:.2%}, states={len(memory)}"
        )

        # Epoch 2: AlphaBeta vs MCTSAgent
        mcts = MCTSAgent(name="MCTS", seed=42)
        s2 = run_arena(
            initial_fn, ab_learner, mcts, num_games=mcts_games, time_limit=time_limit, learn=True
        )
        print(
            f"[{label} | AB vs MCTS]   AB wins={s2.p1_wins}, MCTS wins={s2.p2_wins}, "
            f"draws={s2.draws}, win_rate={s2.p1_win_rate:.2%}, states={len(memory)}"
        )

        # Epoch 3: AlphaBeta vs AlphaBeta (self-play)
        ab_sparring = AlphaBetaAgent(
            name="AlphaBetaSparring", max_depth=max_depth, memory=memory
        )
        s3 = run_arena(
            initial_fn, ab_learner, ab_sparring, num_games=selfplay_games, time_limit=time_limit, learn=True
        )
        print(
            f"[{label} | AB vs AB]     P1 wins={s3.p1_wins}, P2 wins={s3.p2_wins}, "
            f"draws={s3.draws}, states={len(memory)}"
        )

    removed = memory.prune_memory(max_entries=max_entries)
    t_save0 = time.perf_counter()
    memory.save(output_path)
    save_ms = (time.perf_counter() - t_save0) * 1000.0
    t_load0 = time.perf_counter()
    reloaded = ExperienceMemory(filepath=output_path, symmetry_fn=sym_fn)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(
        f"[Saved] {output_path} (entries={len(reloaded)}, pruned={removed}, "
        f"save={save_ms:.2f}ms, load={load_ms:.2f}ms)"
    )

    # Verification on the last/largest bracket against un-memorized baseline
    if eval_games > 0:
        verify_label, verify_fn = specs[-1]
        mem_agent = AlphaBetaAgent(
            name="AlphaBetaMemorized", max_depth=max_depth, memory=reloaded
        )
        baseline_agent = AlphaBetaAgent(
            name="AlphaBetaBaseline", max_depth=max_depth, memory=ExperienceMemory()
        )
        eval_stats = run_arena(
            verify_fn,
            mem_agent,
            baseline_agent,
            num_games=eval_games,
            time_limit=time_limit,
            learn=False,
        )
        print(
            f"[Verify ({verify_label}): Memorized vs Un-memorized] "
            f"Memorized={eval_stats.p1_wins}, Baseline={eval_stats.p2_wins}, "
            f"Draws={eval_stats.draws}, WinRate={eval_stats.p1_win_rate:.2%}"
        )

    return reloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AgentWars opening books.")
    parser.add_argument(
        "--mode", choices=("legacy", "progressive"), default="progressive"
    )
    parser.add_argument(
        "--game",
        default="all",
        choices=("all", "live", "live4", "live5", "live6", "connect4", "othello"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--time-limit", type=float, default=0.08)
    parser.add_argument("--out", "--output", dest="output", default=DEFAULT_BOOK_PATH)
    parser.add_argument("--greedy-games", type=int, default=8)
    parser.add_argument("--mcts-games", type=int, default=6)
    parser.add_argument("--selfplay-games", type=int, default=6)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-entries", type=int, default=2000)
    parser.add_argument("--eval-games", type=int, default=6)
    args = parser.parse_args()

    if args.mode == "legacy":
        train(
            game=args.game,
            epochs=args.epochs,
            games_per_epoch=args.games,
            time_limit=args.time_limit,
            output_path=args.output,
        )
    else:
        train_selfplay(
            game=args.game,
            output_path=args.output,
            greedy_games=args.greedy_games,
            mcts_games=args.mcts_games,
            selfplay_games=args.selfplay_games,
            max_depth=args.max_depth,
            time_limit=args.time_limit,
            max_entries=args.max_entries,
            eval_games=args.eval_games,
        )


if __name__ == "__main__":
    main()
