"""Progressive self-play trainer to build a symmetry-canonicalized opening & blunder book."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Hashable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import play_match
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.live_game import LiveGameState

LIVE_SPECS: dict[str, tuple[int, int, int]] = {
    "live": (3, 3, 3),
    "live4": (4, 4, 3),
    "live5": (5, 5, 4),
    "live6": (6, 6, 4),
}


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


def train(
    game: str = "all",
    epochs: int = 4,
    games_per_epoch: int = 12,
    time_limit: float = 0.06,
    output_path: str = "agentwars/data/trained_book.json",
) -> ExperienceMemory:
    games_to_run = (
        list(LIVE_SPECS.keys()) + ["connect4"]
        if game == "all"
        else [game]
    )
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
        if g_name == "connect4":
            proxy = ExperienceMemory(output_path, board_shape=(6, 7), action_mode="col")
        else:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train symmetry-canonicalized AgentWars book")
    parser.add_argument(
        "--game",
        default="all",
        choices=["all", "live", "live4", "live5", "live6", "connect4"],
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--time-limit", type=float, default=0.08)
    parser.add_argument("--out", default="agentwars/data/trained_book.json")
    args = parser.parse_args()
    train(
        game=args.game,
        epochs=args.epochs,
        games_per_epoch=args.games,
        time_limit=args.time_limit,
        output_path=args.out,
    )
