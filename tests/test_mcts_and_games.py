"""Tests for MCTSAgent and Othello/Connect-K game adapters."""

from __future__ import annotations

import time

from agentwars.arena import run_arena
from agentwars.core.baselines import RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.grid_k import GridKState
from agentwars.games.othello import OthelloState


def test_mcts_rollout_prefers_an_immediate_connect_k_win():
    class TracedConnectK(ConnectKState):
        def __init__(self):
            super().__init__(
                rows=4,
                cols=4,
                win_k=3,
                board=(
                    0, 0, 0, 0,
                    0, 0, 0, 0,
                    0, 0, 0, 0,
                    1, 1, 0, 0,
                ),
                heights=(1, 1, 0, 0),
                player=1,
                moves_played=2,
                last_move=(3, 1),
            )
            self.applied_actions = []

        def apply_action(self, action):
            self.applied_actions.append(action)
            return super().apply_action(action)

    class LastChoice:
        @staticmethod
        def choice(actions):
            return actions[-1]

    state = TracedConnectK()
    mcts = MCTSAgent(seed=7)
    mcts._rng = LastChoice()
    mcts.rollout_depth = 1

    assert mcts._simulate(state, root_player=1) == 1
    assert state.applied_actions[-1] == 2


def test_mcts_beats_random_on_othello_6x6():
    mcts = MCTSAgent(seed=7)
    rnd = RandomAgent(seed=13)
    stats = run_arena(
        lambda: OthelloState(size=6), mcts, rnd, num_games=6, time_limit=0.15
    )
    assert stats.p1_wins >= 4, f"Expected MCTS to beat Random on Othello: {stats}"
    assert stats.p1_max_ms < 250.0


def test_mcts_respects_time_limit_on_connect7():
    mcts = MCTSAgent(seed=99)
    state = ConnectKState(rows=8, cols=9, win_k=7)
    t0 = time.perf_counter()
    action = mcts.choose_action(state, time_limit=0.20)
    elapsed = time.perf_counter() - t0
    assert action in state.legal_actions()
    assert elapsed < 0.30


def test_mcts_rave_pw_dominates_gomoku_9x9_and_blocks_in_rollout():
    block_board = [0] * 81
    for c in (1, 2, 3, 4):
        block_board[4 * 9 + c] = -1
    state = GridKState(9, 9, 5, board=tuple(block_board), player=1, moves_played=4)
    mcts = MCTSAgent(seed=11, rollout_depth=1)
    _, trace = mcts._simulate_with_trace(state, root_player=1)
    assert trace and trace[0][1] in (repr(36), repr(41))

    mcts_gomoku = MCTSAgent(seed=21)
    rnd = RandomAgent(seed=5)
    stats = run_arena(
        lambda: GridKState(9, 9, 5), mcts_gomoku, rnd, num_games=4, time_limit=0.15
    )
    assert stats.p1_wins >= 3, f"Expected MCTS to dominate Random on 9x9 Gomoku: {stats}"
    assert stats.p1_max_ms < 250.0


def test_mcts_blocks_immediate_opponent_win_at_root():
    from agentwars.games.grid_k import GridKState

    board = (
        1, 0, 0,
        -1, -1, 0,
        1, 0, 0,
    )
    state = GridKState(3, 3, 3, board=board, player=1, moves_played=4)
    mcts = MCTSAgent(seed=42)
    assert mcts.choose_action(state, time_limit=0.08) == 5


def test_mcts_rollout_blocks_opponent_1ply_win():
    from agentwars.games.live_game import LiveGameState

    b = (
        -1, -1, 0,
        1, 0, 0,
        0, 0, 0,
    )
    state = LiveGameState(rows=3, cols=3, win_k=3, board=b, player=1, moves_played=3)
    mcts = MCTSAgent(seed=11, rollout_depth=1)
    _, trace = mcts._simulate_with_trace(state, root_player=1)
    assert trace[0][0] == 1 and str(trace[0][1]) == "2"


def test_mcts_rave_and_progressive_widening_on_gomoku9_and_breakthrough():
    from agentwars.games.breakthrough import BreakthroughState
    from agentwars.games.live_game import LiveGameState

    mcts = MCTSAgent(seed=42, exploration=1.414, rave_equiv=300.0)
    rnd = RandomAgent(seed=77)

    stats_bt = run_arena(
        lambda: BreakthroughState(6, 6), mcts, rnd, num_games=4, time_limit=0.15
    )
    assert stats_bt.p1_wins >= 3, f"Expected MCTS+RAVE to dominate Breakthrough: {stats_bt}"
    assert stats_bt.p1_max_ms < 250.0

    stats_g9 = run_arena(
        lambda: LiveGameState(9, 9, 5), mcts, rnd, num_games=2, time_limit=0.25
    )
    assert stats_g9.p1_wins == 2, f"Expected MCTS+RAVE to win 2/2 on Gomoku 9x9: {stats_g9}"
