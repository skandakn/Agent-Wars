"""Cross-game integration gate for GridKState, ConnectKState, OthelloState, and LiveGameState."""

from __future__ import annotations

import random

from agentwars.games.connect_k import ConnectKState
from agentwars.games.grid_k import GridKState
from agentwars.games.live_game import LiveGameState, parse_raw_state
from agentwars.games.othello import OthelloState
from agentwars.sdk_adapter import CompetitionRunner


def _check_game_invariants(initial_state, num_rollouts: int = 4, seed: int = 42) -> None:
    rng = random.Random(seed)
    seen_keys: dict[object, tuple[int, tuple]] = {}

    for _ in range(num_rollouts):
        state = initial_state()
        steps = 0
        while not state.is_terminal() and steps < 60:
            key = state.state_key()
            # Identical state must produce identical state_key
            assert key == state.state_key()

            legal = state.legal_actions()
            assert len(legal) > 0, "Non-terminal state returned empty legal_actions()"

            ordered = state.order_actions(legal)
            assert set(ordered) == set(legal) and len(ordered) == len(legal)

            # Track board+player uniqueness for state_key()
            sig = (state.current_player(), getattr(state, "board", None))
            if key in seen_keys:
                assert seen_keys[key][0] == sig[0]
            else:
                seen_keys[key] = sig

            # Every legal action must apply cleanly and change state_key
            for act in legal[:4]:
                nxt = state.apply_action(act)
                assert nxt.state_key() != key

            state = state.apply_action(rng.choice(legal))
            steps += 1

        if state.is_terminal():
            assert state.winner() in (-1, 0, 1)
            if isinstance(state, LiveGameState):
                assert state.legal_actions() == []


def test_all_four_games_satisfy_state_key_and_legal_move_invariants():
    _check_game_invariants(lambda: GridKState(3, 3, 3), num_rollouts=5, seed=1)
    _check_game_invariants(lambda: ConnectKState(6, 7, 4), num_rollouts=4, seed=2)
    _check_game_invariants(lambda: OthelloState(size=6), num_rollouts=3, seed=3)
    _check_game_invariants(lambda: LiveGameState(4, 4, 3), num_rollouts=5, seed=4)


def test_competition_runner_roundtrip_all_four_game_adapters(tmp_path):
    scenarios = [
        (
            "grid_k",
            lambda raw: GridKState(
                rows=3, cols=3, win_k=3, board=tuple(raw["board"]), player=raw["player"]
            ),
            {"board": [0] * 9, "player": 1},
            list(range(9)),
        ),
        (
            "connect_k",
            lambda raw: ConnectKState(
                rows=6,
                cols=7,
                win_k=4,
                board=tuple(raw["board"]),
                heights=tuple(raw["heights"]),
                player=raw["player"],
            ),
            {"board": [0] * 42, "heights": [0] * 7, "player": 1},
            list(range(7)),
        ),
        (
            "othello",
            lambda raw: OthelloState(size=6, player=raw["player"]),
            {"player": 1},
            OthelloState(size=6).legal_actions(),
        ),
        (
            "live_game",
            parse_raw_state,
            {"rows": 4, "cols": 4, "win_k": 3, "board": [0] * 16, "player": 1},
            list(range(16)),
        ),
    ]

    for name, parser, raw_state, valid in scenarios:
        mem_path = str(tmp_path / f"{name}.json")
        runner = CompetitionRunner(parser=parser, memory_path=mem_path, time_limit=0.12)
        try:
            runner.reset_match(my_player=1)
            move = runner.play(raw_state, valid_actions=valid)
            assert move in valid, f"{name}: returned {move!r} not in {valid!r}"
            runner.finish_match(winner=1)
        finally:
            runner.close()


def test_zobrist_tt_book_lookup_and_opponent_tracker_integration():
    import time
    from agentwars.core.hybrid import HybridPortfolioAgent
    from agentwars.core.memory import ExperienceMemory
    from agentwars.core.minimax import AlphaBetaAgent

    # 1. Zobrist TT keys in AlphaBetaAgent on LiveGameState
    s = LiveGameState(rows=4, cols=4, win_k=3)
    ab = AlphaBetaAgent(max_depth=4)
    ab.choose_action(s, time_limit=0.2)
    assert s.zobrist_hash() in ab._tt
    assert all(isinstance(k, int) for k in ab._tt.keys())

    # 2. Wilson-bounded book lookup at root (< 5ms, 0 search nodes)
    mem = ExperienceMemory(board_shape=(4, 4), action_mode="cell")
    sk = s.state_key()
    for _ in range(8):
        mem.record_game([(sk, 5, 1)], winner=1, my_player=1)
    ab_book = AlphaBetaAgent(max_depth=6, memory=mem)
    t0 = time.perf_counter()
    chosen = ab_book.choose_action(s, time_limit=0.5)
    assert chosen == 5
    assert ab_book.last_search.nodes == 0
    assert (time.perf_counter() - t0) < 0.01

    # 3. HybridPortfolioAgent OpponentTracker adaptation across turns
    champ = HybridPortfolioAgent(max_depth=4)
    st = LiveGameState(rows=5, cols=5, win_k=4)
    for _ in range(3):
        if st.is_terminal():
            break
        my_act = champ.choose_action(st, time_limit=0.1)
        st = st.apply_action(my_act)
        if st.is_terminal():
            break
        # Opponent plays suboptimal edge move (worst-ordered move)
        opp_act = st.order_actions(st.legal_actions())[-1]
        st = st.apply_action(opp_act)
    champ.choose_action(st, time_limit=0.1)
    assert champ.opponent_tracker.moves_observed >= 2
    champ.on_game_end([], winner=1, my_player=1)
    assert champ.opponent_tracker.moves_observed == 0
