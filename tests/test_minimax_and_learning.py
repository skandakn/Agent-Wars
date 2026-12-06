"""Tests for AlphaBetaAgent tactics, time budget, and mistake-avoidance learning."""

from __future__ import annotations

import os
import time

from agentwars.arena import run_arena
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.connect_k import ConnectKState
from agentwars.games.grid_k import GridKState
from agentwars.games.live_game import LiveGameState


def test_immediate_win_and_block_tictactoe():
    agent = AlphaBetaAgent(max_depth=9)

    # Player 1 can win immediately at index 2 (row 0, col 2)
    win_board = (
        1, 1, 0,
        -1, -1, 0,
        0, 0, 0,
    )
    s_win = GridKState(3, 3, 3, board=win_board, player=1, moves_played=4)
    assert agent.choose_action(s_win, time_limit=1.0) == 2

    # Player 1 must block -1 from winning at index 5
    block_board = (
        1, 0, 0,
        -1, -1, 0,
        1, 0, 0,
    )
    s_block = GridKState(3, 3, 3, board=block_board, player=1, moves_played=4)
    assert agent.choose_action(s_block, time_limit=1.0) == 5


def test_quiescence_searches_the_only_real_immediate_threat_block():
    agent = AlphaBetaAgent(max_depth=1)
    state = LiveGameState(
        rows=3,
        cols=3,
        win_k=3,
        board=(-1, -1, 0, 1, 0, 0, 0, 0, 0),
        player=1,
        moves_played=3,
    )
    agent._deadline = time.perf_counter() + 1.0

    score = agent._quiescence(state, float("-inf"), float("inf"), ply=0, q_depth=0)

    blocked = state.apply_action(2)
    expected = -agent._quiescence(
        blocked, float("-inf"), float("inf"), ply=1, q_depth=-1
    )
    assert score == expected


def test_quiescence_recognizes_unblockable_double_threat_as_forced_loss():
    agent = AlphaBetaAgent(max_depth=1)
    state = LiveGameState(
        rows=3,
        cols=3,
        win_k=3,
        board=(-1, -1, 0, -1, -1, 0, 1, 0, 0),
        player=1,
        moves_played=5,
    )
    agent._deadline = time.perf_counter() + 1.0

    score = agent._quiescence(state, float("-inf"), float("inf"), ply=0, q_depth=0)

    assert score == -1_000_000.0 + 2


def test_alphabeta_never_exceeds_time_limit():
    agent = AlphaBetaAgent(max_depth=20)
    # Connect-7 on 7x9 board (large search space)
    state = ConnectKState(rows=7, cols=9, win_k=5)
    t0 = time.perf_counter()
    action = agent.choose_action(state, time_limit=0.20)
    elapsed = time.perf_counter() - t0
    assert action in state.legal_actions()
    assert elapsed < 0.30, f"Search exceeded budget: {elapsed:.3f}s"


def test_transposition_table_is_retained_across_turns():
    agent = AlphaBetaAgent(max_depth=1, tt_capacity=2)
    first_state = GridKState(3, 3, 3)
    first_key = first_state.state_key()
    agent.choose_action(first_state, time_limit=0.2)

    second_state = first_state.apply_action(4)
    second_key = second_state.state_key()
    agent.choose_action(second_state, time_limit=0.2)

    # Refresh the first root before inserting a third position so the less
    # recently searched subtree, rather than the useful root, is evicted.
    agent.choose_action(first_state, time_limit=0.2)
    third_state = second_state.apply_action(0)
    third_key = third_state.state_key()
    agent.choose_action(third_state, time_limit=0.2)

    assert first_key in agent._tt
    assert second_key not in agent._tt
    assert third_key in agent._tt
    assert len(agent._tt) <= agent.tt_capacity


def test_experience_memory_learns_and_avoids_mistakes(tmp_path):
    mem_file = str(tmp_path / "mem.json")
    mem = ExperienceMemory(mem_file)
    state = GridKState(3, 3, 3)
    sk = state.state_key()

    # Simulate 3 losses where move 0 was played by player 1
    mem.record_game([(sk, 0, 1), (sk, 4, -1)], winner=-1, my_player=1)
    mem.record_game([(sk, 0, 1), (sk, 4, -1)], winner=-1, my_player=1)
    mem.record_game([(sk, 0, 1), (sk, 4, -1)], winner=-1, my_player=1)

    assert mem.is_known_mistake(sk, 0)
    assert mem.get_bias(sk, 0) < 0

    # Reload from disk and verify persistence
    mem2 = ExperienceMemory(mem_file)
    assert mem2.is_known_mistake(sk, 0)

    # Agent with this memory should avoid move 0 at depth 1
    agent = AlphaBetaAgent(max_depth=1, memory=mem2)
    chosen = agent.choose_action(state, time_limit=0.5)
    assert chosen != 0


def test_alphabeta_dominates_connect4_and_tictactoe():
    ab_ttt = AlphaBetaAgent(max_depth=9)
    rnd = RandomAgent(seed=42)
    stats_ttt = run_arena(
        lambda: GridKState(3, 3, 3), ab_ttt, rnd, num_games=10, time_limit=0.15
    )
    assert stats_ttt.p2_wins == 0, f"AlphaBeta lost in TicTacToe: {stats_ttt}"

    ab_c4 = AlphaBetaAgent(max_depth=6)
    greedy = GreedyHeuristicAgent()
    stats_c4 = run_arena(
        lambda: ConnectKState(6, 7, 4), ab_c4, greedy, num_games=6, time_limit=0.25
    )
    assert stats_c4.p1_wins >= stats_c4.p2_wins
    assert stats_c4.p1_max_ms < 350.0


def test_experience_memory_symmetry_and_opening_bonus():
    # Horizontal symmetry for Connect-K (6x7, col mode)
    mem_c4 = ExperienceMemory(board_shape=(6, 7), action_mode="col")
    s0 = ConnectKState(6, 7, 4)
    # Player 1 plays col 0, Player -1 plays col 3
    s1 = s0.apply_action(0)
    s2 = s1.apply_action(3)
    # Mirror of s1: Player 1 played col 6, Player -1 played col 3
    s1_mirror = s0.apply_action(6)
    s2_mirror = s1_mirror.apply_action(3)

    # Record a 2-game loss on (s2, col 1) -> mirror (s2_mirror, col 5) must also be flagged!
    for _ in range(2):
        mem_c4.record_game(
            [(s2.state_key(), 1, 1)],
            winner=-1,
            my_player=1,
        )
    assert mem_c4.is_known_mistake(s2.state_key(), 1)
    assert mem_c4.is_known_mistake(s2_mirror.state_key(), 5)

    # D4 rotational/reflectional symmetry for 3x3 GridKState
    mem_ttt = ExperienceMemory(board_shape=(3, 3), action_mode="cell")
    g0 = GridKState(3, 3, 3)
    # Opening move at top-left corner (0) wins twice -> all 4 corners share the winning bonus!
    for _ in range(2):
        mem_ttt.record_game([(g0.state_key(), 0, 1), (g0.apply_action(0).state_key(), 4, -1)], winner=1, my_player=1)
    for corner in (0, 2, 6, 8):
        assert mem_ttt.get_bias(g0.state_key(), corner) > 0


def test_experience_memory_prune_and_fast_io(tmp_path):
    mem_file = str(tmp_path / "pruned.json")
    mem = ExperienceMemory()
    # Populate 500 distinct state keys
    for i in range(500):
        sk = ((i,), 1)
        mem.record_game([(sk, i % 7, 1)], winner=1 if i % 2 == 0 else -1, my_player=1)

    assert len(mem) == 500
    removed = mem.prune_memory(max_entries=100)
    assert removed == 400
    assert len(mem) == 100

    t0 = time.perf_counter()
    mem.save(mem_file)
    save_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    reloaded = ExperienceMemory(mem_file)
    load_ms = (time.perf_counter() - t1) * 1000.0

    assert len(reloaded) == 100
    assert save_ms < 50.0, f"Save took {save_ms:.2f}ms"
    assert load_ms < 50.0, f"Load took {load_ms:.2f}ms"


def test_memorized_agent_avoids_repeated_losing_opening():
    # Record a losing opening trap on ConnectKState(6, 7, 4) and verify AlphaBetaAgent avoids it
    mem = ExperienceMemory(board_shape=(6, 7), action_mode="col")
    s0 = ConnectKState(6, 7, 4)
    root_key = s0.state_key()

    # Simulate 2 losses after opening with column 3 (and its mirror)
    for _ in range(2):
        mem.record_game([(root_key, 3, 1)], winner=-1, my_player=1)

    assert mem.is_known_mistake(root_key, 3)
    assert mem.get_bias(root_key, 3) < 0

    ab_mem = AlphaBetaAgent(name="AB-Mem", max_depth=2, memory=mem)
    chosen = ab_mem.choose_action(s0, time_limit=0.2)
    assert chosen != 3


def test_depth_preferred_tt_replacement():
    agent = AlphaBetaAgent(max_depth=4, tt_capacity=4)
    # Insert 1 deep entry and 3 shallow entries
    agent._store_tt("deep_root", depth=6, flag=0, value=100.0, best_act=4)
    agent._store_tt("shallow_1", depth=1, flag=0, value=1.0, best_act=0)
    agent._store_tt("shallow_2", depth=1, flag=0, value=2.0, best_act=1)
    agent._store_tt("shallow_3", depth=1, flag=0, value=3.0, best_act=2)

    # Shallower update to an existing key must NOT overwrite deeper entry
    agent._store_tt("deep_root", depth=2, flag=0, value=0.0, best_act=0)
    assert agent._tt["deep_root"][0] == 6

    # Inserting a 5th entry at capacity must evict a shallow entry, not deep_root
    agent._store_tt("mid_node", depth=3, flag=0, value=10.0, best_act=3)
    assert len(agent._tt) == 4
    assert "deep_root" in agent._tt
    assert "mid_node" in agent._tt


def test_three_ply_tactical_puzzle_with_quiescence_and_lmr():
    # 3-ply fork puzzle: neither player has a 1-ply win, but playing 4 creates
    # two simultaneous winning threats (0-4-8 and 6-4-2) for a forced ply-3 win.
    fork_board = (
        1, -1, 0,
        -1, 0, 0,
        1, 0, 0,
    )
    state = GridKState(3, 3, 3, board=fork_board, player=1, moves_played=4)

    # Even at max_depth=2, quiescence extends at depth==0 to spot the ply-3 win
    q_agent = AlphaBetaAgent(max_depth=2)
    assert q_agent.choose_action(state, time_limit=0.5) == 4

    # At max_depth=5 (triggers LMR for depth>=3, index>=4), still finds 4 fast
    lmr_agent = AlphaBetaAgent(max_depth=5)
    assert lmr_agent.choose_action(state, time_limit=0.5) == 4


def test_nmp_razoring_and_forced_extension_tactical_accuracy():
    from agentwars.games.live_game import LiveGameState

    # 1. Forced-reply extension on LiveGameState(5, 5, 4):
    # P1 has (2,1), (2,2); P2 has (0,0), (0,1), (0,2) threatening immediate win at (0,3)=3.
    # P1 must block at index 3, and search must not prune the forced defense.
    b = [0] * 25
    b[0], b[1], b[2] = -1, -1, -1
    b[11], b[12] = 1, 1
    s_def = LiveGameState(rows=5, cols=5, win_k=4, board=tuple(b), player=1, moves_played=5)
    agent = AlphaBetaAgent(max_depth=6)
    assert agent.choose_action(s_def, time_limit=0.5) == 3

    # 2. Tactical depth benchmark on 6x6 LiveGameState (NMP + Razoring enabled at depth>=3)
    s_6x6 = LiveGameState(rows=6, cols=6, win_k=4)
    t0 = time.perf_counter()
    move = agent.choose_action(s_6x6, time_limit=0.4)
    elapsed = time.perf_counter() - t0
    assert move in s_6x6.legal_actions()
    assert elapsed < 0.55
    assert agent._nodes > 0


def test_mate_distance_pruning_and_ebf_early_stop():
    from agentwars.games.live_game import LiveGameState

    # 1. Shortest-mate preference: P1 can win in 1 ply at index 2 OR set up a slower win
    b = (
        1, 1, 0,
        -1, 0, 0,
        1, -1, 0,
    )
    s_mate = LiveGameState(rows=3, cols=3, win_k=3, board=b, player=1, moves_played=5)
    agent = AlphaBetaAgent(max_depth=8)
    assert agent.choose_action(s_mate, time_limit=0.5) == 2

    # 2. EBF early-stop & graduated aspiration on 6x6 LiveGameState
    s_big = LiveGameState(rows=6, cols=6, win_k=4)
    agent_ebf = AlphaBetaAgent(max_depth=12)
    t0 = time.perf_counter()
    move = agent_ebf.choose_action(s_big, time_limit=0.35)
    elapsed = time.perf_counter() - t0
    assert move in s_big.legal_actions()
    assert elapsed < 0.40
    assert agent_ebf.last_search.completed_depth >= 1


def test_quiescence_ignores_gravity_self_threat_in_connect4():
    # Live match regression from mathsisfun.com Connect-4 Move 8:
    # Dropping in col 4 would expose a win above it (opp_act == probe == 4),
    # which previously caused _quiescence to hallucinate a fake mate at depth 1.
    s = ConnectKState(6, 7, 4)
    for col in (3, 3, 3, 3, 4, 2, 2, 5, 2, 2, 1, 3, 4, 3):
        s = s.apply_action(col)
    agent = AlphaBetaAgent(max_depth=6)
    move = agent.choose_action(s, time_limit=0.5)
    assert move in s.legal_actions()
    assert agent.last_search.completed_depth >= 4


def test_alphabeta_uses_symmetric_memory_bias_on_rotated_state():
    from agentwars.games.live_game import LiveGameState

    mem = ExperienceMemory(board_shape=(3, 3), action_mode="cell")
    # Record 2 losses playing cell 2 on state with player 1 at cell 0
    s_orig = LiveGameState(3, 3, 3).apply_action(0)  # now -1 to move
    for _ in range(2):
        mem.record_game([(s_orig.state_key(), 2, -1)], winner=1, my_player=-1)

    # Rotate 180 deg: player 1 at cell 8, cell 6 corresponds to cell 2!
    s_rot = LiveGameState(3, 3, 3).apply_action(8)
    assert mem.is_known_mistake(s_rot.state_key(), 6)

    ab = AlphaBetaAgent(max_depth=2, memory=mem)
    chosen = ab.choose_action(s_rot, time_limit=0.2)
    assert chosen != 6
    assert ab._root_biases, "Expected canonicalized root biases to populate for symmetric state"
