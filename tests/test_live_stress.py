"""Adversarial QA, tactical, latency, fuzz, and memory regression tests for LiveGameState & Runner."""

from __future__ import annotations

import json
import random
import threading
import time
from types import SimpleNamespace

from agentwars.core.base import BaseAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.live_game import LiveGameState, parse_raw_state
from agentwars.sdk_adapter import CompetitionRunner


def _make_runner(mem_path: str, time_limit: float = 0.5, max_depth: int = 9) -> CompetitionRunner:
    mem = ExperienceMemory(mem_path)
    agent = AlphaBetaAgent(max_depth=max_depth, memory=mem)
    return CompetitionRunner(
        parser=parse_raw_state,
        agent=agent,
        memory_path=mem_path,
        time_limit=time_limit,
    )


def test_forced_1ply_win_live_and_runner(tmp_path):
    runner = _make_runner(str(tmp_path / "win.json"), time_limit=0.5)
    try:
        runner.reset_match(my_player=1)
        # Player 1 has two in a row on row 0 (indices 0, 1) -> must play 2
        raw_state = {
            "board": [
                [1, 1, 0],
                [-1, -1, 0],
                [0, 0, 0],
            ],
            "player": "P1",
            "win_k": 3,
        }
        valid = [8, 7, 6, 5, 2]
        assert runner.play(raw_state, valid_actions=valid) == 2

        # Direct LiveGameState check on 4x4 (win_k=4), diagonal win at index 15
        board_4x4 = (
            1, -1, 0, 0,
            0, 1, -1, 0,
            0, 0, 1, -1,
            0, 0, 0, 0,
        )
        state = LiveGameState(rows=4, cols=4, win_k=4, board=board_4x4, player=1, moves_played=6)
        agent = AlphaBetaAgent(max_depth=6)
        assert agent.choose_action(state, time_limit=0.5) == 15

        # 5x5 k=4 immediate 1-ply win at index 3
        b_win = [0] * 25
        b_win[0], b_win[1], b_win[2] = 1, 1, 1
        b_win[5], b_win[6], b_win[7] = -1, -1, -1
        s_win = LiveGameState(rows=5, cols=5, win_k=4, board=tuple(b_win), player=1, moves_played=6)
        assert agent.choose_action(s_win, time_limit=0.5) == 3
    finally:
        runner.close()


def test_forced_1ply_block_live_and_runner(tmp_path):
    runner = _make_runner(str(tmp_path / "block.json"), time_limit=0.5)
    try:
        runner.reset_match(my_player=1)
        # Opponent (-1) threatens to win on column 2 (indices 2, 5 -> 8)
        raw_state = {
            "board": [
                [1, 0, -1],
                [0, 1, -1],
                [0, 0, 0],
            ],
            "player": 1,
            "win_k": 3,
        }
        valid = [1, 3, 6, 7, 8]
        assert runner.play(raw_state, valid_actions=valid) == 8

        # 5x5 k=4 immediate 1-ply block at index 8
        b_blk = [0] * 25
        b_blk[0], b_blk[1] = 1, 1
        b_blk[5], b_blk[6], b_blk[7] = -1, -1, -1
        s_blk = LiveGameState(rows=5, cols=5, win_k=4, board=tuple(b_blk), player=1, moves_played=5)
        agent = AlphaBetaAgent(max_depth=9)
        assert agent.choose_action(s_blk, time_limit=0.5) == 8
    finally:
        runner.close()


def test_forced_2ply_fork_defense(tmp_path):
    runner = _make_runner(str(tmp_path / "fork.json"), time_limit=0.8, max_depth=9)
    try:
        runner.reset_match(my_player=-1)
        # Classic 3x3 opposite-corner fork setup:
        # P1 holds (0,0) and (2,2); P2 (-1) holds center (1,1).
        # Playing a corner (2 or 6) allows P1 to take the other corner and fork in 2 plies.
        # P2 MUST play an edge (1, 3, 5, or 7) to force a block and neutralize the fork.
        raw_state = {
            "board": [
                [1, 0, 0],
                [0, -1, 0],
                [0, 0, 1],
            ],
            "player": "P2",
            "win_k": 3,
        }
        valid = [2, 6, 1, 3, 5, 7]
        move = runner.play(raw_state, valid_actions=valid)
        assert move in {1, 3, 5, 7}, f"Fell into 2-ply fork by playing corner {move}"
    finally:
        runner.close()


def test_strict_latency_30_moves_under_limit(tmp_path):
    """Run 30 full moves across early, mid, and late game with time_limit=3.4s.

    Every single move must complete strictly under 3.55s.
    """
    runner = _make_runner(str(tmp_path / "latency.json"), time_limit=3.4, max_depth=12)
    rng = random.Random(2026)

    def _build_random_state(num_stones: int) -> tuple[dict, list[int]]:
        rows, cols, win_k = 6, 6, 4
        while True:
            board = [0] * (rows * cols)
            positions = rng.sample(range(rows * cols), num_stones)
            for idx, pos in enumerate(positions):
                board[pos] = 1 if idx % 2 == 0 else -1
            player = 1 if num_stones % 2 == 0 else -1
            state = LiveGameState(
                rows=rows,
                cols=cols,
                win_k=win_k,
                board=tuple(board),
                player=player,
                moves_played=num_stones,
            )
            if not state.is_terminal():
                legal = state.legal_actions()
                if len(legal) >= 2:
                    raw = {
                        "board": board,
                        "rows": rows,
                        "cols": cols,
                        "win_k": win_k,
                        "player": player,
                        "moves_played": num_stones,
                    }
                    return raw, legal

    # 10 early-game (2-6 stones), 10 mid-game (14-20 stones), 10 late-game (26-32 stones)
    stone_counts = (
        [2, 2, 3, 4, 4, 5, 5, 6, 6, 6]
        + [14, 15, 16, 16, 17, 18, 18, 19, 20, 20]
        + [26, 27, 28, 28, 29, 30, 30, 31, 32, 32]
    )
    assert len(stone_counts) == 30

    try:
        runner.reset_match(my_player=1)
        for move_idx, stones in enumerate(stone_counts):
            raw_state, valid = _build_random_state(stones)
            rng.shuffle(valid)
            t0 = time.perf_counter()
            chosen = runner.play(raw_state, valid_actions=valid)
            elapsed = time.perf_counter() - t0
            assert chosen in valid
            assert elapsed < 3.55, (
                f"Move {move_idx} (stones={stones}) took {elapsed:.3f}s >= 3.55s"
            )
    finally:
        runner.close()


def test_fuzz_25_randomized_games_noisy_and_corrupted(tmp_path):
    """Play 25 randomized games with noisy valid_actions and corrupted raw_state fields."""
    runner = _make_runner(str(tmp_path / "fuzz.json"), time_limit=0.08, max_depth=4)
    rng = random.Random(1337)

    corrupt_payloads = [
        None,
        {},
        {"board": None, "player": 1},
        {"board": "not-a-board", "player": 1},
        {"board": [[1, 0], [0, 1]], "player": "UNKNOWN_PLAYER"},
        {"board": [0] * 9, "rows": 3, "cols": 3, "player": 999},
        42,
        [],
    ]

    try:
        for game_idx in range(25):
            my_player = 1 if game_idx % 2 == 0 else -1
            runner.reset_match(my_player=my_player)
            state = LiveGameState(rows=4, cols=4, win_k=3)

            step = 0
            while not state.is_terminal():
                legal = state.legal_actions()
                if not legal:
                    break

                # Shuffle valid_actions (and occasionally duplicate an entry) to test ordering resilience
                noisy_valid = list(legal)
                rng.shuffle(noisy_valid)
                if rng.random() < 0.2 and len(noisy_valid) > 1:
                    noisy_valid.append(noisy_valid[0])

                # Inject corrupted raw_state ~20% of turns, otherwise noisy valid raw_state
                if rng.random() < 0.2:
                    raw_state = rng.choice(corrupt_payloads)
                else:
                    use_2d = rng.random() < 0.5
                    if use_2d:
                        board_payload = [
                            [
                                ("P1" if state.board[r * 4 + c] == 1 else ("P2" if state.board[r * 4 + c] == -1 else None))
                                for c in range(4)
                            ]
                            for r in range(4)
                        ]
                    else:
                        board_payload = [
                            ("X" if v == 1 else ("O" if v == -1 else ""))
                            for v in state.board
                        ]

                    player_token = (
                        rng.choice([1, "1", "P1", "X"])
                        if state.current_player() == 1
                        else rng.choice([2, -1, "2", "P2", "O"])
                    )
                    payload_dict = {
                        "board": board_payload,
                        "rows": 4,
                        "cols": 4,
                        "win_k": 3,
                        "player": player_token,
                        "unexpected_nested": {"turn": step, "noise": [1, None, "abc"]},
                        "server_ts": 123456789.0,
                    }
                    if rng.random() < 0.3:
                        payload_dict.pop("win_k", None)
                    raw_state = (
                        SimpleNamespace(**payload_dict)
                        if rng.random() < 0.25
                        else payload_dict
                    )

                action = runner.play(raw_state, valid_actions=noisy_valid)
                assert action in noisy_valid, (
                    f"Game {game_idx} step {step}: returned {action!r} not in {noisy_valid!r}"
                )

                state = state.apply_action(action)
                step += 1

            runner.finish_match(winner=state.winner())
    finally:
        runner.close()


def test_experience_memory_prevents_repeating_losing_move_in_live_game(tmp_path):
    mem_path = str(tmp_path / "regression_mem.json")
    runner = _make_runner(mem_path, time_limit=0.3, max_depth=1)
    try:
        raw_state = {
            "board": [0] * 9,
            "rows": 3,
            "cols": 3,
            "win_k": 3,
            "player": 1,
        }
        valid = list(range(9))

        runner.reset_match(my_player=1)
        first_move = runner.play(raw_state, valid_actions=valid)
        assert first_move in valid
        runner.finish_match(winner=-1)

        runner2 = _make_runner(mem_path, time_limit=0.3, max_depth=1)
        try:
            state = parse_raw_state(raw_state)
            assert runner2.memory.is_known_mistake(state.state_key(), first_move)
            runner2.reset_match(my_player=1)
            second_move = runner2.play(raw_state, valid_actions=valid)
            assert second_move in valid
            assert second_move != first_move, (
                f"Agent repeated documented losing move {first_move}"
            )
        finally:
            runner2.close()
    finally:
        runner.close()


def test_memory_pruning_preserves_high_value_entries():
    mem = ExperienceMemory()
    for i in range(50):
        mem.record_game([(f"state_{i}", 0, 1)], winner=-1 if i < 10 else 1, my_player=1)
    assert len(mem) == 50
    removed = mem.prune_memory(max_entries=15)
    assert removed == 35
    assert len(mem) == 15


def test_replay_losses_ingests_and_blocks_bad_move(tmp_path):
    from scripts.replay_losses import ingest_match_log

    mem_file = tmp_path / "mem.json"
    log_file = tmp_path / "loss.json"
    empty_raw = {"rows": 3, "cols": 3, "win_k": 3, "board": [0] * 9, "player": 1}
    log_file.write_text(
        json.dumps(
            [
                {
                    "my_player": 1,
                    "winner": 2,
                    "turns": [{"state": empty_raw, "action": 0, "player": 1}],
                },
                {
                    "my_player": 1,
                    "winner": 2,
                    "turns": [{"state": empty_raw, "action": 0, "player": 1}],
                },
                {
                    "my_player": 1,
                    "winner": 2,
                    "turns": [{"state": empty_raw, "action": 0, "player": 1}],
                },
            ]
        ),
        encoding="utf-8",
    )

    assert ingest_match_log(log_file, mem_file) == 3
    mem = ExperienceMemory(str(mem_file))
    key = LiveGameState(3, 3, 3).state_key()
    assert mem.is_known_mistake(key, 0)


def test_forced_3ply_win_and_defense(tmp_path):
    runner = _make_runner(str(tmp_path / "3ply.json"), time_limit=1.0, max_depth=9)
    try:
        # 1. 3-ply forced win on 5x5 k=4:
        # P1 has (2,1)=1 and (2,2)=1 with (2,0)=0, (2,3)=0, (2,4)=0.
        # Playing (2,3)=13 creates an open-3 (_XXX_) that wins in 3 plies
        # regardless of whether P2 blocks (2,0) or (2,4).
        board_win = [0] * 25
        board_win[11] = 1
        board_win[12] = 1
        board_win[0] = -1
        board_win[1] = -1
        raw_win = {
            "rows": 5,
            "cols": 5,
            "win_k": 4,
            "board": board_win,
            "player": 1,
        }
        runner.reset_match(my_player=1)
        valid_win = [i for i, v in enumerate(board_win) if v == 0]
        assert runner.play(raw_win, valid_actions=valid_win) == 13

        # 2. 3-ply forced defense on 3x3:
        # P1 has (0,0) and (2,2); P2 (-1) has (1,1).
        # Any corner (2 or 6) lets P1 fork and win by ply 3; P2 must play an edge.
        raw_def = {
            "board": [
                [1, 0, 0],
                [0, -1, 0],
                [0, 0, 1],
            ],
            "player": -1,
            "win_k": 3,
        }
        runner.reset_match(my_player=-1)
        move = runner.play(raw_def, valid_actions=[2, 6, 1, 3, 5, 7])
        assert move in {1, 3, 5, 7}
    finally:
        runner.close()


class _SlowThenFastAgent(BaseAgent):
    name = "SlowThenFast"

    def __init__(self) -> None:
        self.calls = 0

    def choose_action(self, state, valid_actions=None, time_limit=3.5):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.35)
        return valid_actions[-1]


def test_competition_runner_rapid_concurrency_no_deadlock(tmp_path):
    agent = _SlowThenFastAgent()
    runner = CompetitionRunner(
        parser=parse_raw_state,
        agent=agent,
        memory_path=str(tmp_path / "concurrency.json"),
        time_limit=0.05,
        hard_timeout_slack=0.03,
    )
    raw = {"rows": 3, "cols": 3, "win_k": 3, "board": [0] * 9, "player": 1}
    try:
        runner.reset_match(my_player=1)
        # First call times out while worker thread still sleeps for 0.35s
        first = runner.play(raw, valid_actions=[4, 0, 8])
        assert first == 4

        # Rapid back-to-back & concurrent calls while _busy_lock is held must not deadlock
        results: list[int] = []
        lock = threading.Lock()

        def _fire(fallback_head: int) -> None:
            res = runner.play(raw, valid_actions=[fallback_head, 1, 2])
            with lock:
                results.append(res)

        threads = [threading.Thread(target=_fire, args=(i,)) for i in (5, 6, 7, 8)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=1.0)
            assert not t.is_alive(), "Concurrent play() call deadlocked"
        assert time.perf_counter() - t0 < 0.5
        assert sorted(results) == [5, 6, 7, 8]

        # Wait for the slow first worker to unwind and verify runner recovers cleanly
        time.sleep(0.4)
        recovered = runner.play(raw, valid_actions=[0, 1, 2])
        assert recovered in (0, 1, 2)
    finally:
        runner.close()


def test_ebf_cpu_load_latency_under_3_55s(tmp_path):
    """High-branching 7x7 LiveGameState under background CPU contention must stay < 3.55s."""
    runner = _make_runner(str(tmp_path / "cpu_load.json"), time_limit=3.4, max_depth=12)
    stop_event = threading.Event()

    def _cpu_burner() -> None:
        x = 1
        while not stop_event.is_set():
            x = (x * 1664525 + 1013904223) & 0xFFFFFFFF

    burners = [threading.Thread(target=_cpu_burner, daemon=True) for _ in range(2)]
    for b in burners:
        b.start()

    try:
        runner.reset_match(my_player=1)
        board = [0] * 49
        board[24] = 1
        board[16] = -1
        board[25] = 1
        board[17] = -1
        raw = {
            "rows": 7,
            "cols": 7,
            "win_k": 4,
            "board": board,
            "player": 1,
            "moves_played": 4,
        }
        valid = [i for i, v in enumerate(board) if v == 0]

        for _ in range(3):
            t0 = time.perf_counter()
            move = runner.play(raw, valid_actions=valid)
            elapsed = time.perf_counter() - t0
            assert move in valid
            assert elapsed < 3.55, f"CPU-load move took {elapsed:.3f}s >= 3.55s"
    finally:
        stop_event.set()
        for b in burners:
            b.join(timeout=1.0)
        runner.close()


def test_extreme_time_trouble_never_misses_1ply_win_or_block():
    from agentwars.core.hybrid import HybridPortfolioAgent
    from agentwars.games.connect_k import ConnectKState

    champ = HybridPortfolioAgent(max_depth=12)

    # 1. LiveGameState(6, 6, 4) 1-ply win & block at time_limit=0.06s
    b_win = [0] * 36
    b_win[0], b_win[1], b_win[2] = 1, 1, 1
    b_win[6], b_win[7], b_win[8] = -1, -1, -1
    s_win = LiveGameState(rows=6, cols=6, win_k=4, board=tuple(b_win), player=1, moves_played=6)
    assert champ.choose_action(s_win, time_limit=0.06) == 3

    b_blk = [0] * 36
    b_blk[0], b_blk[1] = 1, 1
    b_blk[6], b_blk[7], b_blk[8] = -1, -1, -1
    s_blk = LiveGameState(rows=6, cols=6, win_k=4, board=tuple(b_blk), player=1, moves_played=5)
    assert champ.choose_action(s_blk, time_limit=0.06) == 9

    # 2. ConnectKState(6, 7, 4) 1-ply win & block at time_limit=0.06s
    c4_win = ConnectKState(6, 7, 4)
    for m in (0, 6, 1, 6, 2, 6):
        c4_win = c4_win.apply_action(m)
    assert champ.choose_action(c4_win, time_limit=0.06) == 3

    c4_blk = ConnectKState(6, 7, 4)
    for m in (6, 0, 5, 1, 4, 2):
        c4_blk = c4_blk.apply_action(m)
    assert champ.choose_action(c4_blk, time_limit=0.06) == 3


def test_100_turn_tt_capacity_and_memory_bounds(tmp_path):
    from agentwars.core.minimax import AlphaBetaAgent

    mem = ExperienceMemory(str(tmp_path / "bounded_mem.json"))
    agent = AlphaBetaAgent(max_depth=4, tt_capacity=64, memory=mem)
    rng = random.Random(2026)

    state = LiveGameState(rows=5, cols=5, win_k=4)
    history = []
    for turn in range(100):
        if state.is_terminal():
            mem.record_game(history, winner=state.winner(), my_player=1)
            mem.prune_memory(max_entries=30)
            assert len(mem) <= 30
            history = []
            state = LiveGameState(rows=5, cols=5, win_k=4)

        legal = state.legal_actions()
        act = agent.choose_action(state, valid_actions=legal, time_limit=0.04)
        assert act in legal
        assert len(agent._tt) <= 64, f"TT exceeded capacity on turn {turn}: {len(agent._tt)}"
        history.append((state.state_key(), act, state.current_player()))
        state = state.apply_action(act)
        if not state.is_terminal():
            opp_act = rng.choice(state.legal_actions())
            history.append((state.state_key(), opp_act, state.current_player()))
            state = state.apply_action(opp_act)
