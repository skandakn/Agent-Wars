"""Unit and micro-benchmark tests for zero-allocation tactical evaluator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from statistics import median
import time

from agentwars.games.live_eval import evaluate_live_board
from agentwars.games.live_game import _get_windows


def _make_board(rows: int, cols: int, placements: dict[tuple[int, int], int]) -> tuple[int, ...]:
    b = [0] * (rows * cols)
    for (r, c), val in placements.items():
        b[r * cols + c] = val
    return tuple(b)


def test_open_ended_threat_outscores_half_blocked():
    rows, cols, win_k = 6, 6, 4
    windows = _get_windows(rows, cols, win_k)

    # Open-ended 2-in-a-row: _ X X _ on row 2 (cols 1..4 -> 0, 1, 1, 0)
    open_2 = _make_board(rows, cols, {(2, 2): 1, (2, 3): 1})
    # Half-blocked 2-in-a-row: O X X _ on row 2 (col 1 blocked by -1)
    blocked_2 = _make_board(rows, cols, {(2, 1): -1, (2, 2): 1, (2, 3): 1})

    score_open_2 = evaluate_live_board(open_2, rows, cols, win_k, 1, windows)
    score_blocked_2 = evaluate_live_board(blocked_2, rows, cols, win_k, 1, windows)
    assert score_open_2 > score_blocked_2 + 25.0

    # Open-ended 3-in-a-row: _ X X X _ on row 2 (cols 1..5)
    open_3 = _make_board(rows, cols, {(2, 2): 1, (2, 3): 1, (2, 4): 1})
    # Half-blocked 3-in-a-row: O X X X _ on row 2 (col 1 blocked by -1)
    blocked_3 = _make_board(rows, cols, {(2, 1): -1, (2, 2): 1, (2, 3): 1, (2, 4): 1})

    score_open_3 = evaluate_live_board(open_3, rows, cols, win_k, 1, windows)
    score_blocked_3 = evaluate_live_board(blocked_3, rows, cols, win_k, 1, windows)
    assert score_open_3 > score_blocked_3 + 200.0


def test_split_threat_detection():
    rows, cols, win_k = 5, 5, 4
    windows = _get_windows(rows, cols, win_k)

    # Split threat X X _ X on row 0 (cols 0, 1, [2], 3) vs blocked edge X X X _ at (0,0..2) with (0,4)=-1
    split_board = _make_board(rows, cols, {(0, 0): 1, (0, 1): 1, (0, 3): 1, (0, 4): -1})
    edge_board = _make_board(rows, cols, {(0, 0): 1, (0, 1): 1, (0, 2): 1, (0, 4): -1})

    split_score = evaluate_live_board(split_board, rows, cols, win_k, 1, windows)
    edge_score = evaluate_live_board(edge_board, rows, cols, win_k, 1, windows)
    assert split_score > edge_score


def test_fork_intersection_and_tempo_bonus():
    rows, cols, win_k = 5, 5, 4
    windows = _get_windows(rows, cols, win_k)

    # Intersecting fork at (2, 2): horizontal (2, 0), (2, 1) and vertical (0, 2), (1, 2)
    fork_board = _make_board(rows, cols, {(2, 0): 1, (2, 1): 1, (0, 2): 1, (1, 2): 1})
    # Non-intersecting: horizontal (2, 0), (2, 1) and horizontal (4, 0), (4, 1)
    non_fork_board = _make_board(rows, cols, {(2, 0): 1, (2, 1): 1, (4, 0): 1, (4, 1): 1})

    fork_score = evaluate_live_board(fork_board, rows, cols, win_k, 1, windows)
    non_fork_score = evaluate_live_board(non_fork_board, rows, cols, win_k, 1, windows)
    assert fork_score > non_fork_score

    # Tempo bonus: on an empty board, the side to move has positive tempo score
    empty = (0,) * (rows * cols)
    assert evaluate_live_board(empty, rows, cols, win_k, 1, windows) > 0.0
    assert evaluate_live_board(empty, rows, cols, win_k, -1, windows) > 0.0


def test_evaluate_live_board_speed_1000_calls_7x7_under_budget():
    rows, cols, win_k = 7, 7, 4
    windows = _get_windows(rows, cols, win_k)
    board = _make_board(
        rows,
        cols,
        {
            (3, 3): 1,
            (3, 4): 1,
            (2, 3): -1,
            (4, 2): -1,
            (2, 2): 1,
            (5, 5): -1,
        },
    )

    # Warmup
    evaluate_live_board(board, rows, cols, win_k, 1, windows)

    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(1000):
            evaluate_live_board(board, rows, cols, win_k, 1, windows)
        samples.append((time.perf_counter() - t0) * 1000.0)
    elapsed_ms = median(samples)
    assert elapsed_ms < 85.0, (
        f"Median of five 1,000-call 7x7 runs was {elapsed_ms:.2f}ms (>= 85ms); "
        f"samples={samples!r}"
    )


def test_zobrist_incremental_parity_and_nps():
    from agentwars.core.minimax import AlphaBetaAgent
    from agentwars.games.connect_k import ConnectKState
    from agentwars.games.live_game import LiveGameState

    c = ConnectKState(6, 7, 4)
    for col in (3, 3, 2, 4, 1):
        c = c.apply_action(col)
        fresh_c = ConnectKState(
            rows=6,
            cols=7,
            win_k=4,
            board=c.board,
            heights=c.heights,
            player=c.current_player(),
            moves_played=c.moves_played,
            last_move=c.last_move,
        )
        assert c.tt_key() == fresh_c.tt_key()

    ab = AlphaBetaAgent(max_depth=10)
    ab.choose_action(ConnectKState(6, 7, 4), time_limit=0.15)
    nps = ab.last_search.nodes / max(1e-6, ab.last_search.elapsed_seconds)
    assert nps > 5_000.0, f"Expected fast Zobrist TT search, got {nps:.1f} nps"


def test_evaluate_live_board_is_deterministic_under_parallel_search():
    rows, cols, win_k = 7, 7, 4
    windows = _get_windows(rows, cols, win_k)
    board = _make_board(rows, cols, {(3, 3): 1, (3, 4): 1, (2, 3): -1, (4, 2): -1})
    expected = evaluate_live_board(board, rows, cols, win_k, 1, windows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: evaluate_live_board(board, rows, cols, win_k, 1, windows),
                range(256),
            )
        )
    assert results == [expected] * len(results)


def test_bitboard_and_tuple_eval_parity():
    import random
    from agentwars.games.live_game import LiveGameState

    rng = random.Random(42)
    for _ in range(30):
        b = [rng.choice((-1, 0, 0, 1)) for _ in range(36)]
        s = LiveGameState(rows=6, cols=6, win_k=4, board=tuple(b), player=1)
        if s.is_terminal():
            continue
        score_bb = evaluate_live_board(
            s.board,
            6,
            6,
            4,
            1,
            s._windows,
            own_bits=s._plus_bits,
            opp_bits=s._minus_bits,
            window_masks=s._window_masks,
        )
        score_tup = evaluate_live_board(s.board, 6, 6, 4, 1, s._windows)
        assert score_bb == score_tup


def test_zobrist_incremental_consistency_transposition_and_uniqueness():
    import random
    from agentwars.games.live_game import LiveGameState

    s_a = LiveGameState(3, 3, 3).apply_action(0).apply_action(4).apply_action(8)
    s_b = LiveGameState(3, 3, 3).apply_action(8).apply_action(4).apply_action(0)
    assert s_a.zobrist_hash() == s_b.zobrist_hash()
    assert s_a.state_key() == s_b.state_key()

    rng = random.Random(99)
    seen_hashes: dict[int, object] = {}
    for _ in range(25):
        cur = LiveGameState(rows=5, cols=5, win_k=4)
        for step in range(10):
            if cur.is_terminal():
                break
            fresh = LiveGameState(
                rows=cur.rows,
                cols=cur.cols,
                win_k=cur.win_k,
                board=cur.board,
                player=cur.current_player(),
                moves_played=cur.moves_played,
                last_move=cur.last_move,
                consecutive_passes=cur.consecutive_passes,
            )
            assert cur.zobrist_hash() == fresh.zobrist_hash()
            sk = cur.state_key()
            zh = cur.zobrist_hash()
            if zh in seen_hashes:
                assert seen_hashes[zh] == sk, "Zobrist 64-bit collision detected!"
            else:
                seen_hashes[zh] = sk

            if step == 4:
                cur = cur.apply_action(-1)
            else:
                cur = cur.apply_action(rng.choice(cur.legal_actions()))
