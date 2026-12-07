"""Iterative-deepening Alpha-Beta + PVS search engine with TT, killers, and memory."""

from __future__ import annotations

import copy
from itertools import islice
import math
import time
from collections import OrderedDict
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.metrics import SearchMetrics
from agentwars.core.memory import ExperienceMemory

EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

WIN_SCORE = 1_000_000.0


class _SearchTimeout(Exception):
    """Raised internally when the search time budget is exhausted."""


class AlphaBetaAgent(BaseAgent):
    """Fast iterative-deepening Negamax + PVS + Alpha-Beta agent with mistake memory."""

    def __init__(
        self,
        name: str = "AlphaBetaAgent",
        max_depth: int = 12,
        tt_capacity: int = 200_000,
        memory: Optional[ExperienceMemory] = None,
    ) -> None:
        self.name = name
        self.max_depth = max_depth
        self.tt_capacity = tt_capacity
        self.memory = memory if memory is not None else ExperienceMemory()

        # Transposition table: key -> (depth, flag, value, best_action)
        self._tt: OrderedDict[Hashable, tuple[int, int, float, Any]] = OrderedDict()
        # Killer moves per ply: ply -> [action1, action2]
        self._killers: dict[int, list[Any]] = {}
        # History heuristic: action_repr -> score (aged between moves)
        self._history: dict[str, int] = {}
        # Countermove heuristic: prev_action_repr -> refutation action
        self._countermoves: dict[str, Any] = {}

        self._nodes = 0
        self._deadline = 0.0
        self._root_player = 1
        self._root_biases: dict[str, float] = {}
        self.last_search = SearchMetrics(engine="alpha-beta")

    def _record_search(self, started: float, completed_depth: int) -> None:
        elapsed = time.perf_counter() - started
        self.last_search = SearchMetrics(
            engine="alpha-beta",
            nodes=self._nodes,
            completed_depth=completed_depth,
            iterations=completed_depth,
            elapsed_seconds=elapsed,
        )

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        start = time.perf_counter()
        self._nodes = 0
        completed_depth = 0
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            self._record_search(start, completed_depth)
            return actions[0]

        safety_buffer = (
            min(0.15, max(0.05, time_limit * 0.05))
            if time_limit >= 0.5
            else max(0.012, time_limit * 0.15)
        )
        budget = max(0.0, time_limit - safety_buffer)
        self._deadline = start + budget
        self._root_player = state.current_player()

        ordered = state.order_actions(actions)
        root_key = state.state_key()

        # 1. Instant 1-ply win check (<1ms)
        for act in ordered:
            if time.perf_counter() >= self._deadline:
                self._record_search(start, completed_depth)
                return ordered[0]
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == self._root_player:
                self._record_search(start, completed_depth)
                return act

        # 2. Avoid known repeated mistakes when safe alternatives are available
        #    (canonicalized when ExperienceMemory uses symmetry folding).
        self._root_biases = {}
        if self.memory._table:
            batch = (
                getattr(self.memory.symmetry_fn, "canonicalize_many", None)
                if self.memory.symmetry_fn
                else None
            )
            if batch is not None:
                c_key0, c_actions = batch(root_key, ordered)
                mem_table = self.memory._table.get(self.memory._k(c_key0))
            else:
                c_key0, _ = self.memory.canonicalize(root_key, ordered[0])
                c_actions = [
                    self.memory.canonicalize(root_key, a)[1] for a in ordered
                ]
                mem_table = self.memory._table.get(self.memory._k(c_key0))

            if mem_table:
                safe_actions = []
                for a, c_act in zip(ordered, c_actions):
                    st = mem_table.get(self.memory._a(c_act))
                    if st is not None:
                        self._root_biases[self.memory._a(a)] = st.score_bias()
                    if not self.memory.is_known_mistake(root_key, a):
                        safe_actions.append(a)
                candidate_actions = safe_actions if safe_actions else ordered
            else:
                safe_actions = ordered
                candidate_actions = ordered
        else:
            safe_actions = ordered
            candidate_actions = ordered

        # 3. Root forced-defense filter: eliminate moves that allow opponent
        #    an immediate 1-ply win on the very next turn (when safe moves exist).
        non_losing: list[Any] = []
        threat_probe = getattr(state, "has_immediate_winning_move", None)
        if callable(threat_probe) and not threat_probe(-self._root_player):
            # No opponent line can become an immediate threat after our move,
            # so avoid a quadratic defense scan on large open boards.
            non_losing = candidate_actions
        else:
            for act in candidate_actions:
                if time.perf_counter() >= self._deadline:
                    break
                nxt = state.apply_action(act)
                if nxt.is_terminal():
                    non_losing.append(act)
                    continue
                opp = nxt.current_player()
                if opp == self._root_player:
                    non_losing.append(act)
                    continue
                opp_wins = False
                for opp_act in nxt.order_actions(nxt.legal_actions()):
                    if time.perf_counter() >= self._deadline:
                        break
                    after_opp = nxt.apply_action(opp_act)
                    if after_opp.is_terminal() and after_opp.winner() == opp:
                        opp_wins = True
                        break
                if not opp_wins:
                    non_losing.append(act)

        search_actions = non_losing if non_losing else candidate_actions
        if len(search_actions) == 1:
            self._record_search(start, completed_depth)
            return search_actions[0]
        # Instant <1ms Wilson-bounded opening book lookup when tactically safe
        book_move = self.memory.suggest_book_move(root_key, search_actions)
        if book_move is not None:
            self._record_search(start, completed_depth)
            return book_move

        # Prioritize proven winning opening moves from ExperienceMemory
        if self._root_biases:
            search_actions = sorted(
                search_actions,
                key=lambda a: self.memory.get_bias(root_key, a),
                reverse=True,
            )

        best_action = search_actions[0]
        best_score = -math.inf

        self._killers.clear()
        self._age_history()

        # 4. Iterative deepening to the configured depth (bounded by deadline).
        previous_score: Optional[float] = None
        for depth in range(1, self.max_depth + 1):
            if time.perf_counter() >= self._deadline:
                break
            try:
                if previous_score is None or depth <= 4:
                    cur_best_act, cur_best_val = self._search_root(
                        state, search_actions, depth, -math.inf, math.inf
                    )
                else:
                    window = max(150.0, abs(previous_score) * 0.25)
                    asp_alpha = previous_score - window
                    asp_beta = previous_score + window
                    cur_best_act, cur_best_val = self._search_root(
                        state, search_actions, depth, asp_alpha, asp_beta
                    )
                    if cur_best_val <= asp_alpha or cur_best_val >= asp_beta:
                        cur_best_act, cur_best_val = self._search_root(
                            state, search_actions, depth, -math.inf, math.inf
                        )

                best_action = cur_best_act
                best_score = cur_best_val
                previous_score = cur_best_val
                completed_depth = depth
                # Age history scores between iterative-deepening iterations
                self._age_history()
                # Re-order root actions so PV move is searched first next iteration
                if best_action in search_actions:
                    search_actions = [best_action] + [
                        a for a in search_actions if a != best_action
                    ]
                # Stop early when a forced win is found. The deadline guard in
                # _check_time preserves the last completed iteration while using
                # the full available budget for stronger play.
                if best_score >= WIN_SCORE - 1000:
                    break
            except _SearchTimeout:
                break

        self._record_search(start, completed_depth)
        return best_action

    def _store_tt(
        self,
        key: Hashable,
        depth: int,
        flag: int,
        value: float,
        best_act: Any,
    ) -> None:
        if self.tt_capacity <= 0:
            return
        old_entry = self._tt.get(key)
        if old_entry is not None:
            if depth >= old_entry[0]:
                self._tt[key] = (depth, flag, value, best_act)
            self._tt.move_to_end(key)
            return
        if len(self._tt) >= self.tt_capacity:
            # Depth-preferred eviction among the least recently used entries.
            victim_key = min(
                islice(self._tt.keys(), 16),
                key=lambda k: self._tt[k][0],
            )
            del self._tt[victim_key]
        self._tt[key] = (depth, flag, value, best_act)

    def _has_opponent_immediate_threat(
        self, state: GameState, actions: list[Any], player: int
    ) -> bool:
        """Fast 2-probe check for whether the opponent has an immediate 1-ply win."""
        for probe in actions[:2]:
            nxt = state.apply_action(probe)
            if nxt.is_terminal() or nxt.current_player() == player:
                continue
            opp = nxt.current_player()
            for opp_act in nxt.order_actions(nxt.legal_actions())[:6]:
                after_opp = nxt.apply_action(opp_act)
                if after_opp.is_terminal() and after_opp.winner() == opp:
                    return True
        return False

    def _search_child(
        self,
        nxt: GameState,
        same_player: bool,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
        prev_action: Any = None,
        allow_null: bool = True,
    ) -> float:
        if same_player:
            return self._negamax(
                nxt, depth, alpha, beta, ply, prev_action=prev_action, allow_null=allow_null
            )
        return -self._negamax(
            nxt, depth, -beta, -alpha, ply, prev_action=prev_action, allow_null=allow_null
        )

    def _quiescence(
        self,
        state: GameState,
        alpha: float,
        beta: float,
        ply: int,
        q_depth: int = 2,
    ) -> float:
        self._nodes += 1
        if (self._nodes & 63) == 0:
            self._check_time()

        player = state.current_player()
        if state.is_terminal():
            w = state.winner()
            if w == player:
                return WIN_SCORE - ply
            if w == 0 or w is None:
                return 0.0
            return -WIN_SCORE + ply

        stand_pat = state.evaluate(player)
        actions = state.order_actions(state.legal_actions())
        if not actions:
            return stand_pat

        # 1. Immediate 1-ply tactical win check
        for act in actions:
            self._check_time()
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == player:
                return WIN_SCORE - (ply + 1)

        # A threatened position is not quiet: never accept stand-pat or a
        # beta cutoff until we have searched every move that actually removes
        # the opponent's immediate win.  Earlier code inferred a block from
        # the opponent's winning action after probing only the first two
        # ordered moves; that can miss multi-threat defenses and is wrong for
        # games where actions do not map directly between players.
        threat_probe = getattr(state, "has_immediate_winning_move", None)
        if callable(threat_probe) and threat_probe(-player):
            defenses: list[Any] = []
            for act in actions:
                self._check_time()
                nxt = state.apply_action(act)
                if nxt.is_terminal():
                    if nxt.winner() != -player:
                        defenses.append(act)
                    continue
                if nxt.current_player() == player:
                    defenses.append(act)
                    continue
                next_threat_probe = getattr(nxt, "has_immediate_winning_move", None)
                if not callable(next_threat_probe) or not next_threat_probe(nxt.current_player()):
                    defenses.append(act)

            if not defenses:
                return -WIN_SCORE + ply + 2

            best_val = -math.inf
            for act in defenses:
                self._check_time()
                nxt = state.apply_action(act)
                if nxt.current_player() == player:
                    val = self._quiescence(nxt, alpha, beta, ply + 1, q_depth - 1)
                else:
                    val = -self._quiescence(nxt, -beta, -alpha, ply + 1, q_depth - 1)
                if val > best_val:
                    best_val = val
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    break
            return best_val

        # No forcing tactical continuation was found, so the position is
        # quiet and stand-pat is the quiescence value.
        return stand_pat

    def _search_root(
        self,
        state: GameState,
        actions: list[Any],
        depth: int,
        alpha: float = -math.inf,
        beta: float = math.inf,
    ) -> tuple[Any, float]:
        alpha_orig = alpha
        beta_orig = beta
        best_act = actions[0]
        best_val = -math.inf
        root_key = state.state_key()
        z_fn = getattr(state, "zobrist_hash", None)
        tt_key = z_fn() if callable(z_fn) else root_key
        cur_player = state.current_player()

        for index, act in enumerate(actions):
            self._check_time()
            nxt = state.apply_action(act)
            same_player = nxt.current_player() == cur_player
            if index == 0:
                if same_player:
                    val = self._negamax(nxt, depth - 1, alpha, beta, 1)
                else:
                    val = -self._negamax(nxt, depth - 1, -beta, -alpha, 1)
            elif same_player:
                null_beta = min(beta, math.nextafter(alpha, math.inf))
                val = self._negamax(nxt, depth - 1, alpha, null_beta, 1)
                if alpha < val < beta:
                    val = self._negamax(nxt, depth - 1, alpha, beta, 1)
            else:
                null_alpha = min(beta, math.nextafter(alpha, math.inf))
                val = -self._negamax(nxt, depth - 1, -null_alpha, -alpha, 1)
                if alpha < val < beta:
                    val = -self._negamax(nxt, depth - 1, -beta, -alpha, 1)

            # Pure tie-breaker bias only inside valid window (never overrides real eval delta)
            if self._root_biases and alpha_orig < val < beta_orig:
                val += self._root_biases.get(repr(act), 0.0) * 0.0001

            if val > best_val:
                best_val = val
                best_act = act
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break

        if best_val <= alpha_orig:
            flag = UPPERBOUND
        elif best_val >= beta_orig:
            flag = LOWERBOUND
        else:
            flag = EXACT

        if hasattr(state, "tt_key"):
            tt_key = state.tt_key()
        else:
            z_fn = getattr(state, "zobrist_hash", None)
            tt_key = z_fn() if callable(z_fn) else root_key
        self._store_tt(tt_key, depth, flag, best_val, best_act)
        return best_act, best_val

    def _negamax(
        self,
        state: GameState,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
        prev_action: Any = None,
        allow_null: bool = True,
    ) -> float:
        self._nodes += 1
        if (self._nodes & 63) == 0:
            self._check_time()

        player = state.current_player()

        if state.is_terminal():
            w = state.winner()
            if w == player:
                return WIN_SCORE - ply
            if w == 0 or w is None:
                return 0.0
            return -WIN_SCORE + ply

        if depth <= 0:
            if (self._deadline - time.perf_counter()) < 0.03:
                return state.evaluate(player)
            return self._quiescence(state, alpha, beta, ply, q_depth=2)

        # Mate-distance pruning: never search beyond an already-found shorter mate
        alpha = max(alpha, -WIN_SCORE + ply)
        beta = min(beta, WIN_SCORE - ply - 1)
        if alpha >= beta:
            return alpha

        alpha_orig = alpha
        beta_orig = beta
        if hasattr(state, "tt_key"):
            key = state.tt_key()
        else:
            z_fn = getattr(state, "zobrist_hash", None)
            key = z_fn() if callable(z_fn) else state.state_key()
        tt_entry = self._tt.get(key)
        tt_move = None
        if tt_entry is not None:
            self._tt.move_to_end(key)
            tt_depth, tt_flag, tt_val, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == EXACT:
                    return tt_val
                if tt_flag == LOWERBOUND:
                    alpha = max(alpha, tt_val)
                elif tt_flag == UPPERBOUND:
                    beta = min(beta, tt_val)
                if alpha >= beta:
                    return tt_val

        actions = self._order_moves(
            state, state.legal_actions(), tt_move, ply, prev_action, depth=depth
        )
        if not actions:
            return state.evaluate(player)

        non_mate_window = (
            abs(alpha) < WIN_SCORE - 10_000 and abs(beta) < WIN_SCORE - 10_000
        )
        is_pv = (beta - alpha) > 1e-6
        has_opp_threat = getattr(state, "has_immediate_winning_move", lambda _: False)(-player)

        extension = 0
        if ply < 24 and (len(actions) == 1 or (has_opp_threat and depth <= 4)):
            extension = 1

        static_eval: Optional[float] = None
        in_threat: Optional[bool] = None

        # Reverse Futility Pruning (depth <= 2)
        if depth <= 2 and non_mate_window and extension == 0 and not has_opp_threat and len(actions) >= 3:
            static_eval = state.evaluate(player)
            margin = 120.0 * depth
            if static_eval - margin >= beta:
                in_threat = self._has_opponent_immediate_threat(state, actions, player)
                if not in_threat:
                    return static_eval - margin

        # Null-Move Pruning (R=2, depth >= 3, zugzwang guard len(actions) >= 5)
        if (
            allow_null
            and not is_pv
            and not has_opp_threat
            and depth >= 3
            and non_mate_window
            and len(actions) >= 5
            and hasattr(state, "_player")
        ):
            if static_eval is None:
                static_eval = state.evaluate(player)
            if static_eval >= beta and abs(static_eval) < WIN_SCORE - 10_000:
                if in_threat is None:
                    in_threat = self._has_opponent_immediate_threat(state, actions, player)
                if not in_threat:
                    null_state = copy.copy(state)
                    null_state._player = -player  # type: ignore[attr-defined]
                    if hasattr(null_state, "_legal_cache"):
                        null_state._legal_cache = None  # type: ignore[attr-defined]
                    null_val = -self._negamax(
                        null_state,
                        depth - 1 - 2,
                        -beta,
                        -beta + 1.0,
                        ply + 1,
                        prev_action=None,
                        allow_null=False,
                    )
                    if null_val >= beta:
                        return beta

        # Forward Futility Pruning eligibility for quiet moves at depth <= 2
        futility_prune = False
        if depth <= 2 and non_mate_window and extension == 0 and not has_opp_threat and len(actions) >= 3:
            if static_eval is None:
                static_eval = state.evaluate(player)
            margin = 120.0 * depth
            if static_eval + margin <= alpha:
                futility_prune = True

        killers = self._killers.get(ply, ())
        best_val = -math.inf
        best_act = actions[0]
        next_depth = depth - 1 + extension

        for index, act in enumerate(actions):
            nxt = state.apply_action(act)
            same_player = nxt.current_player() == player
            is_quiet = (tt_move is None or act != tt_move) and (act not in killers)
            if futility_prune and index >= 1 and is_quiet and not nxt.is_terminal():
                continue

            if index == 0:
                val = self._search_child(
                    nxt, same_player, next_depth, alpha, beta, ply + 1, act
                )
            else:
                use_lmr = depth >= 3 and index >= 4 and is_quiet and extension == 0
                search_depth = max(0, next_depth - 1) if use_lmr else next_depth
                null_beta = min(beta, math.nextafter(alpha, math.inf))
                val = self._search_child(
                    nxt, same_player, search_depth, alpha, null_beta, ply + 1, act
                )
                if use_lmr and val > alpha:
                    val = self._search_child(
                        nxt, same_player, next_depth, alpha, null_beta, ply + 1, act
                    )
                if alpha < val < beta:
                    val = self._search_child(
                        nxt, same_player, next_depth, alpha, beta, ply + 1, act
                    )

            if val > best_val:
                best_val = val
                best_act = act
            if val > alpha:
                alpha = val
            if alpha >= beta:
                self._record_killer(ply, act)
                self._record_history(act, depth)
                if prev_action is not None:
                    self._countermoves[repr(prev_action)] = act
                break

        if best_val <= alpha_orig:
            flag = UPPERBOUND
        elif best_val >= beta_orig:
            flag = LOWERBOUND
        else:
            flag = EXACT

        self._store_tt(key, depth, flag, best_val, best_act)
        return best_val

    def _order_moves(
        self,
        state: GameState,
        actions: list[Any],
        tt_move: Any,
        ply: int,
        prev_action: Any = None,
        depth: int = 0,
    ) -> list[Any]:
        ordered = state.order_actions(actions)
        killers = self._killers.get(ply, ())
        counter = self._countermoves.get(repr(prev_action)) if prev_action is not None else None
        history = self._history
        tt_moves: list[Any] = []
        killer_moves: list[Any] = []
        counter_moves: list[Any] = []
        remaining: list[Any] = []
        for action in ordered:
            if tt_move is not None and action == tt_move:
                tt_moves.append(action)
            elif action in killers:
                killer_moves.append(action)
            elif counter is not None and action == counter:
                counter_moves.append(action)
            else:
                remaining.append(action)

        use_mem_tiebreak = depth <= 2 and len(self.memory) > 0
        if history or use_mem_tiebreak:
            state_key = state.state_key() if use_mem_tiebreak else None
            remaining.sort(
                key=lambda action: (
                    history.get(repr(action), 0),
                    self.memory.get_bias(state_key, action) if use_mem_tiebreak else 0.0,
                ),
                reverse=True,
            )
        combined = tt_moves + killer_moves + counter_moves + remaining
        # Progressive move-beam cap on giant branching internal nodes (e.g. 9x9 Gomoku)
        if ply > 0 and len(combined) > 26:
            return combined[:22]
        return combined

    def _age_history(self) -> None:
        if not self._history:
            return
        for k in list(self._history.keys()):
            self._history[k] >>= 1
            if self._history[k] == 0:
                del self._history[k]

    def _record_killer(self, ply: int, action: Any) -> None:
        slots = self._killers.setdefault(ply, [])
        if action not in slots:
            slots.insert(0, action)
            if len(slots) > 2:
                slots.pop()

    def _record_history(self, action: Any, depth: int) -> None:
        k = repr(action)
        self._history[k] = self._history.get(k, 0) + depth * depth

    def _check_time(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise _SearchTimeout()

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
