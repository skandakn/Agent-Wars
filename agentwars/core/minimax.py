"""Iterative-deepening Alpha-Beta + PVS search engine with TT, killers, and memory."""

from __future__ import annotations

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

        safety_buffer = min(0.15, max(0.05, time_limit * 0.05))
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

        # 2. Avoid known repeated mistakes when safe alternatives are available.
        safe_actions = [
            a for a in ordered if not self.memory.is_known_mistake(root_key, a)
        ]
        candidate_actions = safe_actions if safe_actions else ordered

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

        search_actions = non_losing if non_losing else (
            ordered if safe_actions else candidate_actions
        )
        if len(search_actions) == 1:
            self._record_search(start, completed_depth)
            return search_actions[0]

        # Instant <1ms Wilson-bounded opening book lookup when tactically safe
        book_move = self.memory.suggest_book_move(root_key, search_actions)
        if book_move is not None:
            self._record_search(start, completed_depth)
            return book_move

        # Prioritize proven winning opening moves from ExperienceMemory
        search_actions = sorted(
            search_actions,
            key=lambda a: self.memory.get_bias(root_key, a),
            reverse=True,
        )

        best_action = search_actions[0]
        best_score = -math.inf

        self._killers.clear()
        if self._history:
            for k in list(self._history.keys()):
                self._history[k] >>= 1
                if self._history[k] == 0:
                    del self._history[k]

        # 4. Iterative deepening with graduated aspiration (150 -> 450 -> inf) & EBF time-stop
        previous_score: Optional[float] = None
        prev_iter_elapsed = 0.0
        prev_iter_nodes = 0
        ebf = 2.5
        for depth in range(1, self.max_depth + 1):
            now = time.perf_counter()
            remaining = self._deadline - now
            if remaining <= 0.0:
                break
            if depth >= 5 and prev_iter_elapsed > 0.01 and (prev_iter_elapsed * ebf) > (remaining * 0.85):
                break
            iter_t0 = now
            iter_n0 = self._nodes
            try:
                if previous_score is None or depth <= 4:
                    cur_best_act, cur_best_val = self._search_root(
                        state, search_actions, depth, -math.inf, math.inf
                    )
                else:
                    w1 = max(150.0, abs(previous_score) * 0.20)
                    asp_alpha = previous_score - w1
                    asp_beta = previous_score + w1
                    cur_best_act, cur_best_val = self._search_root(
                        state, search_actions, depth, asp_alpha, asp_beta
                    )
                    if cur_best_val <= asp_alpha or cur_best_val >= asp_beta:
                        w2 = max(450.0, abs(previous_score) * 0.50)
                        asp_alpha2 = previous_score - w2
                        asp_beta2 = previous_score + w2
                        cur_best_act, cur_best_val = self._search_root(
                            state, search_actions, depth, asp_alpha2, asp_beta2
                        )
                        if cur_best_val <= asp_alpha2 or cur_best_val >= asp_beta2:
                            cur_best_act, cur_best_val = self._search_root(
                                state, search_actions, depth, -math.inf, math.inf
                            )

                iter_elapsed = time.perf_counter() - iter_t0
                iter_nodes = max(1, self._nodes - iter_n0)
                if prev_iter_nodes > 0:
                    measured_ebf = max(1.5, min(8.0, iter_nodes / prev_iter_nodes))
                    ebf = 0.5 * ebf + 0.5 * measured_ebf
                prev_iter_elapsed = iter_elapsed
                prev_iter_nodes = iter_nodes

                best_action = cur_best_act
                best_score = cur_best_val
                previous_score = cur_best_val
                completed_depth = depth
                # Re-order root actions so PV move is searched first next iteration
                if best_action in search_actions:
                    search_actions = [best_action] + [
                        a for a in search_actions if a != best_action
                    ]
                # Stop early if a forced win is found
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
            return self._negamax(nxt, depth, alpha, beta, ply, prev_action, allow_null)
        return -self._negamax(nxt, depth, -beta, -alpha, ply, prev_action, allow_null)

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
        if q_depth <= 0:
            return stand_pat

        actions = state.order_actions(state.legal_actions())
        if not actions:
            return stand_pat

        # 1. Immediate 1-ply tactical win check
        for act in actions:
            self._check_time()
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == player:
                return WIN_SCORE - (ply + 1)

        if stand_pat >= beta:
            return stand_pat

        # 2. Detect opponent 1-ply winning threats and extend on forced blocking moves
        threat_moves: list[Any] = []
        seen_threats: set[Any] = set()
        for probe in actions[:2]:
            self._check_time()
            nxt = state.apply_action(probe)
            if nxt.is_terminal() or nxt.current_player() == player:
                continue
            opp = nxt.current_player()
            for opp_act in nxt.order_actions(nxt.legal_actions()):
                self._check_time()
                # In gravity-drop games (Connect-K), probe == opp_act means our own
                # probe created the threat above itself — not a pre-existing threat.
                if opp_act == probe:
                    continue
                after_opp = nxt.apply_action(opp_act)
                if after_opp.is_terminal() and after_opp.winner() == opp:
                    if opp_act in actions and opp_act not in seen_threats:
                        seen_threats.add(opp_act)
                        threat_moves.append(opp_act)
                    break

        if not threat_moves:
            return stand_pat

        best_val = -math.inf
        for block_act in threat_moves:
            self._check_time()
            nxt = state.apply_action(block_act)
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
            if alpha_orig < val < beta_orig:
                val += self.memory.get_bias(root_key, act) * 0.0001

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

        # Mate-distance pruning: once a forced mate in N plies is found, prune slower lines
        alpha = max(alpha, -WIN_SCORE + ply)
        beta = min(beta, WIN_SCORE - ply - 1)
        if alpha >= beta:
            return alpha

        if depth <= 0:
            return self._quiescence(state, alpha, beta, ply, q_depth=2)

        alpha_orig = alpha
        beta_orig = beta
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

        actions = self._order_moves(state, state.legal_actions(), tt_move, ply, prev_action)
        if not actions:
            return state.evaluate(player)

        is_pv = (beta - alpha) > 1e-6
        has_opp_threat = getattr(state, "has_immediate_winning_move", lambda _: False)(-player)

        # Forced-reply / singular extension (+1 ply) when only 1 move exists or
        # when defending against an immediate opponent winning threat.
        extension = 0
        if ply < 24 and (len(actions) == 1 or (has_opp_threat and depth <= 4)):
            extension = 1

        # Futility / Razoring at shallow non-PV frontier nodes (guarded against threats/mate)
        if (
            not is_pv
            and not has_opp_threat
            and extension == 0
            and depth <= 2
            and abs(alpha) < WIN_SCORE - 1000
        ):
            static_eval = state.evaluate(player)
            margin = 600.0 if depth == 1 else 1200.0
            if static_eval + margin <= alpha:
                q_val = self._quiescence(state, alpha, beta, ply, q_depth=1)
                if q_val <= alpha:
                    return q_val

        # Null-Move Pruning (depth >= 3, R=2) on non-PV, non-zugzwang nodes with verification
        if (
            allow_null
            and not is_pv
            and not has_opp_threat
            and depth >= 3
            and ply >= 1
            and len(actions) >= 6
            and abs(beta) < WIN_SCORE - 1000
            and getattr(state, "consecutive_passes", 0) == 0
        ):
            if state.evaluate(player) >= beta:
                try:
                    null_state = state.apply_action(-1)
                except (ValueError, TypeError):
                    null_state = None
                if (
                    null_state is not None
                    and not null_state.is_terminal()
                    and null_state.current_player() == -player
                ):
                    null_beta = min(beta, math.nextafter(beta, -math.inf))
                    null_val = -self._negamax(
                        null_state,
                        depth - 3,
                        -beta,
                        -null_beta,
                        ply + 1,
                        None,
                        allow_null=False,
                    )
                    if null_val >= beta:
                        verify = self._negamax(
                            state,
                            depth - 2,
                            null_beta,
                            beta,
                            ply,
                            prev_action,
                            allow_null=False,
                        )
                        if verify >= beta:
                            return verify

        killers = self._killers.get(ply, ())
        best_val = -math.inf
        best_act = actions[0]
        next_depth = depth - 1 + extension

        for index, act in enumerate(actions):
            nxt = state.apply_action(act)
            same_player = nxt.current_player() == player
            if index == 0:
                val = self._search_child(
                    nxt, same_player, next_depth, alpha, beta, ply + 1, act
                )
            else:
                is_quiet = (tt_move is None or act != tt_move) and (act not in killers)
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

        if history:
            remaining.sort(
                key=lambda action: history.get(repr(action), 0), reverse=True
            )
        return tt_moves + killer_moves + counter_moves + remaining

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
