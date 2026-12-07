"""Time-budgeted Monte Carlo Tree Search (MCTS) with RAVE/AMAF & Progressive Widening."""

from __future__ import annotations

import math
import random
import time
from typing import Any, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.memory import ExperienceMemory
from agentwars.core.metrics import SearchMetrics


class _MCTSNode:
    __slots__ = (
        "state",
        "parent",
        "action",
        "player_who_moved",
        "children",
        "untried_actions",
        "wins",
        "visits",
        "amaf_wins",
        "amaf_visits",
    )

    def __init__(
        self,
        state: GameState,
        parent: Optional[_MCTSNode] = None,
        action: Any = None,
        player_who_moved: Optional[int] = None,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.player_who_moved = player_who_moved
        self.children: list[_MCTSNode] = []
        self.untried_actions: list[Any] = (
            []
            if state.is_terminal()
            else list(reversed(state.order_actions(state.legal_actions())))
        )
        self.wins: float = 0.0
        self.visits: int = 0
        self.amaf_wins: dict[str, float] = {}
        self.amaf_visits: dict[str, int] = {}

    def ucb_rave_select(self, exploration: float, rave_k: float = 300.0) -> _MCTSNode:
        log_n = math.log(max(1, self.visits))

        def _score(child: _MCTSNode) -> float:
            q_val = child.wins / child.visits
            u_val = exploration * math.sqrt(log_n / child.visits)
            ak = repr(child.action)
            a_n = self.amaf_visits.get(ak, 0)
            if a_n > 0:
                q_amaf = self.amaf_wins[ak] / a_n
                beta = a_n / (child.visits + a_n + (child.visits * a_n) / rave_k)
                return (1.0 - beta) * q_val + beta * q_amaf + u_val
            return q_val + u_val

        return max(self.children, key=_score)

    ucb1_select = ucb_rave_select


class MCTSAgent(BaseAgent):
    """RAVE/AMAF + Progressive Widening MCTS agent for high-branching games."""

    def __init__(
        self,
        name: str = "MCTSAgent",
        exploration: float = 1.414,
        rollout_depth: int = 40,
        rave_equiv: float = 300.0,
        pw_coeff: float = 2.0,
        pw_alpha: float = 0.5,
        memory: Optional[ExperienceMemory] = None,
        seed: Optional[int] = None,
        pw_c: Optional[float] = None,
        rave_k: Optional[float] = None,
    ) -> None:
        self.name = name
        self.exploration = exploration
        self.rollout_depth = rollout_depth
        self.rave_k = rave_k if rave_k is not None else rave_equiv
        self.rave_equiv = self.rave_k
        self.pw_c = pw_c if pw_c is not None else pw_coeff
        self.pw_coeff = self.pw_c
        self.pw_alpha = pw_alpha
        self.memory = memory if memory is not None else ExperienceMemory()
        self._rng = random.Random(seed)
        self.last_search = SearchMetrics(engine="mcts")

    def _record_search(self, started: float, iterations: int) -> None:
        elapsed = time.perf_counter() - started
        self.last_search = SearchMetrics(
            engine="mcts",
            iterations=iterations,
            elapsed_seconds=elapsed,
        )

    def _pw_limit(self, visits: int) -> int:
        return max(2, int(self.pw_c * (max(1, visits) ** self.pw_alpha)))

    def choose_action(
        self,
        state: GameState,
        valid_actions: Optional[list[Any]] = None,
        time_limit: float = 3.5,
    ) -> Any:
        started = time.perf_counter()
        iterations = 0
        actions = list(valid_actions) if valid_actions is not None else state.legal_actions()
        if not actions:
            raise ValueError("No valid actions available")
        if len(actions) == 1:
            self._record_search(started, iterations)
            return actions[0]

        safety_buffer = min(0.15, max(0.05, time_limit * 0.05))
        deadline = started + max(0.0, time_limit - safety_buffer)
        root_player = state.current_player()
        root_key = state.state_key()

        # Immediate 1-ply win check
        for act in state.order_actions(actions):
            if time.perf_counter() >= deadline:
                self._record_search(started, iterations)
                return actions[0]
            nxt = state.apply_action(act)
            if nxt.is_terminal() and nxt.winner() == root_player:
                self._record_search(started, iterations)
                return act

        root = _MCTSNode(state=state)

        # 1. Filter out known fatal mistakes if safe alternatives exist
        safe = [a for a in root.untried_actions if not self.memory.is_known_mistake(root_key, a)]
        if safe:
            root.untried_actions = safe

        # 2. Root forced-defense filter: eliminate moves allowing immediate 1-ply opponent win
        if len(root.untried_actions) > 1:
            non_losing = []
            for act in root.untried_actions:
                if time.perf_counter() >= deadline:
                    break
                nxt = state.apply_action(act)
                if nxt.is_terminal() or nxt.current_player() == root_player:
                    non_losing.append(act)
                    continue
                opp = nxt.current_player()
                opp_wins = False
                for opp_act in nxt.order_actions(nxt.legal_actions()):
                    if time.perf_counter() >= deadline:
                        break
                    after = nxt.apply_action(opp_act)
                    if after.is_terminal() and after.winner() == opp:
                        opp_wins = True
                        break
                if not opp_wins:
                    non_losing.append(act)
            if non_losing:
                root.untried_actions = non_losing
                if len(root.untried_actions) == 1:
                    self._record_search(started, iterations)
                    return root.untried_actions[0]

        while time.perf_counter() < deadline:
            iterations += 1
            node = root
            tree_moves: list[tuple[int, str]] = []

            # 1. Selection with Progressive Widening + UCB-RAVE
            while node.children:
                if node.untried_actions and len(node.children) < self._pw_limit(node.visits):
                    break
                node = node.ucb_rave_select(self.exploration, self.rave_k)
                if node.player_who_moved is not None:
                    tree_moves.append((node.player_who_moved, repr(node.action)))

            # 2. Expansion
            if node.untried_actions and len(node.children) < self._pw_limit(node.visits):
                act = node.untried_actions.pop()
                mover = node.state.current_player()
                nxt_state = node.state.apply_action(act)
                child = _MCTSNode(
                    state=nxt_state,
                    parent=node,
                    action=act,
                    player_who_moved=mover,
                )
                node.children.append(child)
                node = child
                tree_moves.append((mover, repr(act)))

            # 3. Rollout (1-ply win/block + heuristic-weighted simulation)
            winner, rollout_moves = self._simulate_with_trace(node.state, root_player, deadline)

            # 4. Backpropagation (standard + AMAF/RAVE)
            all_moves = tree_moves + rollout_moves
            cur: Optional[_MCTSNode] = node
            # Walk up from leaf to root; accumulate AMAF moves seen below `cur`
            depth_idx = len(tree_moves)
            while cur is not None:
                cur.visits += 1
                if cur.player_who_moved is not None:
                    if winner == cur.player_who_moved:
                        cur.wins += 1.0
                    elif winner == 0 or winner is None:
                        cur.wins += 0.5

                # Update AMAF stats for moves played by `cur`'s active player below `cur`
                if cur.children:
                    active_pl = cur.state.current_player()
                    reward = (
                        1.0
                        if winner == active_pl
                        else (0.5 if (winner == 0 or winner is None) else 0.0)
                    )
                    seen_acts: set[str] = set()
                    for pl, ak in all_moves[depth_idx:]:
                        if pl == active_pl and ak not in seen_acts:
                            seen_acts.add(ak)
                            cur.amaf_visits[ak] = cur.amaf_visits.get(ak, 0) + 1
                            cur.amaf_wins[ak] = cur.amaf_wins.get(ak, 0.0) + reward

                depth_idx -= 1
                cur = cur.parent

        if not root.children:
            self._record_search(started, iterations)
            return actions[0]

        # Select most visited child (with gentle ExperienceMemory tie-breaker)
        best_child = max(
            root.children,
            key=lambda c: c.visits + self.memory.get_bias(root_key, c.action) * 0.01,
        )
        self._record_search(started, iterations)
        return best_child.action

    def _simulate(
        self,
        state: GameState,
        root_player: int,
        deadline: float = math.inf,
    ) -> Optional[int]:
        winner, _ = self._simulate_with_trace(state, root_player, deadline)
        return winner

    def _simulate_with_trace(
        self,
        state: GameState,
        root_player: int,
        deadline: float = math.inf,
    ) -> tuple[Optional[int], list[tuple[int, str]]]:
        cur = state
        steps = 0
        trace: list[tuple[int, str]] = []

        while not cur.is_terminal() and steps < self.rollout_depth:
            if time.perf_counter() >= deadline:
                break
            legal = cur.legal_actions()
            if not legal:
                break
            cur_player = cur.current_player()
            if steps == 0 or len(legal) <= 6:
                candidates = cur.order_actions(legal)[:6]
            else:
                candidates = self._rng.sample(legal, 6)

            # 1-ply immediate win check
            chosen_action = None
            nxt_cache: list[tuple[Any, GameState]] = []
            for action in candidates:
                if time.perf_counter() >= deadline:
                    break
                nxt = cur.apply_action(action)
                if nxt.is_terminal() and nxt.winner() == cur_player:
                    chosen_action = action
                    break
                nxt_cache.append((action, nxt))

            if time.perf_counter() >= deadline:
                break

            # 1-ply opponent-win blocking check
            if chosen_action is None and len(nxt_cache) >= 2:
                legal_set = set(legal)
                for _, probe_nxt in nxt_cache[:2]:
                    if probe_nxt.is_terminal() or probe_nxt.current_player() == cur_player:
                        continue
                    opp = probe_nxt.current_player()
                    opp_moves = probe_nxt.order_actions(probe_nxt.legal_actions())[:6]
                    for opp_act in opp_moves:
                        if time.perf_counter() >= deadline:
                            break
                        after_opp = probe_nxt.apply_action(opp_act)
                        if after_opp.is_terminal() and after_opp.winner() == opp:
                            if opp_act in legal_set:
                                chosen_action = opp_act
                            break
                    if chosen_action is not None:
                        break

            if time.perf_counter() >= deadline:
                break

            # Heuristic-weighted move selection when no tactical win/block
            if chosen_action is None:
                if hasattr(self._rng, "random") and len(nxt_cache) > 1 and self._rng.random() < 0.8:
                    chosen_action = max(
                        nxt_cache[:3],
                        key=lambda pair: pair[1].evaluate(cur_player),
                    )[0]
                else:
                    chosen_action = self._rng.choice(candidates)

            trace.append((cur_player, repr(chosen_action)))
            cur = cur.apply_action(chosen_action)
            steps += 1

        if cur.is_terminal():
            return cur.winner(), trace

        # Heuristic cutoff if rollout depth reached
        score = cur.evaluate(root_player)
        if score > 0:
            return root_player, trace
        if score < 0:
            return -root_player, trace
        return 0, trace

    def on_game_end(
        self,
        history: list[tuple[Hashable, Any, int]],
        winner: Optional[int],
        my_player: int,
    ) -> None:
        self.memory.record_game(history, winner, my_player)
