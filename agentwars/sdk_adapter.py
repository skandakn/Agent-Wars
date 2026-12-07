"""Drop-in SDK adapter for AgentWars 2026 competition day.

Tomorrow when the SDK is revealed:
1. Implement `parse_state(raw_state) -> GameState` for the announced game.
2. Point the SDK's `play(state, valid_actions)` callback to `CompetitionRunner.play(...)`.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Hashable, Optional

from agentwars.core.base import BaseAgent, GameState
from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.core.memory import ExperienceMemory

logger = logging.getLogger("agentwars.sdk")

_SENSITIVE_KEYS = {"token", "access_token", "api_token", "api_key", "secret", "password", "authorization", "credential"}


def _redact_sensitive(value: Any, depth: int = 0) -> Any:
    """Copy SDK payloads while removing credential-like fields before logging."""
    if depth >= 12:
        return "<maximum nesting reached>"
    if isinstance(value, dict):
        redacted = {}
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in _SENSITIVE_KEYS or any(
                marker in normalized for marker in ("api_key", "token", "password", "secret", "authorization")
            ):
                redacted[key] = "<redacted>"
            else:
                redacted[key] = _redact_sensitive(child, depth + 1)
        return redacted
    if isinstance(value, (list, tuple)):
        return [_redact_sensitive(item, depth + 1) for item in value[:10000]]
    return value


def _decode_external_action(ext_action: Any, rows: int, cols: int) -> Any:
    """Decode external SDK action ((r, c), {'row': r, 'col': c}, 'a1', 'r,c', 'pass') to internal."""
    if isinstance(ext_action, int) and not isinstance(ext_action, bool):
        return ext_action
    if isinstance(ext_action, (tuple, list)) and len(ext_action) == 2:
        r, c = ext_action
        if isinstance(r, int) and isinstance(c, int) and cols > 0 and 0 <= r < rows and 0 <= c < cols:
            return r * cols + c
    if isinstance(ext_action, dict):
        r = ext_action.get("row", ext_action.get("r", ext_action.get("y")))
        c = ext_action.get("col", ext_action.get("c", ext_action.get("x")))
        if isinstance(r, int) and isinstance(c, int) and cols > 0 and 0 <= r < rows and 0 <= c < cols:
            return r * cols + c
    if isinstance(ext_action, str):
        s = ext_action.strip().lower()
        if s in ("pass", "-1", "none"):
            return -1
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            return int(s)
        for sep in (",", " "):
            if sep in s:
                parts = [p.strip() for p in s.split(sep) if p.strip()]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    r, c = int(parts[0]), int(parts[1])
                    if cols > 0 and 0 <= r < rows and 0 <= c < cols:
                        return r * cols + c
        if len(s) >= 2 and "a" <= s[0] <= "z" and s[1:].isdigit():
            c = ord(s[0]) - ord("a")
            r = int(s[1:]) - 1
            if cols > 0 and 0 <= r < rows and 0 <= c < cols:
                return r * cols + c
    return ext_action


def _build_action_codec(
    state: GameState, valid_actions: list[Any]
) -> tuple[list[Any], dict[Any, Any], dict[Any, Any]]:
    """Map external valid_actions <-> internal state actions when formats differ."""
    legal = state.legal_actions()
    if legal:
        try:
            legal_set = set(legal)
            if all(a in legal_set for a in valid_actions):
                identity = {a: a for a in valid_actions}
                return list(valid_actions), identity, identity
        except TypeError:
            pass

    rows = getattr(state, "rows", getattr(state, "size", 0))
    cols = getattr(state, "cols", getattr(state, "size", 0))
    internal_valid: list[Any] = []
    int_to_ext: dict[Any, Any] = {}
    ext_to_int: dict[Any, Any] = {}

    for idx, ext_act in enumerate(valid_actions):
        dec = _decode_external_action(ext_act, rows, cols)
        if dec not in int_to_ext:
            internal_valid.append(dec)
            int_to_ext[dec] = ext_act
        try:
            ext_to_int[ext_act] = dec
        except TypeError:
            ext_to_int[idx] = dec

    return internal_valid, int_to_ext, ext_to_int


class CompetitionRunner:
    """Crash-proof wrapper around any BaseAgent for live competition matches."""

    def __init__(
        self,
        parser: Callable[[Any], GameState],
        agent: Optional[BaseAgent] = None,
        memory_path: str = "data/live_memory.json",
        time_limit: float = 3.4,
        hard_timeout_slack: float = 0.25,
        my_player: int = 1,
        match_log_dir: Optional[str | Path] = "data/match_logs",
    ) -> None:
        self.parser = parser
        agent_mem = getattr(agent, "memory", None) if agent is not None else None
        self.memory = agent_mem if isinstance(agent_mem, ExperienceMemory) else ExperienceMemory(memory_path)
        self.agent = agent if agent is not None else HybridPortfolioAgent(memory=self.memory)
        self.time_limit = time_limit
        self.hard_timeout_slack = hard_timeout_slack
        self.my_player = my_player
        self.match_log_dir = Path(match_log_dir) if match_log_dir is not None else None
        self.last_match_log_path: Optional[Path] = None
        self._history: list[tuple[Hashable, Any, int]] = []
        self._turn_logs: list[dict[str, Any]] = []
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="agentwars-play"
        )
        self._busy_lock = threading.Lock()

    def reset_match(self, my_player: int = 1) -> None:
        self.my_player = my_player
        self._history = []
        self._turn_logs = []
        logger.info("Match reset | my_player=%s", my_player)

    def _compute_turn_budget(self, valid_actions: list[Any]) -> float:
        """Allocate adaptive per-turn search budget based on branching factor."""
        n_actions = len(valid_actions)
        if n_actions <= 1:
            return 0.0
        if n_actions == 2:
            return min(self.time_limit, max(0.05, self.time_limit * 0.4))
        if n_actions <= 4:
            return min(self.time_limit, max(0.05, self.time_limit * 0.7))
        return self.time_limit

    def _record_turn_log(
        self,
        raw_state: Any,
        valid_actions: list[Any],
        action: Any,
        player: int,
        elapsed_ms: float,
    ) -> None:
        self._turn_logs.append(
            {
                "state": _redact_sensitive(raw_state),
                "raw_state": _redact_sensitive(raw_state),
                "valid_actions": list(valid_actions),
                "action": action,
                "player": player,
                "elapsed_ms": round(elapsed_ms, 3),
            }
        )

    def _decide(
        self, raw_state: Any, valid_actions: list[Any], turn_budget: float
    ) -> tuple[Any, Any, Optional[Hashable], int]:
        try:
            state = self.parser(raw_state)
            internal_valid, int_to_ext, _ = _build_action_codec(state, valid_actions)
            internal_action = self.agent.choose_action(
                state, valid_actions=internal_valid, time_limit=turn_budget
            )
            external_action = int_to_ext.get(internal_action, valid_actions[0])
            return external_action, internal_action, state.state_key(), state.current_player()
        finally:
            self._busy_lock.release()

    def play(self, raw_state: Any, valid_actions: list[Any]) -> Any:
        """Safe entry point to wire directly into the competition SDK's play()."""
        if not valid_actions:
            return None

        t0 = time.perf_counter()
        fallback = valid_actions[0]

        # Instant return on forced single-action turns (no search overhead)
        if len(valid_actions) == 1:
            player = self.my_player
            try:
                state = self.parser(raw_state)
                player = state.current_player()
                self._history.append((state.state_key(), fallback, player))
            except Exception as exc:
                logger.debug("Parser skipped on forced single move: %s", exc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_turn_log(raw_state, valid_actions, fallback, player, elapsed_ms)
            logger.info(
                "Turn complete (forced) | move=%r | elapsed_ms=%.2f",
                fallback,
                elapsed_ms,
            )
            return fallback

        turn_budget = self._compute_turn_budget(valid_actions)

        if not self._busy_lock.acquire(blocking=False):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning(
                "Previous search still unwinding; returning instant fallback=%r",
                fallback,
            )
            self._record_turn_log(
                raw_state, valid_actions, fallback, self.my_player, elapsed_ms
            )
            return fallback

        submitted = False
        try:
            future = self._executor.submit(
                self._decide, raw_state, valid_actions, turn_budget
            )
            submitted = True
            try:
                action, internal_action, state_key, player = future.result(
                    timeout=max(0.05, turn_budget + self.hard_timeout_slack)
                )
            except concurrent.futures.TimeoutError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.error(
                    "Hard timeout exceeded (%.1f ms); returning fallback=%r",
                    elapsed_ms,
                    fallback,
                )
                self._record_turn_log(
                    raw_state, valid_actions, fallback, self.my_player, elapsed_ms
                )
                return fallback

            if action not in valid_actions:
                logger.warning(
                    "Agent returned invalid action %r (valid=%r); falling back to %r",
                    action,
                    valid_actions,
                    fallback,
                )
                action = fallback
                internal_action = fallback

            if state_key is not None:
                self._history.append((state_key, internal_action, player))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_turn_log(raw_state, valid_actions, action, player, elapsed_ms)
            logger.info(
                "Turn complete | move=%r | elapsed_ms=%.2f | budget_s=%.2f",
                action,
                elapsed_ms,
                turn_budget,
            )
            return action
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.exception(
                "Error in play() after %.1f ms; returning fallback=%r: %s",
                elapsed_ms,
                fallback,
                exc,
            )
            self._record_turn_log(
                raw_state, valid_actions, fallback, self.my_player, elapsed_ms
            )
            return fallback
        finally:
            if not submitted:
                self._busy_lock.release()

    def _write_match_log(self, winner: Optional[int]) -> Optional[Path]:
        if self.match_log_dir is None or not self._turn_logs:
            return None
        try:
            self.match_log_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            log_path = self.match_log_dir / f"{ts}.jsonl"
            payload = {
                "my_player": self.my_player,
                "winner": winner,
                "turns": [
                    {**turn, "winner": winner}
                    for turn in self._turn_logs
                ],
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, default=str) + "\n")
            self.last_match_log_path = log_path
            return log_path
        except Exception as exc:
            logger.warning("Failed to write match log: %s", exc)
            return None

    def finish_match(self, winner: Optional[int]) -> None:
        """Call at match end so the agent learns from wins/losses and logs JSONL."""
        log_path = self._write_match_log(winner)
        if log_path is not None:
            logger.info("Match log saved | path=%s", log_path)

        is_loss = winner is not None and winner != 0 and winner != self.my_player
        replayed = False
        if is_loss and log_path is not None:
            try:
                from scripts.replay_losses import ingest_match_log

                target_mem = self.memory.filepath or "data/live_memory.json"
                replayed = (
                    ingest_match_log(
                        log_path,
                        memory_path=target_mem,
                        memory=self.memory,
                        max_entries=5000,
                    )
                    > 0
                )
            except Exception as exc:
                logger.warning("Auto-replay on loss failed: %s", exc)

        if self._history and not replayed:
            self.agent.on_game_end(self._history, winner, self.my_player)
            logger.info(
                "Match finished | winner=%s | my_player=%s | moves_recorded=%d",
                winner,
                self.my_player,
                len(self._history),
            )
        self._history = []
        self._turn_logs = []

    def close(self) -> None:
        self._executor.shutdown(wait=False)
