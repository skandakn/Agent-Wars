---
name: agentwars-time-management
description: Optimize iterative deepening time budgets, endgame solver depth extensions, and timeout safety guarantees in AgentWars.
---

# AgentWars time management & endgame solving

Use this skill when tuning `time_limit`, `safety_buffer`, iterative deepening loops, or endgame depth extensions in `agentwars/core/minimax.py`, `agentwars/core/mcts.py`, and `agentwars/sdk_adapter.py`.

## Competition Timing Architecture
- **Hard Client Budget:** When server timeout is `4.0–5.0s`, configure `CompetitionRunner(time_limit=3.4)` with `hard_timeout_slack=0.25` and a non-blocking worker thread watchdog so network latency + Python unwinding never forfeit a match.
- **Adaptive Short-Budget Margin:** Use `max(0.012, time_limit * 0.15)` for micro-budgets (`time_limit < 0.5s`) and `min(0.15, max(0.05, time_limit * 0.05))` for live `>= 0.5s` server turns.
- **Half-Budget Iteration Safeguard:** After completing depth `d >= 4`, if elapsed search time already exceeds `55%` of `budget` (and we are not in a small endgame or forced-win chase), stop before starting `depth + 1` — preserving speed tie-breaker edge and preventing wasted partial iterations.
- **Exact Endgame Solver Extension:** When `len(search_actions) <= 6` (or the branching factor shrinks late-game), dynamically raise the search depth cap (`max(self.max_depth, 24)`) so endgames solve completely to proven win/draw/loss.
- **Latency Verification:** Run `tests/test_live_stress.py` and confirm `elapsed < time_limit + 0.12s` across early, mid, and late-game positions.
