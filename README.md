# AgentWars 2026

**Event Date:** Monday, December 7, 2026  
**Venue:** 612 Lab, ISE Department, 6th Floor, Bangalore Institute of Technology  
**Schedule:**
- **08:45 AM:** Doors open (team leads check in)
- **09:00 AM:** Briefing + game rules & API/SDK reveal
- **09:00 AM – 02:00 PM:** Development phase (5 hours, mock server live)
- **02:00 PM – 04:00 PM:** Championship (2-hour automated tournament)

## Competition Format & Rules
- **Game Type:** Logic-based, turn-based multiplayer minigame (e.g., Tic-Tac-Toe / Connect-style / simplified board game). Not survival or resource management.
- **Duration:** ~3–4 minutes per battle.
- **Time Limit:** **4–5 seconds per action**.
- **Interface:** You receive the current game state and a list of **valid actions**, and implement the decision function (e.g., `play()`).
- **Evaluation:** Primarily **wins/losses**; tie-breakers include move count and time taken per action.
- **Tech Stack:** Python 3.11+ (installed: `3.13.14`), Node.js 22+ (installed: `v24.19.0`), or Java 17+.

## Winning Strategy
1. **Use Deterministic Search, Not LLMs:** With a 4–5 second action limit and tie-breakers on speed, an **alpha-beta pruning Minimax** or **Monte Carlo Tree Search (MCTS)** agent with iterative deepening will beat LLM/slow ML agents on both strength and speed.
2. **Iterative Deepening + Time Budget:** Always track elapsed time inside `play()` and return the best move found before ~3.5s (leaving a safety margin for network latency).
3. **Never Crash / Always Return a Valid Move:** Default to a fast heuristic or random valid move as a fallback if anything unexpected happens, so you never forfeit on timeout.
4. **Local Self-Play Harness:** During the 5-hour dev window, build a local simulator of the revealed game rules to pit agent versions against each other before deploying to the mock server.


## Competition-Day 2-Minute Checklist

1. **Configure `.env`** (gitignored): copy `.env.example` to `.env` and set `AGENTWARS_API_TOKEN`, `AGENTWARS_SERVER_URL`, and `AGENTWARS_TIME_LIMIT=3.4`.
2. **Smoke-test the live pipeline**:
   - `python scripts/run_live.py --dry-run`
   - `python scripts/run_live.py --mock-server`
   - `python scripts/run_live.py --smoke-all-formats`
3. **Run the championship gate & visual arena**:
   - `python scripts/gauntlet_50.py --full-suite` (multi-game Elo, p95/p99 latency, `< 3.55s` compliance)
   - `python scripts/web_arena.py` (open `http://127.0.0.1:8765` for live boards & Elo leaderboard)
4. **Hook up the official SDK callback** in `scripts/run_live.py`:
   - `runner = build_runner(time_limit=time_limit)`
   - On match start: `runner.reset_match(my_player=...)`
   - On turn: `return runner.play(raw_state, valid_actions)` (auto-handles 1D/2D/`(row, col)`/dict/algebraic moves & hard timeouts)
   - On match end: `runner.finish_match(winner=...)` (updates `ExperienceMemory` + saves JSONL log for `scripts/replay_losses.py`)
5. **Run full test suite**: `python -m pytest -v`
