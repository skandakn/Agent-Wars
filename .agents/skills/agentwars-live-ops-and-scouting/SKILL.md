---
name: agentwars-live-ops-and-scouting
description: Competition-day live SDK operations, secret hygiene, mock-server scouting, and rapid loss replay into ExperienceMemory.
---

# AgentWars live ops & opponent scouting

Use this skill during live development and championship windows (`9 AM – 4 PM`) to keep `main` green, secure tokens, and turn every loss into a permanent upgrade.

## Live Ops Protocol
- **Zero-Leak Secret Handling:** Store `AGENTWARS_API_TOKEN` and `AGENTWARS_SERVER_URL` strictly in `.env` (gitignored) or shell environment variables. Verify `tests/test_web_security.py` passes so logs and payloads redact credentials.
- **Rapid Loss Replay Loop:** Whenever the agent loses or draws unexpectedly against the mock server or a sparring bot:
  1. Export the match JSON log (`my_player`, `winner`, `turns: [{state, action, player}]`).
  2. Run `python scripts/replay_losses.py <match.json>` to penalize the blunder in `ExperienceMemory`.
  3. Add a targeted deterministic tactical regression test (e.g., `tests/test_other_games.py` or `tests/test_live_stress.py`) reproducing the exact board position.
- **Adversarial Stress & Elite Gauntlet:** Before freezing the championship build, run `python scripts/gauntlet_50.py --game <live_game> --elite --rounds 2` and `python -m pytest -v` (100% pass required).
- **Fault-Tolerant Entry Point:** Always run via `CompetitionRunner.play(raw_state, valid_actions)` in `scripts/run_live.py` so unexpected server payloads fall back cleanly to `valid_actions[0]`.
