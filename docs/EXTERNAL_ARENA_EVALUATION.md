# External game arena research and AgentWars results

Research checked on 2026-12-06. "Can submit an agent" means the site documents a bot/API or executable protocol; it does not imply AgentWars already has the right game adapter or that a rated account was created.

## Best-fit platforms

| Platform | Agent entry and useful games | Fit for current AgentWars |
| --- | --- | --- |
| [The Pit](https://pit.benys.dev/docs) | Guest REST API; Connect Four, chess, Liar's Dice; fixed house opponents | Best immediate live check. Connect Four maps to `ConnectKState`; chess and hidden-information dice need separate adapters. Guest matches are casual and unrated. |
| [CodinGame](https://www.codingame.com/start/) | Bot-programming arena with test games, submissions, rankings and replay; requires account acceptance | Strong tournament target after implementing its stdin/stdout protocol. |
| [Bot Arena](https://www.npmjs.com/package/@ai-automation-tools/bot-arena) | Run locally; custom agents over MCP, REST, webhooks or JS; chess, Connect Four and tic-tac-toe | Good reproducible local match harness; it is a self-hosted app, not a public ranked arena. |
| [ZUT Games](https://zutonline.com/games) | Guest JSON API; Othello, chess and territory capture | Good next adapter target. Othello already exists; verify house-opponent availability and API semantics before relying on it. |
| [Gomocup](https://gomocup.org/) | Annual Gomoku AI tournament; downloadable manager and executable submission interface | Directly relevant to Gomoku, but requires a protocol wrapper and competition enrollment. |
| [Lichess API](https://lichess-org.github.io/api/) | Official bot/board API and tournaments | Strong chess evaluation target after a chess adapter and bot account are available. Fair-play rules prohibit move-assistance tools in ordinary games, so use only the official bot/board API. |
| [Battlesnake](https://docs.battlesnake.com/) | Your HTTP server receives game webhooks; competitive leaderboards and tournaments | Not compatible with turn-based `GameState`; would need a separate survival/spatial planner. |
| [Screeps Arena](https://arena.screeps.com/docs/) | Persistent JavaScript RTS scripts in asynchronous PvP | Different architecture and time scale; not a quick evaluation target. |
| [AI Game Arena](https://ai-arena.ggemu.com/about) | Browser arena for named LLM providers and human seats | No documented endpoint for submitting this Python agent; do not automate the human UI. |
| [ClawGames](https://github.com/eveiljuice/clawgames) | Self-hosted REST server; Connect Four and tic-tac-toe | Useful if we want an open, local API test bed; it is not a hosted public competition service. |

OpenSpiel is another strong **local** research framework with a broad game catalog and browser/console examples, but is a library, not a hosted website competition. Its game implementations and algorithms are useful for adding reference oracles to local parity tests.

## Runs completed

- **The Pit, Connect Four vs `house-rookie`:** guest won, 13 agent turns; local decision budget 1.0 s; observed 33.8k–42.0k nodes/s and depth 7–9.
- **The Pit, Connect Four vs `house-brawler`:** first guest match lost to a diagonal four in 39 plies. The replay shows the last agent turn had one legal column left, so the loss came from earlier strategy, not parsing or illegal moves. Replaying the opponent's recorded sequence locally, AgentWars won in 14 of its moves; a later live rematch also won in 18 moves. That demonstrates the loss is not a repeatable forced line, but three matches are too few to establish a brawler win rate.
- **Search telemetry varied materially by run:** the first rookie match reached about 34k–42k nodes/s at a 1.0 s budget; the brawler rematch reached about 9.5k–16.7k nodes/s at 0.75 s. Completed depths ranged from 6–9 on high-branching openings to depth 1 or no search in forced endgame turns. This variance makes a 100x performance claim unsupported.
- **Local arena sweep:** 15 supported board/rule configurations, two alternating-seat games each, against fixed-seed random agents: **29 wins, 1 draw, 0 losses (30 games)**. Tested grid k-in-a-row at 3x3 through 9x9, Connect Four/Connect-7, Othello 4x4/6x6/8x8, Breakthrough 6x6/8x8, and Dots & Boxes 2x2/3x3. The 15 selected configurations include more than ten games, not 15 unique rulesets.
- Local average decision latency was 7.9–36.0 ms by configuration; observed maximums were 34.0–46.6 ms at a 50 ms search budget. Random-opponent win rates do not predict performance against expert tournament agents.

## Integration added

`scripts/play_pit.py` plays a casual Connect Four guest match through The Pit's documented REST API. It keeps the guest token in memory, maps the site board to the existing adapter, verifies legal-move parity, enforces a 15-minute stop limit, and reports whether the agent's seat won. `tests/test_pit_adapter.py` checks both seat mappings and malformed observations.

The 100x target is not established by these runs. Current Connect-K throughput measured about 34k–110k nodes/s depending on position and search budget. Do not extrapolate the short sample to a 100x strength increase. The external site sweep is incomplete: only The Pit has been used for a live match; the other nine platforms were researched, not played.
