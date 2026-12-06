# Public GitHub stars review for AgentWars

## Scope

The connected GitHub profile confirmed the account as `skandakn`. Its public starred-repository list returned 349 repositories across four pages. Primary-language counts: Python 138, TypeScript 76, JavaScript 44, C++ 16, Go 11, Rust 8, C 7, Shell 5, Java 3, C# 2, GDScript 1, HTML 7, CSS 1, Jupyter Notebook 3, Haskell 1, Markdown 1, Nim 1, PHP 1, Ruby 1, and 22 without a primary language. Private stars are not visible through the public list.

The collection is broad. It includes many video, animation, image/audio, and design tools alongside coding-agent frameworks, reusable skills, memory/context systems, game engines, and developer tooling. Importing every starred project would add unrelated dependencies and maintenance burden, so this review selects only patterns that transfer to the Python game-agent system.

## Patterns worth using

| Pattern | Starred examples | AgentWars application |
| --- | --- | --- |
| Small, composable task skills | [mattpocock/skills](https://github.com/mattpocock/skills), [wshobson/agents](https://github.com/wshobson/agents), [VoltAgent/awesome-agent-skills](https://github.com/VoltAgent/awesome-agent-skills) | Added project-local adapter, search-tuning, and tournament-evaluation skills. |
| Spec, review, and evidence loops | [obra/superpowers](https://github.com/obra/superpowers), [garrytan/gstack](https://github.com/garrytan/gstack) | Expose search measurements in a stable record so benchmark results are reviewable. |
| Diverse head-to-head evaluation | [Jakeschincariol/arena-skill](https://github.com/Jakeschincariol/arena-skill) | Use `run_arena` and the virtual league to compare agents, alternate sides, and separate seat advantage from agent strength. |
| Profile before optimizing | [EL4CTEO/fast-anything](https://github.com/EL4CTEO/fast-anything) | Record node/iteration rate, depth, and elapsed time before optimizing hot paths. |
| Curated context and useful memory | [Agent-Skills-for-Context-Engineering](https://github.com/muratcankoylan/Agent-Skills-for-Context-Engineering), [mem0](https://github.com/mem0ai/mem0), [supermemory](https://github.com/supermemoryai/supermemory) | Keep instructions scoped and learned game memory bounded and tied to state/action evidence. |

Game-engine stars such as Babylon.js, Recast Navigation, Jolt Physics, and several animation libraries are useful for 3D or real-time projects, but do not improve the current pure-Python turn-based search path. Video and creator-workflow stars are outside this system's current job.

## Implemented here

- Added three project-local skills under `.agents/skills/` for game adapters, search tuning, and tournament evaluation.
- Added immutable `SearchMetrics` records. Alpha-Beta exposes nodes and completed depth; MCTS exposes iteration count; the hybrid agent exposes the selected engine and elapsed time.
- Cached line masks and maintained `LiveGameState` bitboards incrementally. Alpha-Beta now skips the quadratic root-defense scan when the state confirms there is no opponent one-move win to defend against.
- Added those per-decision metrics to the benchmark suite. In matched `--games 2 --time-limit 0.1` runs on 9×9 k=5, Alpha-Beta throughput rose from 5.3–6.0k to 19.6–24.1k nodes/sec, and mean completed depth rose from 1.0–1.2 to 1.6–1.8. This is an arena-specific measurement, not a claim about every board size or budget.
- Exported `SearchMetrics` from `agentwars.core` for benchmark scripts and callers.

These are adaptations of the starred projects' ideas, not copied skill packs or runtime dependencies.

## Follow-up research beyond starred repositories

Reviewed the independent [Pascal Pons Connect Four solver](https://github.com/PascalPons/connect4), including its compact position representation in [`Position.hpp`](https://github.com/PascalPons/connect4/blob/master/Position.hpp). It uses bitboards and a compact key instead of repeatedly hashing a full cell array. AgentWars now applies that principle independently: its key uses both player bitboards plus dimensions, win length, active player, move count, last move, and pass count. This preserves turn/rule distinctions while reducing key size; no solver code was copied. The source project is AGPL-3.0, so its implementation was not imported.

Validation on the previous workspace snapshot: `compileall` and `git diff --check` passed. Pytest collected 55 tests: 52 passed and 3 failed. Two failed strict speed thresholds (61.24 ms vs 50 ms and 1.097 ms vs 1 ms); the third exposed a test/implementation API mismatch (`epochs` and `games_per_epoch` are not accepted by `train_selfplay`). The new key optimization itself has not yet been benchmarked separately.
