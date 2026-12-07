"""Play a casual Connect Four game against The Pit's house agent.

Uses The Pit's documented guest API. Guest tokens stay in memory and are never
printed, persisted, or sent to the match log. Example:

    python scripts/play_pit.py --opponent house-rookie --time-limit 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.core.hybrid import HybridPortfolioAgent
from agentwars.games.connect_k import ConnectKState

PIT_PLAY_URL = "https://pit.benys.dev/v1/play"
HOUSE_OPPONENTS = {"house-rookie", "house-brawler", "house-tactician", "house-veteran"}


def state_from_pit(payload: dict[str, Any]) -> ConnectKState:
    """Convert The Pit's Connect Four observation into AgentWars coordinates."""
    game = payload.get("state")
    if not isinstance(game, dict) or game.get("game") != "connect4":
        raise ValueError("The Pit did not return a Connect Four state")
    observation = game.get("observation")
    if not isinstance(observation, dict):
        raise ValueError("The Pit response is missing the board observation")

    rows = observation.get("rows")
    cols = observation.get("columns")
    grid = observation.get("grid")
    if type(rows) is not int or type(cols) is not int or rows < 4 or cols < 4:
        raise ValueError("Invalid board dimensions in The Pit response")
    if not isinstance(grid, list) or len(grid) != rows or any(
        not isinstance(row, str) or len(row) != cols for row in grid
    ):
        raise ValueError("Invalid board grid in The Pit response")

    you = game.get("you")
    own_disc = "R" if you == "w" else "Y" if you == "b" else None
    if own_disc is None:
        raise ValueError("The Pit response has an unknown seat")
    other_disc = "Y" if own_disc == "R" else "R"
    cells: list[int] = []
    for row in grid:
        for cell in row:
            if cell == ".":
                cells.append(0)
            elif cell == own_disc:
                cells.append(1)
            elif cell == other_disc:
                cells.append(-1)
            else:
                raise ValueError("The Pit board contains an unknown cell")

    raw_heights = observation.get("heights")
    if not isinstance(raw_heights, list) or len(raw_heights) != cols:
        raise ValueError("The Pit response is missing column heights")
    heights = tuple(raw_heights)
    if any(type(height) is not int or height < 0 or height > rows for height in heights):
        raise ValueError("The Pit response contains invalid column heights")

    raw_last = observation.get("last_move")
    last_move = None
    if raw_last is not None:
        if not isinstance(raw_last, dict):
            raise ValueError("The Pit response contains an invalid last move")
        row_from_bottom = raw_last.get("row")
        column_one_based = raw_last.get("column")
        if (
            type(row_from_bottom) is not int
            or type(column_one_based) is not int
            or not 1 <= row_from_bottom <= rows
            or not 1 <= column_one_based <= cols
        ):
            raise ValueError("The Pit response contains an out-of-range last move")
        last_move = (rows - row_from_bottom, column_one_based - 1)

    return ConnectKState(
        rows=rows,
        cols=cols,
        win_k=4,
        board=tuple(cells),
        heights=heights,
        player=1,
        moves_played=int(game.get("ply", sum(heights))),
        last_move=last_move,
    )


def _pit_request(body: dict[str, Any], token: str | None = None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        PIT_PLAY_URL,
        data=json.dumps(body, separators=(",", ":")).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError) as exc:
        # Avoid echoing request headers or credentials in exception messages.
        raise RuntimeError(f"The Pit request failed ({type(exc).__name__})") from None
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        raise RuntimeError("The Pit returned an invalid or unsuccessful response")
    return payload


def play_game(opponent: str, time_limit: float = 1.0) -> dict[str, Any]:
    if opponent not in HOUSE_OPPONENTS:
        raise ValueError("Choose one of The Pit's four house opponents")
    if not 0.05 <= time_limit <= 30.0:
        raise ValueError("time_limit must be between 0.05 and 30 seconds")

    response = _pit_request({"game": "connect4", "opponent": opponent})
    guest = response.get("guest")
    match_id = response.get("match_id")
    agent_seat = response.get("you")
    if not isinstance(guest, dict) or not isinstance(guest.get("token"), str):
        raise RuntimeError("The Pit did not create a guest session")
    token = guest["token"]
    if not isinstance(match_id, str):
        raise RuntimeError("The Pit did not return a match identifier")
    if agent_seat not in {"w", "b"}:
        raise RuntimeError("The Pit did not identify the guest's seat")

    agent = HybridPortfolioAgent(name="AgentWars", max_depth=16)
    move_count = 0
    decisions: list[dict[str, float | int]] = []
    deadline = time.monotonic() + 15 * 60
    while response.get("status") != "over":
        if time.monotonic() >= deadline:
            raise TimeoutError("The Pit match exceeded the 15-minute safety limit")
        if response.get("your_turn") is True:
            state = state_from_pit(response)
            legal_external = response.get("legal")
            if not isinstance(legal_external, list) or not legal_external:
                raise RuntimeError("The Pit returned no legal moves on our turn")
            try:
                legal = [int(move) - 1 for move in legal_external]
            except (TypeError, ValueError):
                raise RuntimeError("The Pit returned an invalid legal-move list") from None
            if any(move not in state.legal_actions() for move in legal):
                raise RuntimeError("The Pit legal-move list disagrees with its board")

            started = time.perf_counter()
            action = agent.choose_action(state, legal, time_limit=time_limit)
            elapsed = time.perf_counter() - started
            if action not in legal:
                raise RuntimeError("AgentWars returned a move outside The Pit's legal list")
            decisions.append(
                {
                    "move": action + 1,
                    "elapsed_ms": round(elapsed * 1000, 2),
                    "completed_depth": agent.last_search.completed_depth,
                    "nodes_per_second": round(agent.last_search.nodes_per_second),
                }
            )
            response = _pit_request({"match_id": match_id, "move": str(action + 1)}, token)
            move_count += 1
        else:
            # The API long-polls for the house move; no move body means wait.
            response = _pit_request({"match_id": match_id}, token)

    result = response.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("The Pit match ended without a result")
    return {
        "match_id": match_id,
        "opponent": opponent,
        "winner": result.get("winner"),
        "agent_seat": agent_seat,
        "agent_won": result.get("winner") == agent_seat,
        "reason": result.get("reason"),
        "agent_moves": move_count,
        "decisions": decisions,
        "guest_token_discarded": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", choices=sorted(HOUSE_OPPONENTS), default="house-rookie")
    parser.add_argument("--time-limit", type=float, default=1.0)
    args = parser.parse_args()
    try:
        print(json.dumps(play_game(args.opponent, args.time_limit), indent=2))
    except (RuntimeError, TimeoutError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
