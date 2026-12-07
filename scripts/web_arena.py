"""Interactive Browser Competition Arena & Telemetry API for AgentWars 2026."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agentwars.arena import run_arena
from agentwars.core.base import BaseAgent, GameState
from agentwars.core.baselines import GreedyHeuristicAgent, RandomAgent
from agentwars.core.mcts import MCTSAgent
from agentwars.core.memory import ExperienceMemory
from agentwars.core.minimax import AlphaBetaAgent
from agentwars.games.breakthrough import BreakthroughState
from agentwars.games.connect_k import ConnectKState
from agentwars.games.dots_and_boxes import DotsAndBoxesState
from agentwars.games.live_game import LiveGameState
from agentwars.games.mancala import MancalaState
from agentwars.games.nim import NimState
from agentwars.games.othello import OthelloState
from scripts.virtual_league import run_virtual_league

MEMORY_PATH = str(REPO_ROOT / "data" / "live_memory.json")
SHARED_MEMORY = ExperienceMemory(MEMORY_PATH)

ELO_RATINGS: dict[str, float] = {
    "ChampionAB": 1200.0,
    "SparringAB-6": 1200.0,
    "MCTS-Bot": 1200.0,
    "Greedy-Bot": 1200.0,
    "Random-Bot": 1200.0,
}
MATCH_HISTORY: list[dict[str, Any]] = []
_COMPETITION_LOCK = threading.Lock()
_MAX_REQUEST_BYTES = 16 * 1024


def _update_elo(ra: float, rb: float, score_a: float, k: float = 32.0) -> tuple[float, float]:
    expected_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
    delta = k * (score_a - expected_a)
    return ra + delta, rb - delta

GAME_SPECS = {
    "live3": {"label": "Grid 3x3 (k=3)", "rows": 3, "cols": 3, "factory": lambda: LiveGameState(3, 3, 3)},
    "live5": {"label": "Grid 5x5 (k=4)", "rows": 5, "cols": 5, "factory": lambda: LiveGameState(5, 5, 4)},
    "gomoku9": {"label": "Gomoku 9x9 (k=5)", "rows": 9, "cols": 9, "factory": lambda: LiveGameState(9, 9, 5)},
    "connect4": {"label": "Connect-4 (6x7)", "rows": 6, "cols": 7, "factory": lambda: ConnectKState(6, 7, 4)},
    "connect7": {"label": "Connect-7 (7x9, k=5)", "rows": 7, "cols": 9, "factory": lambda: ConnectKState(7, 9, 5)},
    "othello": {"label": "Othello (6x6)", "rows": 6, "cols": 6, "factory": lambda: OthelloState(6)},
    "breakthrough": {"label": "Breakthrough (6x6 Chess-Lite)", "rows": 6, "cols": 6, "factory": lambda: BreakthroughState(6, 6)},
    "dotsboxes": {"label": "Dots & Boxes (3x3)", "rows": 4, "cols": 6, "factory": lambda: DotsAndBoxesState(3, 3)},
    "mancala": {"label": "Mancala (6 pits)", "rows": 2, "cols": 7, "factory": lambda: MancalaState()},
    "nim": {"label": "Nim Heaps (3,5,7)", "rows": 3, "cols": 7, "factory": lambda: NimState((3, 5, 7))},
}


def _snapshot_board(state: GameState) -> list[int]:
    if hasattr(state, "board"):
        return list(getattr(state, "board"))
    if isinstance(state, DotsAndBoxesState):
        return list(state.edges)
    if isinstance(state, MancalaState):
        return [1 if x > 0 else 0 for x in state.pits]
    if isinstance(state, NimState):
        cells: list[int] = []
        for h in state.heaps:
            cells.extend([1] * h + [0] * (7 - h))
        return cells
    return []


def make_agent(kind: str, memory: ExperienceMemory) -> BaseAgent:
    if kind == "champion":
        return AlphaBetaAgent(name="ChampionAB", max_depth=16, memory=memory)
    if kind == "elite8":
        return AlphaBetaAgent(name="EliteAB-8", max_depth=8)
    if kind == "sparring":
        return AlphaBetaAgent(name="SparringAB-6", max_depth=6)
    if kind == "mcts":
        return MCTSAgent(name="MCTS-Bot", seed=17)
    if kind == "greedy":
        return GreedyHeuristicAgent(name="Greedy-Bot")
    return RandomAgent(name="Random-Bot", seed=99)


def play_visual_sample(game_key: str, opp_kind: str, time_limit: float) -> dict[str, Any]:
    spec = GAME_SPECS[game_key]
    state: GameState = spec["factory"]()
    champ = make_agent("champion", SHARED_MEMORY)
    opp = make_agent(opp_kind, SHARED_MEMORY)
    history = []
    frames = [{"board": _snapshot_board(state), "player": state.current_player(), "move": None, "ms": 0.0}]

    while not state.is_terminal():
        p = state.current_player()
        valid = state.legal_actions()
        agent = champ if p == 1 else opp
        t0 = time.perf_counter()
        move = agent.choose_action(state, valid_actions=valid, time_limit=time_limit)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        history.append((state.state_key(), move, p))
        state = state.apply_action(move)
        frames.append({"board": _snapshot_board(state), "player": p, "move": move, "ms": ms})

    winner = state.winner()
    champ.on_game_end(history, winner, 1)
    SHARED_MEMORY.prune_memory(50_000)
    SHARED_MEMORY.save(MEMORY_PATH)
    return {
        "rows": spec["rows"],
        "cols": spec["cols"],
        "winner": winner,
        "moves": len(history),
        "final_board": _snapshot_board(state),
        "frames": frames,
    }


def run_competition(game_key: str, opp_kind: str, rounds: int, games_per_round: int, time_limit: float) -> dict[str, Any]:
    spec = GAME_SPECS[game_key]
    champ = make_agent("champion", SHARED_MEMORY)
    opp = make_agent(opp_kind, SHARED_MEMORY)

    round_logs = []
    for r in range(1, rounds + 1):
        st = run_arena(
            spec["factory"],
            champ,
            opp,
            num_games=games_per_round,
            time_limit=time_limit,
            learn=True,
        )
        SHARED_MEMORY.prune_memory(50_000)
        SHARED_MEMORY.save(MEMORY_PATH)
        mistake_count = sum(
            1
            for actions in SHARED_MEMORY._table.values()
            for s in actions.values()
            if s.wins == 0 and s.draws == 0 and (s.losses >= 3 or (s.losses >= 2 and s.penalty >= 35.0))
        )
        round_logs.append(
            {
                "round": r,
                "wins": st.p1_wins,
                "draws": st.draws,
                "losses": st.p2_wins,
                "win_rate": round(st.p1_win_rate * 100.0, 1),
                "avg_ms": round(st.p1_avg_ms, 2),
                "max_ms": round(st.p1_max_ms, 2),
                "learned_states": len(SHARED_MEMORY),
                "blocked_mistakes": mistake_count,
            }
        )
        ra = ELO_RATINGS.get(champ.name, 1200.0)
        rb = ELO_RATINGS.get(opp.name, 1200.0)
        for _ in range(st.p1_wins):
            ra, rb = _update_elo(ra, rb, 1.0)
        for _ in range(st.draws):
            ra, rb = _update_elo(ra, rb, 0.5)
        for _ in range(st.p2_wins):
            ra, rb = _update_elo(ra, rb, 0.0)
        ELO_RATINGS[champ.name] = round(ra, 1)
        ELO_RATINGS[opp.name] = round(rb, 1)
        MATCH_HISTORY.append(
            {
                "game": game_key,
                "round": r,
                "champion": champ.name,
                "opponent": opp.name,
                "wins": st.p1_wins,
                "draws": st.draws,
                "losses": st.p2_wins,
                "avg_ms": round(st.p1_avg_ms, 2),
                "max_ms": round(st.p1_max_ms, 2),
                "champion_elo": ELO_RATINGS[champ.name],
                "opponent_elo": ELO_RATINGS[opp.name],
            }
        )

    sample = play_visual_sample(game_key, opp_kind, time_limit)
    return {
        "game": game_key,
        "game_label": spec["label"],
        "opponent": opp.name,
        "rounds": round_logs,
        "sample": sample,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>AgentWars 2026 — Live Browser Competition Arena</title>
  <style>
    :root { --bg:#0b1020; --card:#131b31; --border:#253252; --text:#eef2ff; --muted:#94a3b8; --accent:#38bdf8; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin:0; background:var(--bg); color:var(--text); padding:24px; }
    .wrap { max-width:1100px; margin:0 auto; display:grid; gap:18px; }
    .header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    h1 { margin:0; font-size:22px; }
    .badge { background:#1e293b; border:1px solid var(--border); padding:6px 12px; border-radius:999px; font-size:13px; color:var(--accent); }
    .controls { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-wrap:wrap; gap:12px; align-items:end; }
    label { display:flex; flex-direction:column; gap:6px; font-size:12px; color:var(--muted); }
    select, input, button { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:14px; }
    button { background:var(--accent); color:#04121f; font-weight:700; cursor:pointer; border:none; }
    button:disabled { opacity:.6; cursor:wait; }
    .grid { display:grid; grid-template-columns: 1.15fr 0.85fr; gap:18px; }
    @media (max-width: 820px) { .grid { grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
    th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .board { display:grid; gap:6px; margin-top:12px; justify-content:center; }
    .cell { width:44px; height:44px; border-radius:8px; background:#0f172a; border:1px solid var(--border); display:flex; align-items:center; justify-content:center; font-weight:800; font-size:18px; }
    .p1 { color:var(--accent); background:#0c2742; border-color:var(--accent); }
    .p2 { color:var(--amber); background:#33220c; border-color:var(--amber); }
    .status { font-size:13px; color:var(--muted); margin-top:8px; }
  </style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>AgentWars 2026 — Browser Competition Arena</h1>
    <span class="badge" id="memBadge">Memory: loading...</span>
  </div>

  <div class="controls">
    <label>Game
      <select id="game">
        <option value="live5">Grid 5x5 (k=4)</option>
        <option value="gomoku9">Gomoku 9x9 (k=5)</option>
        <option value="connect4">Connect-4 (6x7)</option>
        <option value="connect7">Connect-7 (7x9, k=5)</option>
        <option value="othello">Othello (6x6)</option>
        <option value="breakthrough">Breakthrough (6x6 Chess-Lite)</option>
        <option value="dotsboxes">Dots &amp; Boxes (3x3)</option>
        <option value="mancala">Mancala (6 pits)</option>
        <option value="nim">Nim Heaps (3,5,7)</option>
        <option value="live3">Grid 3x3 (k=3)</option>
      </select>
    </label>
    <label>Opponent Bot
      <select id="opponent">
        <option value="elite8">EliteAB-8</option>
        <option value="sparring">SparringAB-6</option>
        <option value="mcts">MCTS-Bot</option>
        <option value="greedy">Greedy-Bot</option>
        <option value="random">Random-Bot</option>
      </select>
    </label>
    <label>Rounds
      <input id="rounds" type="number" min="1" max="10" value="3" style="width:72px" />
    </label>
    <label>Games/Round
      <input id="games" type="number" min="2" max="20" value="4" style="width:88px" />
    </label>
    <label>Budget (s)
      <input id="budget" type="number" step="0.05" min="0.05" max="3.5" value="0.12" style="width:82px" />
    </label>
    <button id="runBtn" onclick="runCompetition()">Run Competition</button>
  </div>

  <div class="grid">
    <div class="card">
      <h3 style="margin:0 0 6px">Round-by-Round Performance & Mistake Learning</h3>
      <div class="status" id="runStatus">Choose a game and click Run Competition.</div>
      <table>
        <thead>
          <tr><th>Round</th><th>W-D-L</th><th>Win%</th><th>Avg ms</th><th>Max ms</th><th>States</th><th>Blocked Mistakes</th></tr>
        </thead>
        <tbody id="resultsBody"></tbody>
      </table>
    </div>
    <div class="card">
      <h3 style="margin:0 0 6px">Sample Match Final Board</h3>
      <div class="status" id="boardInfo">No match run yet.</div>
      <div class="board" id="board"></div>
    </div>
  </div>

  <div class="card" style="margin-top:16px">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <h3 style="margin:0">Elo Gauntlet &amp; Latency Telemetry</h3>
      <button id="eloBtn" onclick="loadElo()">Refresh Elo</button>
    </div>
    <div class="status" id="eloStatus">Click Refresh Elo to run virtual league telemetry.</div>
    <table>
      <thead>
        <tr><th>Agent</th><th>Elo</th><th>W-D-L</th><th>Avg ms</th><th>p95 ms</th><th>p99 ms</th><th>Max ms</th></tr>
      </thead>
      <tbody id="eloBody"></tbody>
    </table>
  </div>
</div>

<script>
async function refreshStatus() {
  const r = await fetch('/api/status');
  const d = await r.json();
  document.getElementById('memBadge').textContent =
    `Memory: ${d.learned_states} states | ${d.blocked_mistakes} mistakes blocked`;
}

function renderBoard(sample) {
  const el = document.getElementById('board');
  el.style.gridTemplateColumns = `repeat(${sample.cols}, 44px)`;
  el.innerHTML = '';
  for (const v of sample.final_board) {
    const c = document.createElement('div');
    c.className = 'cell' + (v === 1 ? ' p1' : v === -1 ? ' p2' : '');
    c.textContent = v === 1 ? 'X' : v === -1 ? 'O' : '';
    el.appendChild(c);
  }
  const w = sample.winner === 1 ? 'ChampionAB Won' : sample.winner === -1 ? 'Opponent Won' : 'Draw';
  document.getElementById('boardInfo').textContent = `${w} in ${sample.moves} moves`;
}

async function runCompetition() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  document.getElementById('runStatus').textContent = 'Running multi-round competition...';
  try {
    const payload = {
      game: document.getElementById('game').value,
      opponent: document.getElementById('opponent').value,
      rounds: Number(document.getElementById('rounds').value),
      games: Number(document.getElementById('games').value),
      time_limit: Number(document.getElementById('budget').value),
    };
    const res = await fetch('/api/compete', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const tbody = document.getElementById('resultsBody');
    tbody.innerHTML = '';
    for (const row of data.rounds) {
      const tr = document.createElement('tr');
      for (const value of [
        `#${row.round}`, `${row.wins}-${row.draws}-${row.losses}`,
        `${row.win_rate}%`, row.avg_ms, row.max_ms,
        row.learned_states, row.blocked_mistakes
      ]) {
        const td = document.createElement('td');
        td.textContent = String(value);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    document.getElementById('runStatus').textContent =
      `Completed ${data.game_label} vs ${data.opponent} (${data.rounds.length} rounds).`;
    renderBoard(data.sample);
    await async function loadElo(forceRefresh = true) {
  const btn = document.getElementById('eloBtn');
  btn.disabled = true;
  document.getElementById('eloStatus').textContent = 'Running Elo gauntlet...';
  try {
    const r = await fetch(`/api/elo?refresh=${forceRefresh ? 'true' : 'false'}`);
    const d = await r.json();
    const tbody = document.getElementById('eloBody');
    tbody.innerHTML = '';
    for (const row of d.leaderboard || []) {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${row.name}</td><td>${row.elo}</td><td>${row.wins}-${row.draws}-${row.losses}</td><td>${row.avg_ms}</td><td>${row.p95_ms}</td><td>${row.p99_ms}</td><td>${row.max_ms}</td>`;
      tbody.appendChild(tr);
    }
    const s = d.summary || {};
    document.getElementById('eloStatus').textContent =
      `Top: ${s.top_agent || '-'} (${s.top_elo || 1200}) | Zero-Timeout (<3.55s): ${s.zero_timeout_compliant}`;
  } finally {
    btn.disabled = false;
  }
}

refreshStatus();
loadElo(false);
setInterval(() => loadElo(false), 10000);
  } finally {
    btn.disabled = false;
  }
}

async function loadElo(forceRefresh = true) {
  const btn = document.getElementById('eloBtn');
  btn.disabled = true;
  document.getElementById('eloStatus').textContent = 'Running Elo gauntlet...';
  try {
    const r = await fetch(`/api/elo?refresh=${forceRefresh ? 'true' : 'false'}`);
    const d = await r.json();
    const tbody = document.getElementById('eloBody');
    tbody.innerHTML = '';
    for (const row of d.leaderboard || []) {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${row.name}</td><td>${row.elo}</td><td>${row.wins}-${row.draws}-${row.losses}</td><td>${row.avg_ms}</td><td>${row.p95_ms}</td><td>${row.p99_ms}</td><td>${row.max_ms}</td>`;
      tbody.appendChild(tr);
    }
    const s = d.summary || {};
    document.getElementById('eloStatus').textContent =
      `Top: ${s.top_agent || '-'} (${s.top_elo || 1200}) | Zero-Timeout (<3.55s): ${s.zero_timeout_compliant}`;
  } finally {
    btn.disabled = false;
  }
}

refreshStatus();
loadElo(false);
setInterval(() => loadElo(false), 10000);
</script>
</body>
</html>
"""


class ArenaHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            mistake_count = sum(
                1
                for actions in SHARED_MEMORY._table.values()
                for s in actions.values()
                if s.wins == 0 and s.draws == 0 and (s.losses >= 3 or (s.losses >= 2 and s.penalty >= 35.0))
            )
            self._send_json(
                {
                    "learned_states": len(SHARED_MEMORY),
                    "blocked_mistakes": mistake_count,
                }
            )
        elif self.path.startswith("/api/elo"):
            refresh = "refresh=true" in self.path
            self._send_json(get_elo(refresh=refresh))
        elif self.path.startswith("/api/history"):
            self._send_json(load_match_history_summary())
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        if self.path != "/api/compete":
            self._send_json({"error": "not found"}, status=404)
            return

        # Reject DNS-rebinding and cross-site browser requests. Requests from
        # command-line clients may omit Origin; browser requests may not spoof
        # a different origin than the Host they reached.
        host = self.headers.get("Host", "").lower()
        if not host or (not self.server.allow_remote and host.split(":", 1)[0] not in {"localhost", "127.0.0.1", "[::1]", "::1"}):
            self._send_json({"error": "invalid host"}, status=403)
            return
        origin = self.headers.get("Origin")
        if origin:
            parsed_origin = urlsplit(origin)
            if parsed_origin.scheme != "http" or parsed_origin.netloc.lower() != host:
                self._send_json({"error": "cross-origin request rejected"}, status=403)
                return

        if self.headers.get_content_type() != "application/json":
            self._send_json({"error": "content type must be application/json"}, status=415)
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except (TypeError, ValueError):
            length = -1
        if length < 0 or length > _MAX_REQUEST_BYTES:
            self._send_json({"error": "invalid request size"}, status=413 if length > _MAX_REQUEST_BYTES else 400)
            return

        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("request must be a JSON object")
            game = body.get("game", "live5")
            opponent = body.get("opponent", "sparring")
            rounds = body.get("rounds", 3)
            games = body.get("games", 4)
            time_limit = body.get("time_limit", 0.12)
            if game not in GAME_SPECS:
                raise ValueError("unknown game")
            if opponent not in {"champion", "elite8", "sparring", "mcts", "greedy", "random"}:
                raise ValueError("unknown opponent")
            if type(rounds) is not int or not 1 <= rounds <= 10:
                raise ValueError("rounds must be an integer from 1 to 10")
            if type(games) is not int or not 2 <= games <= 20:
                raise ValueError("games must be an integer from 2 to 20")
            if isinstance(time_limit, bool) or not isinstance(time_limit, (int, float)):
                raise ValueError("time_limit must be numeric")
            time_limit = float(time_limit)
            if not math.isfinite(time_limit) or not 0.05 <= time_limit <= 3.5:
                raise ValueError("time_limit must be between 0.05 and 3.5 seconds")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        if not _COMPETITION_LOCK.acquire(blocking=False):
            self._send_json({"error": "a competition is already running"}, status=409)
            return
        try:
            result = run_competition(game, opponent, rounds, games, time_limit)
        except Exception:
            # Do not expose internal exception details or filesystem paths.
            self._send_json({"error": "competition failed"}, status=500)
            return
        finally:
            _COMPETITION_LOCK.release()
        self._send_json(result)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgentWars browser competition server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow non-loopback binding (unsafe on untrusted networks; no authentication is configured)",
    )
    args = parser.parse_args()
    try:
        is_loopback = args.host.lower() == "localhost" or ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback and not args.allow_remote:
        parser.error("non-loopback --host requires explicit --allow-remote")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    server = ThreadingHTTPServer((args.host, args.port), ArenaHandler)
    server.allow_remote = args.allow_remote
    print(f"AgentWars Browser Arena listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


app = FastAPI(title="AgentWars 2026 Web Arena Telemetry")

_LEAGUE_CACHE: dict[str, Any] | None = None
_DEFAULT_MATCH_LOG_DIR = REPO_ROOT / "data" / "match_logs"


def load_match_history_summary(
    log_dir: Path | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Summarize recent JSONL match logs from `data/match_logs/`."""
    target_dir = log_dir or _DEFAULT_MATCH_LOG_DIR
    if not target_dir.exists():
        return {"total_matches": 0, "wins": 0, "losses": 0, "draws": 0, "matches": []}

    matches: list[dict[str, Any]] = []
    wins = losses = draws = 0
    files = sorted(target_dir.glob("*.jsonl"), reverse=True)[:limit]
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            my_player = rec.get("my_player", 1)
            winner = rec.get("winner")
            turns = rec.get("turns", [])
            latencies = [t.get("elapsed_ms", 0.0) for t in turns if isinstance(t, dict)]
            if winner == my_player:
                wins += 1
            elif winner in (0, None):
                draws += 1
            else:
                losses += 1
            matches.append(
                {
                    "file": path.name,
                    "my_player": my_player,
                    "winner": winner,
                    "turns": len(turns),
                    "avg_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                }
            )
    return {
        "total_matches": len(matches),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "matches": matches,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (
        "<html><head><title>AgentWars 2026 Telemetry</title></head>"
        "<body><h1>AgentWars 2026 Web Arena Telemetry</h1>"
        "<p>Endpoints: <a href='/api/elo'>/api/elo</a> | "
        "<a href='/api/history'>/api/history</a></p></body></html>"
    )


@app.get("/api/elo")
def get_elo(refresh: bool = False, games_per_pair: int = 2, time_limit: float = 0.05) -> dict[str, Any]:
    """Return Elo leaderboard and p95/p99 latency telemetry."""
    global _LEAGUE_CACHE
    if _LEAGUE_CACHE is None or refresh:
        _LEAGUE_CACHE = run_virtual_league(
            games_per_pair=games_per_pair,
            time_limit=time_limit,
        )
    return _LEAGUE_CACHE


@app.get("/api/history")
def get_history(limit: int = 50) -> dict[str, Any]:
    """Return match-history summary from JSONL match logs."""
    return load_match_history_summary(limit=limit)


if __name__ == "__main__":
    main()
