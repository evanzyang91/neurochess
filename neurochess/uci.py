"""UCI front end, so the engine works with lichess-bot, cutechess and GUIs.

    python -m neurochess.uci --weights runs/base/best.pt
"""
from __future__ import annotations

import argparse
import sys
import threading

import chess

from .mcts import MCTS, SearchConfig, SearchResult
from .timeman import allocate

NAME = "neurochess 0.1"


class Engine:
    def __init__(self, weights: str = "", device: str = ""):
        self.options = {
            "Weights": weights,
            "Device": device,
            "BatchSize": 32,
            "Nodes": 0,          # fixed simulations per move; 0 = use the clock
            "MoveOverhead": 150,  # ms kept in reserve for network lag
            "PolicyTemperature": 120,  # percent
            "Compile": False,
        }
        self.board = chess.Board()
        self.mcts: MCTS | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()

    def out(self, line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def ensure_loaded(self) -> None:
        if self.mcts is not None:
            return
        from .evaluator import Evaluator
        if not self.options["Weights"]:
            raise RuntimeError("no weights: pass --weights or setoption name Weights value <path>")
        evaluator = Evaluator.from_checkpoint(self.options["Weights"], self.options["Device"] or None,
                                              compile_model=bool(self.options["Compile"]))
        cfg = SearchConfig(batch_size=int(self.options["BatchSize"]),
                           policy_temperature=int(self.options["PolicyTemperature"]) / 100.0)
        self.mcts = MCTS(evaluator, cfg)
        # warm up so the first real move is not slowed by lazy initialisation
        self.mcts.search(chess.Board(), nodes=cfg.batch_size)
        self.mcts.reset()

    # -------------------------------------------------------------- commands

    def cmd_uci(self) -> None:
        self.out(f"id name {NAME}")
        self.out("id author neurochess")
        self.out(f"option name Weights type string default {self.options['Weights'] or '<empty>'}")
        self.out("option name Device type string default <empty>")
        self.out("option name BatchSize type spin default 32 min 1 max 1024")
        self.out("option name Nodes type spin default 0 min 0 max 10000000")
        self.out("option name MoveOverhead type spin default 150 min 0 max 5000")
        self.out("option name PolicyTemperature type spin default 120 min 10 max 500")
        self.out("option name Compile type check default false")
        self.out("uciok")

    def cmd_setoption(self, args: list[str]) -> None:
        if "name" not in args:
            return
        ni = args.index("name")
        vi = args.index("value") if "value" in args else len(args)
        name = " ".join(args[ni + 1:vi]).lower().replace(" ", "")
        value = " ".join(args[vi + 1:])
        for key in self.options:
            if key.lower() == name:
                current = self.options[key]
                if isinstance(current, bool):
                    self.options[key] = value.lower() == "true"
                elif isinstance(current, int):
                    self.options[key] = int(value)
                else:
                    self.options[key] = "" if value == "<empty>" else value
                if key in ("Weights", "Device", "BatchSize", "PolicyTemperature", "Compile"):
                    self.mcts = None
                return

    def cmd_position(self, args: list[str]) -> None:
        if not args:
            return
        moves: list[str] = []
        if "moves" in args:
            mi = args.index("moves")
            moves = args[mi + 1:]
            args = args[:mi]
        if args[0] == "startpos":
            board = chess.Board()
        elif args[0] == "fen":
            board = chess.Board(" ".join(args[1:]))
        else:
            return
        for uci in moves:
            board.push_uci(uci)
        self.board = board

    def cmd_go(self, args: list[str]) -> None:
        self.stop_search()
        params: dict[str, int] = {}
        infinite = "infinite" in args
        for key in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes"):
            if key in args:
                try:
                    params[key] = int(args[args.index(key) + 1])
                except (IndexError, ValueError):
                    pass

        nodes = params.get("nodes") or (int(self.options["Nodes"]) or None)
        movetime = None
        overhead = int(self.options["MoveOverhead"]) / 1000.0
        if "movetime" in params:
            movetime = max(params["movetime"] / 1000.0 - overhead, 0.02)
        elif not infinite and nodes is None:
            mine, inc = ("wtime", "winc") if self.board.turn else ("btime", "binc")
            if mine in params:
                movetime = allocate(params[mine] / 1000.0, params.get(inc, 0) / 1000.0,
                                    ply=self.board.ply(), moves_to_go=params.get("movestogo"),
                                    overhead=overhead)
            else:
                nodes = 800

        self.stop_event.clear()
        board = self.board.copy(stack=True)
        self.thread = threading.Thread(target=self._search, args=(board, nodes, movetime), daemon=True)
        self.thread.start()

    def _info(self, r: SearchResult) -> None:
        nps = int(r.nodes / max(r.elapsed, 1e-6))
        self.out(f"info depth {len(r.pv)} score cp {r.score_cp} nodes {r.nodes} nps {nps} "
                 f"time {int(r.elapsed * 1000)} pv {' '.join(m.uci() for m in r.pv)}")

    def _search(self, board: chess.Board, nodes, movetime) -> None:
        try:
            self.ensure_loaded()
            result = self.mcts.search(board, nodes=nodes, movetime=movetime,
                                      stop=self.stop_event, on_info=self._info)
            self._info(result)
            ponder = f" ponder {result.pv[1].uci()}" if len(result.pv) > 1 else ""
            self.out(f"bestmove {result.move.uci()}{ponder}")
        except Exception as exc:  # keep the GUI informed instead of dying silently
            self.out(f"info string error: {exc!r}")
            legal = list(board.legal_moves)
            self.out(f"bestmove {legal[0].uci() if legal else '0000'}")

    def stop_search(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            self.stop_event.set()
            self.thread.join()
        self.thread = None

    def loop(self) -> None:
        for raw in sys.stdin:
            parts = raw.split()
            if not parts:
                continue
            cmd, args = parts[0], parts[1:]
            if cmd == "uci":
                self.cmd_uci()
            elif cmd == "isready":
                try:
                    self.ensure_loaded()
                except Exception as exc:
                    self.out(f"info string error: {exc}")
                self.out("readyok")
            elif cmd == "setoption":
                self.cmd_setoption(args)
            elif cmd == "ucinewgame":
                self.stop_search()
                if self.mcts is not None:
                    self.mcts.reset()
                self.board = chess.Board()
            elif cmd == "position":
                self.cmd_position(args)
            elif cmd == "go":
                self.cmd_go(args)
            elif cmd == "stop":
                self.stop_search()
            elif cmd == "quit":
                self.stop_search()
                return
        if self.thread is not None:
            self.thread.join()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="")
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    Engine(args.weights, args.device).loop()


if __name__ == "__main__":
    main()
