#!/usr/bin/env python3
"""Find where the bot loses points in its recorded games.

Replays every game with a strong engine (Stockfish) and measures, for each of
the bot's moves, how much expected score the move gave away. Then it groups
those losses by game phase, clock, and kind of position, and lists the worst
moments. Evaluations are converted to win probability, so "20 points" means
the move turned, say, a 70% position into a 50% one.

    python scripts/analyze_games.py ../lichess-bot/game_records

Needs only python-chess and a UCI engine. The engine is found automatically
under ./tools or on PATH; pass --engine to choose one. Results per game are
cached, so adding new games and rerunning is quick.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict

import chess
import chess.engine
import chess.pgn

WP_K = 0.00368208  # Lichess' centipawn -> win probability curve
PHASES = ("opening", "middlegame", "endgame")


def winprob(score: chess.engine.PovScore, color: chess.Color) -> float:
    s = score.pov(color)
    if s.is_mate():
        return 1.0 if s.mate() > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-WP_K * s.score()))


def phase_of(board: chess.Board) -> str:
    if board.fullmove_number <= 12:
        return "opening"
    pieces = chess.popcount(board.occupied & ~board.pawns & ~board.kings)
    return "endgame" if pieces <= 6 else "middlegame"


def find_engine() -> str | None:
    for path in sorted(glob.glob("tools/**/stockfish*", recursive=True)):
        if os.path.isfile(path) and os.access(path, os.X_OK) and not path.endswith((".gz", ".tar", ".zip")):
            return path
    return shutil.which("stockfish")


def read_games(path: str) -> list[chess.pgn.Game]:
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "*.pgn"), recursive=True))
    games = []
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                if game.headers.get("Variant", "Standard") in ("Standard", "From Position") and game.variations:
                    games.append(game)
    return games


def detect_bot(games: list[chess.pgn.Game]) -> str:
    names = Counter()
    for g in games:
        names[g.headers.get("White", "?")] += 1
        names[g.headers.get("Black", "?")] += 1
    return names.most_common(1)[0][0]


def own_eval(node: chess.pgn.ChildNode, color: chess.Color) -> float | None:
    """The bot's own evaluation recorded with this move, if the PGN has one.
    lichess-bot stores it on the move or on the engine's PV side line."""
    candidates = [node] + [v for v in node.parent.variations if v is not node]
    for cand in candidates:
        ev = cand.eval()
        if ev is not None:
            return winprob(ev, color)
    return None


def ending(game: chess.pgn.Game, board: chess.Board) -> str:
    if "time" in game.headers.get("Termination", "").lower():
        return "time"
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "bare kings"
    if board.halfmove_clock >= 100:
        return "50-move rule"
    if board.is_repetition(3):
        return "repetition"
    return "agreed draw" if game.headers.get("Result") == "1/2-1/2" else "resignation"


def analyse_game(game: chess.pgn.Game, bot: str, engine, limit) -> dict:
    """One record per ply: engine eval for White before the move, best move, and metadata."""
    bot_white = game.headers.get("White") == bot
    board = game.board()
    plies = []
    clocks = {True: None, False: None}
    node = game
    while node.variations:
        nxt = node.variations[0]
        if board.is_game_over():
            break
        info = engine.analyse(board, limit)
        pv = info.get("pv") or []
        mover = board.turn
        clock_after = nxt.clock()
        plies.append({
            "ply": board.ply(), "move_no": board.fullmove_number, "white": mover,
            "wp_white": winprob(info["score"], chess.WHITE),
            "san": board.san(nxt.move), "best": board.san(pv[0]) if pv else None,
            "phase": phase_of(board), "fen": board.fen(),
            "clock": clocks[mover], "spent": (clocks[mover] - clock_after)
            if clocks[mover] is not None and clock_after is not None else None,
            "own": own_eval(nxt, mover) if mover == bot_white else None,
        })
        if clock_after is not None:
            clocks[mover] = clock_after
        board.push(nxt.move)
        node = nxt
    if board.is_checkmate():
        final_white = 0.0 if board.turn else 1.0
    elif board.is_game_over(claim_draw=True):
        final_white = 0.5
    else:
        final_white = winprob(engine.analyse(board, limit)["score"], chess.WHITE)
    result = game.headers.get("Result", "*")
    score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(result)
    if score is not None and not bot_white:
        score = 1.0 - score
    opp_elo = game.headers.get("BlackElo" if bot_white else "WhiteElo", "")
    return {
        "id": game.headers.get("Site", "?").rsplit("/", 1)[-1],
        "opponent": game.headers.get("Black" if bot_white else "White", "?"),
        "opp_elo": int(opp_elo) if opp_elo.isdigit() else None,
        "bot_white": bot_white, "score": score, "ending": ending(game, board),
        "plies": plies, "final_white": final_white,
    }


def bot_moves(rec: dict):
    """Yields (ply record, win prob before, win prob after) for the bot's moves, bot's point of view."""
    plies = rec["plies"]
    for i, p in enumerate(plies):
        nxt = plies[i + 1]["wp_white"] if i + 1 < len(plies) else rec["final_white"]
        before, after = p["wp_white"], nxt
        if not rec["bot_white"]:
            before, after = 1.0 - before, 1.0 - after
        yield p, p["white"] == rec["bot_white"], before, after


def table(title: str, rows: list[tuple], header: tuple) -> list[str]:
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    out = [title, "  " + "  ".join(str(h).ljust(w) for h, w in zip(header, widths))]
    out += ["  " + "  ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in rows]
    return out + [""]


def loss_row(label: str, losses: list[float], opp: list[float] | None = None) -> tuple:
    n = len(losses)
    if not n:
        return (label, 0, "-", "-", "-", "-") + (("-",) if opp is not None else ())
    row = (label, n, f"{100 * sum(losses) / n:.1f}", sum(x >= 0.10 for x in losses),
           sum(x >= 0.20 for x in losses), f"{100 * sum(x >= 0.20 for x in losses) / n:.1f}")
    if opp is not None:
        row += (f"{100 * sum(opp) / len(opp):.1f}" if opp else "-",)
    return row


def report(records: list[dict], bot: str) -> tuple[list[str], list[str]]:
    out: list[str] = []
    detail: list[str] = []
    records = [r for r in records if r["score"] is not None]
    n = len(records)
    w = sum(r["score"] == 1.0 for r in records)
    d = sum(r["score"] == 0.5 for r in records)
    lost = n - w - d
    out.append(f"=== {bot}: {n} games, +{w} ={d} -{lost}, score {100 * (w + d / 2) / n:.0f}% ===")
    out.append("")

    def wdl(rs):
        ww = sum(r["score"] == 1.0 for r in rs)
        dd = sum(r["score"] == 0.5 for r in rs)
        return f"+{ww} ={dd} -{len(rs) - ww - dd}", (f"{100 * (ww + dd / 2) / len(rs):.0f}%" if rs else "-")

    rows = [("as White",) + wdl([r for r in records if r["bot_white"]]),
            ("as Black",) + wdl([r for r in records if not r["bot_white"]])]
    for lo, hi in ((0, 2400), (2400, 2600), (2600, 2800), (2800, 9999)):
        rs = [r for r in records if r["opp_elo"] is not None and lo <= r["opp_elo"] < hi]
        if rs:
            label = f"vs {lo}-{hi}" if lo and hi < 9999 else (f"vs under {hi}" if not lo else f"vs {lo}+")
            rows.append((label,) + wdl(rs))
    out += table("RESULTS", rows, ("", "record", "score"))

    ends = defaultdict(Counter)
    for r in records:
        ends[{1.0: "wins", 0.5: "draws", 0.0: "losses"}[r["score"]]][r["ending"]] += 1
    out.append("HOW GAMES ENDED")
    for kind in ("wins", "draws", "losses"):
        if ends[kind]:
            out.append(f"  {kind}: " + ", ".join(f"{k} {v}" for k, v in ends[kind].most_common()))
    lengths = [len(r["plies"]) // 2 for r in records]
    out.append(f"  game length: median {statistics.median(lengths):.0f} moves, longest {max(lengths)}")
    out.append("")

    by_phase, opp_phase = defaultdict(list), defaultdict(list)
    by_clock, by_state = defaultdict(list), defaultdict(list)
    eval_gap, overconf, underconf, own_n = defaultdict(list), 0, 0, 0
    worst = []
    for r in records:
        for p, is_bot, before, after in bot_moves(r):
            # When the move played is the engine's own first choice, a drop in
            # the evaluation is the engine changing its mind, not an error.
            same = p["best"] is not None and p["san"] == p["best"]
            if not is_bot:
                opp_phase[p["phase"]].append(0.0 if same else max(0.0, after - before))
                continue
            loss = 0.0 if same else max(0.0, before - after)
            by_phase[p["phase"]].append(loss)
            if p["clock"] is not None:
                c = p["clock"]
                by_clock["5+ min" if c >= 300 else "2-5 min" if c >= 120 else "30s-2min" if c >= 30 else "under 30s"].append(loss)
            state = ("winning (80%+)" if before >= 0.8 else "better (60-80%)" if before >= 0.6 else
                     "level (40-60%)" if before >= 0.4 else "worse (20-40%)" if before >= 0.2 else "losing (<20%)")
            by_state[state].append(loss)
            if p["own"] is not None:
                own_n += 1
                eval_gap[p["phase"]].append(abs(p["own"] - before))
                overconf += p["own"] >= 0.7 and before <= 0.5
                underconf += p["own"] <= 0.3 and before >= 0.5
            if loss >= 0.10:
                item = (loss, r, p, before, after)
                worst.append(item)

    opp_all = [x for ph in PHASES for x in opp_phase[ph]]
    bot_all = [x for ph in PHASES for x in by_phase[ph]]
    rows = [loss_row(ph, by_phase[ph], opp_phase[ph]) for ph in PHASES] + [loss_row("all", bot_all, opp_all)]
    out += table("POINTS GIVEN AWAY PER MOVE, BY PHASE  (win-probability points; lower is better)", rows,
                 ("phase", "moves", "avg loss", "errors 10+", "errors 20+", "20+ per 100", "opponents' avg"))

    order = ("winning (80%+)", "better (60-80%)", "level (40-60%)", "worse (20-40%)", "losing (<20%)")
    out += table("BY KIND OF POSITION (before the bot's move)", [loss_row(k, by_state[k]) for k in order],
                 ("position", "moves", "avg loss", "errors 10+", "errors 20+", "20+ per 100"))
    if by_clock:
        order = ("5+ min", "2-5 min", "30s-2min", "under 30s")
        out += table("BY TIME LEFT ON THE BOT'S CLOCK", [loss_row(k, by_clock[k]) for k in order],
                     ("clock", "moves", "avg loss", "errors 10+", "errors 20+", "20+ per 100"))
    else:
        out += ["BY TIME LEFT: no clock data in these PGNs", ""]

    if own_n:
        rows = [(ph, len(eval_gap[ph]), f"{100 * sum(eval_gap[ph]) / len(eval_gap[ph]):.1f}" if eval_gap[ph] else "-")
                for ph in PHASES]
        out += table("BOT'S OWN EVALUATION vs STOCKFISH (average gap, points)", rows, ("phase", "moves", "avg gap"))
        out.append(f"  thought it was clearly better (70%+) when it was not (50% or less): {overconf} of {own_n} moves")
        out.append(f"  thought it was clearly worse (30% or less) when it was fine (50%+): {underconf} of {own_n} moves")
        out.append("")
    else:
        out += ["BOT'S OWN EVALUATION: not recorded in these PGNs", ""]

    # conversion: what happened after the bot first had a winning position
    had_win = {1.0: 0, 0.5: 0, 0.0: 0}
    convert_moves = []
    never_better = 0
    for r in records:
        traj = [(p, before) for p, is_bot, before, _ in bot_moves(r) if is_bot]
        first = next((i for i, (_, b) in enumerate(traj) if b >= 0.9), None)
        if first is not None:
            had_win[r["score"]] += 1
            if r["score"] == 1.0:
                convert_moves.append(len(traj) - first)
        if r["score"] == 0.0 and max((b for _, b in traj), default=0.5) < 0.6:
            never_better += 1
    total_win = sum(had_win.values())
    out.append("CONVERSION")
    out.append(f"  games where the bot reached a winning position (90%+): {total_win} of {n}")
    if total_win:
        out.append(f"    won {had_win[1.0]}, drew {had_win[0.5]}, lost {had_win[0.0]}")
    if convert_moves:
        out.append(f"    moves needed to finish from there: median {statistics.median(convert_moves):.0f}, "
                   f"longest {max(convert_moves)}")
    if lost:
        out.append(f"  losses where the bot was never better than 60%: {never_better} of {lost}")
    out.append("")

    worst.sort(key=lambda t: -t[0])
    decisive = [t for t in worst if t[1]["score"] < 1.0]
    out.append("BIGGEST SINGLE ERRORS IN GAMES NOT WON")
    for loss, r, p, before, after in decisive[:12]:
        clock = f", {p['clock']:.0f}s left" if p["clock"] is not None else ""
        num = f"{p['move_no']}{'.' if p['white'] else '...'}"
        out.append(f"  {r['id']} vs {r['opponent'][:16]:<16} {num}{p['san']:<7} (best {p['best'] or '?'}) "
                   f"{100 * before:.0f}% -> {100 * after:.0f}%  {p['phase']}{clock}")
    if not decisive:
        out.append("  none of 10 points or more")
    out.append("")

    detail.append("id,opponent,result,move,played,best,before,after,phase,clock,own_eval,fen")
    for loss, r, p, before, after in sorted(worst, key=lambda t: (t[1]["id"], t[2]["ply"])):
        detail.append(",".join(str(x) for x in (
            r["id"], r["opponent"], r["score"], f"{p['move_no']}{'w' if p['white'] else 'b'}", p["san"], p["best"],
            f"{before:.3f}", f"{after:.3f}", p["phase"], p["clock"] if p["clock"] is not None else "",
            f"{p['own']:.3f}" if p["own"] is not None else "", p["fen"])))
    return out, detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games", nargs="?", default="../lichess-bot/game_records", help="PGN file or folder of PGN files")
    ap.add_argument("--engine", default="", help="UCI engine to analyse with (default: look in ./tools, then PATH)")
    ap.add_argument("--bot", default="", help="the bot's name (default: the player who appears in every game)")
    ap.add_argument("--time", type=float, default=0.1, help="engine seconds per position")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--max-games", type=int, default=0, help="only the most recent N games")
    ap.add_argument("--out", default="analysis", help="prefix for the report, error list and cache files")
    args = ap.parse_args()

    engine_path = args.engine or find_engine()
    if not engine_path:
        sys.exit("no engine found: pass --engine /path/to/stockfish")
    games = read_games(args.games)
    if not games:
        sys.exit(f"no games found in {args.games}")
    bot = args.bot or detect_bot(games)
    games = [g for g in games if bot in (g.headers.get("White"), g.headers.get("Black"))]
    if args.max_games:
        games = games[-args.max_games:]

    cache_path = f"{args.out}_cache.json"
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    todo = sum(1 for g in games if f"{g.headers.get('Site')}|{g.end().ply()}|{args.time}" not in cache)
    positions = sum(g.end().ply() for g in games)
    print(f"{len(games)} games of {bot}, {positions:,} positions, engine {os.path.basename(engine_path)} "
          f"at {args.time}s each; {todo} games to analyse (about {todo * positions / max(len(games), 1) * args.time / 60:.0f} min)",
          flush=True)

    engine = chess.engine.SimpleEngine.popen_uci(engine_path)
    wanted = {"Threads": args.threads, "Hash": args.hash}
    engine.configure({k: v for k, v in wanted.items() if k in engine.options})
    limit = chess.engine.Limit(time=args.time)
    records = []
    t0 = time.time()
    try:
        for i, g in enumerate(games):
            key = f"{g.headers.get('Site')}|{g.end().ply()}|{args.time}"
            if key not in cache:
                cache[key] = analyse_game(g, bot, engine, limit)
                with open(cache_path, "w") as f:
                    json.dump(cache, f)
                print(f"  {i + 1}/{len(games)} analysed ({time.time() - t0:.0f}s)", flush=True)
            records.append(cache[key])
    finally:
        engine.quit()

    summary, detail = report(records, bot)
    text = "\n".join(summary)
    print("\n" + text)
    with open(f"{args.out}_report.txt", "w") as f:
        f.write(text + "\n")
    with open(f"{args.out}_errors.csv", "w") as f:
        f.write("\n".join(detail) + "\n")
    print(f"saved {args.out}_report.txt and {args.out}_errors.csv (every error of 10+ points, with positions)")


if __name__ == "__main__":
    main()
