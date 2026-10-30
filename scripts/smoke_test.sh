#!/usr/bin/env bash
# End-to-end check on toy data: generate games, build shards, train the tiny
# preset for a minute on CPU, then let the engine pick a move.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${1:-/tmp/neurochess-smoke}
rm -rf "$WORK" && mkdir -p "$WORK"
python scripts/make_toy_pgn.py --games 200 --out "$WORK/toy.pgn"
python scripts/prepare_pgn.py "$WORK/toy.pgn" --out "$WORK/shards" --shard-size 8192
python -m neurochess.train --data "$WORK/shards" --preset tiny --batch-size 256 --steps 300 \
    --warmup 50 --workers 0 --log-every 100 --out "$WORK/run"
printf 'uci\nisready\nposition startpos\ngo nodes 200\n' | (cat; sleep 5; echo quit) \
    | python -m neurochess.uci --weights "$WORK/run/last.pt" | grep -E "bestmove|info depth"
echo "smoke test passed"
