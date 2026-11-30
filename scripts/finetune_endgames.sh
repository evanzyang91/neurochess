#!/usr/bin/env bash
# Fine-tune a trained network on simplified positions (few pieces left), where
# game analysis showed most of the points being lost, mixed with fresh general
# positions so it does not forget the rest. About 20 minutes of data
# preparation, then roughly two hours of training on an Apple Silicon laptop.
#
#     bash scripts/finetune_endgames.sh
#
# Safe to rerun: finished data sets are kept and training resumes.
# Override with environment variables, e.g.  STEPS=8000 bash scripts/finetune_endgames.sh
set -eu   # no pipefail on purpose: curl is cut off once enough positions are read
cd "$(dirname "$0")/.."

URL=${URL:-https://database.lichess.org/lichess_db_eval.jsonl.zst}
BASE=${BASE:-runs/small/last.pt}
OUT=${OUT:-runs/small-ft}
STEPS=${STEPS:-16000}
END_N=${END_N:-6000000}
GEN_N=${GEN_N:-3000000}
SHARD=${SHARD:-524288}
KEEP_AWAKE=""; command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"

# The first run trained on every 4th line starting at line 0. These use other lines.
if [ ! -d data/ft_end ]; then
  echo "== simplified positions (odd lines of the database) =="
  rm -rf data/ft_end.tmp
  curl -sL "$URL" | python scripts/prepare_evals.py - --out data/ft_end.tmp --prefix end \
      --num-workers 2 --worker 1 --max-pieces 6 --max-positions "$END_N" --shard-size "$SHARD"
  mkdir -p data/val_end
  if [ "$(ls data/ft_end.tmp | wc -l)" -gt 1 ]; then   # hold one shard out for measuring
    mv data/ft_end.tmp/end-w1-00000.npz data/val_end/
  else
    cp data/ft_end.tmp/end-w1-00000.npz data/val_end/
  fi
  mv data/ft_end.tmp data/ft_end
fi
if [ ! -d data/ft_gen ]; then
  echo "== fresh general positions =="
  rm -rf data/ft_gen.tmp
  curl -sL "$URL" | python scripts/prepare_evals.py - --out data/ft_gen.tmp --prefix gen \
      --num-workers 4 --worker 2 --max-positions "$GEN_N" --shard-size "$SHARD"
  mv data/ft_gen.tmp data/ft_gen
fi

VAL="data/val_end"; [ -d data/val ] && VAL="data/val data/val_end"
echo "== before =="
python scripts/eval_checkpoint.py --weights "$BASE" --data $VAL

echo "== training =="
if [ -f "$OUT/last.pt" ]; then START="--resume $OUT/last.pt"; else START="--init $BASE"; fi
$KEEP_AWAKE python -m neurochess.train --data data/ft_end data/ft_gen --val data/val_end $START \
    --lr 1e-4 --warmup 500 --batch-size 512 --steps "$STEPS" --workers 2 \
    --eval-every 2000 --save-every 2000 --out "$OUT"

echo "== before and after =="
python scripts/eval_checkpoint.py --weights "$BASE" "$OUT/last.pt" --data $VAL
echo "done: new weights in $OUT/last.pt (the old ones in $BASE are untouched)"
