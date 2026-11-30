#!/usr/bin/env bash
# A longer training run on fresh positions, weighted toward where the bot
# actually plays. Game analysis showed 56% of its moves come in simplified
# positions (six or fewer knights, bishops, rooks and queens on the board) and
# that most of the ground it loses to stronger engines is lost there, while
# only about 40% of its original training data was of that kind. This run
# uses 24 million positions it has never seen, 54% of them simplified.
#
#     bash scripts/train_overnight.sh            # about 7 hours in total
#     HOURS=5 bash scripts/train_overnight.sh    # a different time budget
#
# Safe to rerun: finished data sets are kept and training resumes.
set -eu   # no pipefail on purpose: curl is cut off once enough positions are read
cd "$(dirname "$0")/.."
T0=$(date +%s)

URL=${URL:-https://database.lichess.org/lichess_db_eval.jsonl.zst}
HOURS=${HOURS:-7}
RATE=${RATE:-1150}            # training positions per second on this machine (see scripts/bench.py)
OUT=${OUT:-runs/small-v2}
END_N=${END_N:-13000000}
GEN_N=${GEN_N:-11000000}
SKIP=${SKIP:-13000000}
SHARD=${SHARD:-524288}
LR=${LR:-3e-4}
if [ -z "${BASE:-}" ]; then
  BASE=runs/small/last.pt; [ -f runs/small-ft/last.pt ] && BASE=runs/small-ft/last.pt
fi
KEEP_AWAKE=""; command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"
echo "starting from $BASE, time budget $HOURS h, output $OUT"

# Lines used so far: every 4th from line 0 (first run), simplified positions on
# odd lines and the first few million lines of residue 2 (fine-tune). So take
# simplified positions from residue 2 past that point, and everything else
# from the odd lines, where only simplified positions were taken before.
if [ ! -d data/v2_end ]; then
  echo "== simplified positions =="
  rm -rf data/v2_end.tmp
  curl -sL "$URL" | python scripts/prepare_evals.py - --out data/v2_end.tmp --prefix end2 \
      --num-workers 4 --worker 2 --skip-lines "$SKIP" --max-pieces 6 \
      --max-positions "$END_N" --shard-size "$SHARD"
  mv data/v2_end.tmp data/v2_end
fi
if [ ! -d data/v2_gen ]; then
  echo "== other positions =="
  rm -rf data/v2_gen.tmp
  curl -sL "$URL" | python scripts/prepare_evals.py - --out data/v2_gen.tmp --prefix gen2 \
      --num-workers 2 --worker 1 --min-pieces 7 \
      --max-positions "$GEN_N" --shard-size "$SHARD"
  mv data/v2_gen.tmp data/v2_gen
fi

VAL=""
ls data/val/*.npz >/dev/null 2>&1 && VAL="$VAL data/val"
ls data/val_end/*.npz >/dev/null 2>&1 && VAL="$VAL data/val_end"
if [ -z "$VAL" ]; then   # no held-out sets from earlier runs: set one shard aside
  mkdir -p data/val_end && mv "$(ls data/v2_end/*.npz | head -1)" data/val_end/ && VAL="data/val_end"
fi
VAL_TRAIN=$(echo $VAL | awk '{print $NF}')

mkdir -p "$OUT"
if [ ! -f "$OUT/steps.txt" ]; then
  # Fit the schedule to what is left of the time budget after data preparation.
  python - "$T0" "$HOURS" "$RATE" > "$OUT/steps.txt" <<'PY'
import sys, time
t0, hours, rate = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
left = hours * 3600 - (time.time() - t0) - 600
print(int(min(max(left * rate / 512, 4000), 60000)))
PY
fi
STEPS=${STEPS:-$(cat "$OUT/steps.txt")}
echo "data ready after $(( ($(date +%s) - T0) / 60 )) min; training for $STEPS steps"

echo "== before =="
python scripts/eval_checkpoint.py --weights "$BASE" --data $VAL

echo "== training =="
if [ -f "$OUT/last.pt" ]; then START="--resume $OUT/last.pt"; else START="--init $BASE"; fi
$KEEP_AWAKE python -m neurochess.train --data data/v2_end data/v2_gen --val $VAL_TRAIN $START \
    --lr "$LR" --warmup 1000 --batch-size 512 --steps "$STEPS" --workers 2 --mix 8 \
    --eval-every 4000 --save-every 2000 --out "$OUT"

echo "== before and after =="
python scripts/eval_checkpoint.py --weights "$BASE" "$OUT/last.pt" --data $VAL
echo "done in $(( ($(date +%s) - T0) / 60 )) min: new weights in $OUT/last.pt ($BASE is untouched)"
