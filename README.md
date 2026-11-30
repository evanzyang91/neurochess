# neurochess

A chess engine whose only chess knowledge is a neural network. A transformer
looks at the board and outputs a move distribution and a win probability; a
batched Monte-Carlo tree search (PUCT) turns those into a move. There is no
handcrafted evaluation and no alpha-beta search.

**Status:** it plays on Lichess as
[neurochess_ezy](https://lichess.org/@/neurochess_ezy), rated 2600–2700 in
rapid (2676 after 95 rated games, 30 Nov 2026). That is a 14.5M-parameter
network trained on a MacBook (M4 Pro) for about 26 hours in total, with no
cloud GPU. Trained weights are not in the repository; everything needed to
reproduce them is described below.

## How it works

```
Lichess data ──► shards ──► transformer (policy + value) ──► MCTS ──► UCI ──► lichess-bot
                   ▲               ▲                           │                    │
                   │               └──── self-play shards ◄────┘   (optional)       │
                   └──── targeted positions ◄──── game analysis ◄───────────────────┘
```

**Network** (`neurochess/model.py`): encoder-only transformer, one token per
square, always seen from the side to move.

- *Smolgen* attention bias: a small bottleneck network reads the whole
  position and adds a per-head 64×64 bias to the attention logits, so heads
  can follow the real geometry of the position. This is the main
  chess-specific idea from Leela Chess Zero's transformer nets.
- *Attention policy head*: a move's logit is the dot product of its
  from-square and to-square embeddings, plus an offset for under-promotions.
- *Categorical value head*: win probability is predicted as a distribution
  over 64 bins with HL-Gauss targets, which is more stable than scalar
  regression when targets are noisy game results.

**Training data** (`scripts/prepare_*.py`): two supervised sources, mixed freely.

| Source | Policy target | Value target |
| --- | --- | --- |
| Lichess evaluation database (Stockfish multi-PV) | soft distribution over the best lines | win probability of the best line |
| Lichess rated games, filtered by rating and time control | move played | game result, blended with `[%eval]` when present |

**Search** (`neurochess/mcts.py`): PUCT with leaves gathered into batches under
virtual loss, a transposition cache for network outputs, first-play-urgency
reduction, tree reuse between moves, exact scoring of mates and draws, and
early stopping when the runner-up move cannot catch up in the time left.

**Self-play** (`neurochess/selfplay.py`): optional reinforcement fine-tuning
with playout-cap randomisation, so most moves are cheap and only a random
quarter get the full search that becomes a training target.

### A note on "ML-based"

At play time the engine is purely network + MCTS. The strongest training
recipe, however, learns from Stockfish's evaluations, so Stockfish is the
teacher even though it is never consulted during a game. If you want no
Stockfish anywhere, train on human games only (`prepare_pgn.py` without
`--require-eval`, `--eval-weight 0`) and then improve with self-play. Expect a
lower ceiling for the same compute.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                     # a few seconds on CPU
bash scripts/smoke_test.sh # toy end-to-end run, about two minutes on CPU
```

## Training recipe

1. **Get data** from <https://database.lichess.org/>:
   - `lichess_db_eval.jsonl.zst` (the evaluations database)
   - one or more monthly `lichess_db_standard_rated_YYYY-MM.pgn.zst` dumps

2. **Build shards** (roughly 20–40 bytes per position on disk):

   ```bash
   # check the score orientation on a few lines first
   python scripts/prepare_evals.py lichess_db_eval.jsonl.zst --out data/evals --sanity 5

   for i in 0 1 2 3; do
     python scripts/prepare_evals.py lichess_db_eval.jsonl.zst --out data/evals \
         --num-workers 4 --worker $i &
   done; wait

   python scripts/prepare_pgn.py lichess_db_standard_rated_2026-09.pgn.zst \
       --out data/games --min-elo 2200 --min-base 180
   ```

   Move one or two shards into `data/val/` as a held-out set.

3. **Train**:

   ```bash
   python -m neurochess.train --data data/evals data/games --val data/val \
       --preset base --batch-size 1024 --steps 400000 --compile --out runs/base
   ```

4. **Measure** against Stockfish at a capped rating, then against the previous
   checkpoint whenever you change something:

   ```bash
   python scripts/arena.py --weights runs/base/best.pt \
       --opponent "$(which stockfish)" --opponent-elo 2200 --games 100 --movetime 1.0
   ```

5. **Optionally fine-tune on self-play** (many parallel processes with
   different `--seed`), then train with `--init runs/base/best.pt` on a mix of
   self-play and supervised shards at a low learning rate.

### Presets

| Preset | Parameters | Use |
| --- | --- | --- |
| `tiny` | 0.6M | tests and CPU smoke runs |
| `small` | 14.5M | the network that plays on Lichess; fine with ~50M positions |
| `base` | 32M | recommended on a single 24 GB GPU with 100M+ positions |
| `large` | 58M | only worth it with several hundred million positions |

## Strength

Measured, with the `small` preset:

| Opponent | Result | Notes |
| --- | --- | --- |
| Lichess rapid pool, as [neurochess_ezy](https://lichess.org/@/neurochess_ezy) | rated 2600–2700 (2676 after 95 games) | the real measurement |
| Stockfish capped at 2000, 1 s per move | +19 =1 −0 | |
| Stockfish capped at 2600, 1 s per move | +20 =0 −0 | says little: the cap weakens Stockfish with occasional large blunders, which this engine punishes |
| Stockfish at full strength, 1 s per move | +0 =0 −6 | |

The Lichess rating was earned almost entirely against other bots, and Lichess
ratings run higher than over-the-board ones.

How the playing network was trained, all on the Lichess evaluation database:

| Run | Positions | Steps (batch 512) | Time on an M4 Pro |
| --- | --- | --- | --- |
| `runs/small`: from scratch | 30M | 150,000 | about 18 hours |
| `runs/small-ft`: fine-tune on simplified positions | 9M new | 16,000 | about 2 hours |
| `runs/small-v2`: longer run weighted toward simplified positions | 24M new | 52,100 | about 6 hours |

On held-out positions the final network picks Stockfish's first move a little
over half the time. The `base` and `large` presets have not been trained.

## Training on a Mac (Apple Silicon)

PyTorch uses the Mac's GPU through the `mps` backend, and the scripts pick it
automatically. It is slower than a desktop NVIDIA card, so start with the
`small` preset and a slice of the data. This is how the network that plays on
Lichess was trained: the first run below, then the two fine-tuning runs in
the next section.

```bash
brew install zstd
python scripts/bench.py --preset small     # speed check: positions/day and sims/s

# first 30M evaluated positions, streamed so the full file never lands on disk
curl -sL https://database.lichess.org/lichess_db_eval.jsonl.zst | zstd -dc \
    | python scripts/prepare_evals.py - --out data/evals --max-positions 30000000
mkdir -p data/val && mv data/evals/evals-00000.npz data/val/

# caffeinate keeps the machine awake; stop any time and continue with --resume
caffeinate -i python -m neurochess.train --data data/evals --val data/val \
    --preset small --batch-size 512 --steps 150000 --workers 2 --out runs/small
caffeinate -i python -m neurochess.train --data data/evals --val data/val \
    --batch-size 512 --steps 150000 --workers 2 --out runs/small --resume runs/small/last.pt
```

Keep the laptop on power. If `bench.py` reports fewer than about 20M
positions per day, a rented cloud GPU for a day or two is the better route.

## Analyse games and fine-tune

Once the engine has played some games, measure where it loses points and
train on more of those positions.

```bash
# replay saved games with Stockfish: points lost per move, by phase, clock and position type
python scripts/analyze_games.py ../lichess-bot/game_records

# compare checkpoints on held-out shards: top-move accuracy and value error
python scripts/eval_checkpoint.py --weights runs/small/last.pt runs/small-v2/last.pt \
    --data data/val data/val_end

bash scripts/finetune_endgames.sh   # about 2 hours: simplified positions plus general ones
bash scripts/train_overnight.sh     # about 7 hours: a longer run on positions not used before
```

Analysis of the first 48 Lichess games showed few outright blunders (11
errors of 10+ win-probability points in 3,207 moves) and every winning
position converted. The losses were slow ones against opponents rated 2600
and up, with about 70% of the ground given away in simplified positions (six
or fewer knights, bishops, rooks and queens). Both fine-tuning scripts
therefore draw extra positions of that kind, using
`prepare_evals.py --max-pieces 6`, mixed with general positions so the rest
is not forgotten. `--skip-lines` and `--min-pieces` keep each run on
positions the earlier ones never saw.

## Play on Lichess

The bot is [neurochess_ezy](https://lichess.org/@/neurochess_ezy).

The engine speaks UCI:

```bash
python -m neurochess.uci --weights runs/base/best.pt
```

See [docs/lichess.md](docs/lichess.md) for connecting it to a Lichess BOT
account with `lichess-bot`. At 10+0 the time manager spends roughly 13–15
seconds per move in the opening and middlegame, less as the clock runs down,
and never more than a fifth of the remaining time.

## Layout

```
neurochess/
  encoding.py   board → tokens, move ↔ policy index, cp ↔ win probability
  model.py      transformer, smolgen, heads, losses, checkpoints
  data.py       shard writer and streaming loader
  train.py      supervised training loop (AMP, EMA, cosine schedule)
  evaluator.py  batched inference wrapper for search
  mcts.py       batched PUCT search
  timeman.py    clock management
  uci.py        UCI front end
  selfplay.py   self-play data generation
scripts/
  prepare_evals.py  Lichess evaluation database → shards
  prepare_pgn.py    Lichess PGN dumps → shards
  arena.py          matches vs Stockfish or another checkpoint
  bench.py          training and search speed on this machine
  analyze_games.py      where the bot loses points in its recorded games
  eval_checkpoint.py    score checkpoints on held-out shards
  finetune_endgames.sh  fine-tune on simplified positions
  train_overnight.sh    longer run on fresh positions, weighted the same way
  make_toy_pgn.py   toy data for smoke tests
  smoke_test.sh     end-to-end check
```

## Known limits and next steps

- It scores well below 50% against opponents rated 2600 and up, losing level
  games slowly in simplified positions rather than by blundering.
- Only 63M of the roughly 418M positions in the evaluation database have been
  used, and only the `small` preset has been trained.
- The tree search is Python: about 3,000 simulations per second before network
  cost on a laptop-class CPU. Enough for rapid, but a C++ or Rust search core
  is the obvious speed-up.
- Self-play runs one game per process. Batching leaves across many
  simultaneous games would use the GPU far better.
- Ideas worth trying: Gumbel root selection for low-simulation self-play,
  an auxiliary moves-left head for faster conversions, action-value targets
  from multi-PV data, and exporting to ONNX/TensorRT for inference.
