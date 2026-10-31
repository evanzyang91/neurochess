# Running on Lichess

Lichess lets engines play through BOT accounts. A BOT account gets normal
ratings per time control, but it cannot use matchmaking or tournaments: it
plays other bots and humans who challenge it.

## 1. Create a BOT account

1. Register a **new** Lichess account. An account that has played any game
   cannot be upgraded.
2. Create an API token with the `bot:play` scope at
   <https://lichess.org/account/oauth/token>.
3. Upgrade the account (this cannot be undone):

   ```bash
   curl -d '' https://lichess.org/api/bot/account/upgrade \
        -H "Authorization: Bearer $LICHESS_TOKEN"
   ```

## 2. Install lichess-bot

```bash
git clone https://github.com/lichess-bot-devs/lichess-bot
cd lichess-bot
pip install -r requirements.txt
cp config.yml.default config.yml
```

## 3. Point it at the engine

lichess-bot starts one executable, so wrap the module in a script:

```bash
cat > engines/neurochess.sh <<'EOF'
#!/usr/bin/env bash
source /path/to/neurochess/.venv/bin/activate
exec python -m neurochess.uci --weights /path/to/neurochess/runs/base/best.pt
EOF
chmod +x engines/neurochess.sh
```

Relevant parts of `config.yml` (key names follow `config.yml.default`; check
them against the version you cloned):

```yaml
token: "your-token"
engine:
  dir: "./engines"
  name: "neurochess.sh"
  protocol: "uci"
  ponder: false
  uci_options:
    BatchSize: 32
    MoveOverhead: 300      # raise if you lose on time with moves to spare
challenge:
  concurrency: 1           # one game at a time; the GPU is the bottleneck
  variants: [standard]
  time_controls: [rapid]
  modes: [rated, casual]
  min_base: 600
  max_base: 900
  max_increment: 10
matchmaking:
  allow_matchmaking: true  # challenge other bots to build up a rating
  challenge_initial_time: [600]
  challenge_increment: [0]
```

Start it with `python lichess-bot.py`.

## Tips

- Run a few casual games first and watch the clock usage.
- Loading the weights takes a few seconds; the engine does this on `isready`,
  before the clock starts.
- A provisional rating swings widely. Judge strength after 50 or more rated
  games, and use `scripts/arena.py` for controlled comparisons.
