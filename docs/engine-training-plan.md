# Choux engine training plan

Choux can improve its browser play by collecting a broader set of training positions,
learning a move distribution alongside position value, and promoting checkpoints
based on paired games at its browser search budget. Keep the deployed engine in
JAX-JS and use Python JAX experiments offline. This plan draws on the primary
papers, implementation documentation, and public datasets listed below. It
covers a curated set of primary sources and directly relevant project material.

## First implementation

- The browser bridge exposes the Pgx chess-v2 4,672-action encoding, legal
  mask, and mover-perspective rewards and discounts. It uses chess.js for exact
  host-side rule transitions and preserves game history. The JAX-JS search
  ports mixed-value action selection and keeps tree orchestration in TypeScript.
- Browser play uses mctx by default. Compare it to the previous search with
  `bun run benchmark:strength public/model.f32 public/model.f32 self-play/mctx-ab.json --mctx-ab`.
  Use the same flag with `benchmark:matches` for paired games.
- Hourly self-play uses mctx for four games and records sampled sparse action
  distributions. Retraining consumes these alongside Stockfish targets. Set
  **mctx_games** on a manual **Self-play dataset** run to change that mix.
- On a manual **Check code** retrain, **warm_start** initializes the value
  network from the incumbent and lowers the learning rate. Leaving it off
  provides the fresh-training control.

## What to borrow

| System           | What it does                                                                                                                                                                                | What Choux can use                                                                                                                                                                                                                                                                                                                                                                    |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| AlphaZero        | Learns a policy from root search counts and a value from the final self-play result. Its network guides the next round of tree searches.                                                    | Record a sparse distribution over legal root moves. Train on search targets and use the learned policy to guide later self-play. [AlphaZero paper](https://arxiv.org/abs/1712.01815)                                                                                                                                                                                                  |
| Leela Chess Zero | Generates games with released networks, collects them in chunks, and shuffles frames from different games for training. Its network formats include policy and win/draw/loss heads.         | Keep a rolling buffer of versioned game chunks. Sample across games and model versions and preserve the three result classes as data. [Network runs](https://lczero.org/play/networks/) · [Training loader](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/loader.md) · [Weights format](https://lczero.org/dev/backend/weights/)                                 |
| Stockfish        | Trains its NNUE position evaluator on labeled positions and uses Fishtest to compare complete engines across many games. The team has tested both engine-generated and rescored Leela data. | Separate evaluator quality from playing strength. Test data mixtures empirically and use color-swapped games to compare the candidate and incumbent under a fixed budget. [NNUE training data](https://github.com/official-stockfish/nnue-pytorch/wiki/Training-datasets) · [Fishtest mathematics](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html) |
| Pgx and mctx     | Pgx supplies vectorized chess transitions and legal-action masks in Python JAX. Mctx implements batched search, including Gumbel search for small simulation budgets.                       | Use exact chess transitions in the offline experiment. Export move distributions as training data and benchmark any browser adaptation on its own device and time budget. [Pgx chess](https://www.sotets.uk/pgx/chess/) · [Mctx](https://github.com/google-deepmind/mctx) · [Gumbel search paper](https://openreview.net/forum?id=bERaNdoegnO)                                        |

## Public data and artifacts

| Source                           | First experiment                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Lichess open database            | Select a bounded set of rated standard games for positions and openings, or use the published Stockfish analyses to nominate candidate moves. The analysis export includes search depth, nodes, and principal variations. Rescore a sample with the same pinned teacher used by Choux before mixing labels, because the export contains evaluations from different Stockfish builds and search budgets. [Lichess open database](https://database.lichess.org/) |
| Stockfish Fishtest PGNs          | Use a specifically pinned test archive to source varied game positions or inspect failure patterns. Record the test ID, book, time control, and checksum. Check the selected archive's terms before redistributing it. [Fishtest PGN documentation](https://official-stockfish.github.io/docs/fishtest-wiki/PGN-Files.html) · [PGN archive](https://huggingface.co/datasets/official-stockfish/fishtest_pgns)                                                  |
| Stockfish NNUE data              | Treat binpacks as a later value-label experiment if PGNs and native labeling leave a coverage gap. Keep conversion and large files outside the Pages build. [Official binpacks](https://huggingface.co/datasets/official-stockfish/master-binpacks) · [Training workflows](https://github.com/official-stockfish/nnue-pytorch/wiki/Basic-training-procedure-(training-workflows))                                                                              |
| Leela training games and weights | Use the documented game chunks and public weights as references for a future policy-target importer. Verify access and terms for an individual run before adding it. Keep Choux checkpoints trained in this project. [Leela training documentation](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/README.md) · [Published networks](https://lczero.org/play/networks/)                                                                    |
| AlphaZero published match games  | Use the published samples to inspect opening choices or test PGN import. They are match records, so use the sparse policy target from Choux's own search when teaching visit distributions. [DeepMind's AlphaZero resources and sample games](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)                                                                                                                                |

## Implementation order

### 1. Freeze a baseline

- Pin the incumbent checkpoint hash, engine revision, Stockfish executable hash,
  evaluation suites, and opening list. Keep the current 22-position benchmark as
  a fast regression check and compare browser search modes at the same 200 ms
  target. Report actual p50 and p95 move times on a desktop and a mobile browser.
- Start with 24 paired openings for a screening match and use up to 100 different
  pairs for a release decision when the short match looks promising. Play each
  candidate versus the incumbent and a pinned node-limited Stockfish opponent
  with both colors. Report win/draw/loss, capped games separately, and an interval
  that resamples whole opening pairs. Keep the result inconclusive if the
  interval spans meaningful gains and losses. Add a second fixed Stockfish node
  budget if the first produces almost all losses.
- Freeze separate opening families and games for training, validation, and
  release testing. Deduplicate transpositions by board, side, castling, and
  en-passant fields across those splits. Keep full history or explicit terminal
  state for positions whose value depends on repetition or move counters.

### 2. Improve Stockfish distillation

- Preserve the hourly Choux self-play and issue collection. Start one additional
  bounded experiment with up to 10,000 sampled positions from versioned bundles.
  Include ordinary play, Choux mistakes, and decisive endings. Balance color,
  game phase, and advantage. Limit positions per game to reduce duplication.
- Generate labels from a pinned Stockfish version and node budget. Store
  side-to-move win/draw/loss when available, label provenance, and scores for
  several legal moves. Use teacher WDL for unfinished games when present. Give
  terminal outcomes their actual win, draw, or loss class.
- Compare the existing roughly 15% teacher-labeled sampling share with 30% and
  50% at the same number of optimizer updates. Compare fresh initialization
  with warm-starting the published checkpoint as a separate experiment. Keep
  raw values and run both through the same fixed validation and match tests.
- Retain the small network first. Try a WDL value head and a sparse move-policy
  loss on sampled legal moves before increasing network width. Track value MAE,
  policy ranking, and full-game results separately. Give precedence to paired
  match strength and latency when position metrics disagree.

### 3. Distill stronger search

- Use the existing [Python mctx bridge](../experiments/mctx/README.md) to run
  32, 64, and 128 simulations on the same capped set of 256 replayable
  positions. Compare uniform and learned legal priors where available. Save
  the improved root policy and measure legal move parity, policy agreement,
  Stockfish move loss, and positions per second. Verify promotions, castling,
  en passant, terminal discounts, and repetitions against the browser engine.
- If offline root policies improve held-out moves, export sparse UCI-move
  distributions as a versioned artifact. Train the JAX-JS policy from those
  distributions and compare it with the Stockfish-distilled policy under the
  same search. The browser and offline experiment share Pgx action IDs and use
  replay histories to interpret each side-relative action.
- Test a small rolling self-play batch generated with the strongest measured
  mode. Play against a recent checkpoint as well as the current one to retain
  opponent diversity. Keep browser baseline, tactical, and Gumbel-style modes
  comparable with the same weights and soft move deadline. Require paired
  results before claiming a strength gain.

## Run and publish

Keep hourly generation and retraining bounded. Put larger labeling and paired
evaluation in a manual or nightly Actions job. Start with a 30-minute limit,
save completed opening pairs and dataset chunks, and use a later job to resume
an incomplete experiment. Let the fast checks screen hourly candidates, and
require completed paired evaluation before changing the browser default or
calling a checkpoint stronger.

Publish compressed training data and reports as versioned artifacts. Each
manifest should include source and content hashes, game IDs or replayable
moves, data split, random seed, checkpoint and engine hashes, search budget,
teacher settings, and schema version. Keep the accepted compact checkpoint and
summary on Pages. Maintain a reference to the previous checkpoint for rollback.
