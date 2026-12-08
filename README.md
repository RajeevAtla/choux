# choux

light and fluffy (like the pastry) way to play chess in your browser

Play at [rajeevatla.com/choux](https://rajeevatla.com/choux/) or run `bun install --frozen-lockfile` and `bun run dev` locally. Choose White or Black to start a game. The Svelte app uses `chess.js` for legal moves and a Wasm worker for the model. The worker scores every first move, then checks the opponent's best reply to up to eight candidates within a soft 200 ms search budget.

The theme follows your device by default. Use the **Theme** control to choose Light or Dark. The chess sprite is by Cburnett and Rfc1394, adapted by [cm-chessboard](https://github.com/shaack/cm-chessboard), under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

Choux uses Azo Sans and Chassi L by [R-Typography](https://www.r-typography.com/fonts), bundled with the foundry's permission. The font files are third-party assets and are subject to R-Typography's terms.

## Inference benchmark

Open **Engine & model** below the game and choose **Run benchmark**. The worker loads a seeded dummy checkpoint and compares JAX-JS Wasm and WebGPU. The warm numbers cover browser round-trip inference on synthetic features. They exclude chess move generation and search.

Use Wasm as the initial engine backend. On Chrome 158 on Windows (Core i9-13905H, Intel Gen12LP WebGPU adapter), Wasm had lower startup and warm inference latency for both batch sizes. The production build was served under `/choux/` with cross-origin isolation disabled, matching the deployment path shape and header requirements.

| Backend | Cold start | 64 positions, warm P95 | 512 positions, warm P95 |
| ------- | ---------: | ---------------------: | ----------------------: |
| Wasm    |   320.3 ms |                2.40 ms |                13.10 ms |
| WebGPU  |  1301.5 ms |                9.40 ms |                55.40 ms |

`bun run biome:check` checks formatting and lint, `bun run biome:format` applies formatting, and `bun run check` runs Svelte and TypeScript diagnostics. `bun run build` produces `dist/` with relative asset paths for GitHub Pages. Repository Pages settings should use **GitHub Actions** as the publishing source.

## Network

Choux is a fully connected JAX-JS value network with shape **782 → 64 → 1**. For a batch of `B` positions it takes a `B × 782` Float32 tensor, applies a 64-unit ReLU layer, and returns a `B × 1` tensor of linear scores from the side-to-move's perspective. The chess search uses these scores to rank legal moves.

Each input row contains 768 piece-square flags (12 planes of 64 squares arranged by side to move and opponent), four castling flags, eight en passant file flags, the half-move clock clamped at 100 and divided by 100, and a flag for Black to move. The encoder flips the board ranks for Black so pieces on each side have a consistent orientation.

| Tensor         | Shape      | Trainable parameters |
| -------------- | ---------- | -------------------: |
| Hidden weights | `782 × 64` |               50,048 |
| Hidden bias    | `64`       |                   64 |
| Output weights | `64 × 1`   |                   64 |
| Output bias    | `1`        |                    1 |
| **Total**      |            |           **50,177** |

[`public/model.f32`](public/model.f32) stores those four tensors in order as raw little-endian Float32 values. The value-only checkpoint is **200,708 bytes**. A checkpoint with the optional 785-weight move policy is **203,848 bytes**.

## Training

The first checkpoint trained on 6,405 positions and reached a mean absolute error of 0.331 on 707 held-out positions, down from 0.516 with random weights. Run `bun run train` to train from scratch and `bun run evaluate public/model.f32 --matches` to compare against random and material-only opponents.

The [teacher](scripts/teacher.ts) tries all legal moves one ply ahead and labels the position with its best score from the current player's point of view. Static scores use material (pawn 100, knight 320, bishop 330, rook 500, queen 900), placement, and check. A move that checkmates scores 1,200 and a move that draws scores zero. Dividing by 1,200 and clamping to `[-1, 1]` gives the network's training target. Game outcomes are recorded separately from these labels.

In four games against each baseline, Choux won one game against random moves and lost one against material-only search. The other six games reached the 160-ply cap. Choux led in material in all three unfinished games against random play and trailed in all three against material-only search.

After a completed game, **Share game for training** opens a prefilled public GitHub issue with the moves, side, result, and checkpoint SHA-256. Players decide whether to submit the issue on GitHub.

Opening a valid **Choux training game** issue queues retraining using that submission, other collected issue games, and recent self-play batches.

The retraining workflow closes valid training-game issues after it has saved the accepted dataset. Invalid or incomplete submissions remain open.

Training starts after each successful hourly **Self-play dataset** run on `main` and includes the batch that triggered it. Scheduled retraining starts from the last published checkpoint. To retrain on demand, choose **Check code** in the Actions tab and select **retrain**. The runner replays submitted games to verify legality and the result, deduplicates by move sequence, and records accepted games in `data/games.jsonl`. Training samples from up to 256 recent issue games and up to six available self-play batches, including recent batches from scheduled and manually triggered runs on `main`. The training report counts the games and positions used from each source after deduplication.

Training checks mean absolute error (MAE) on a fixed holdout set after each epoch. It keeps the checkpoint with the lowest validation MAE and stops after four consecutive epochs without a new best, with a maximum of 36 epochs. The training report records how many epochs ran and which epoch produced the best checkpoint. The workflow runs a chess smoke test and retains the incumbent if the candidate regresses. The build receives the selected checkpoint as an Actions artifact and deploys it with the static app. Git stores the accepted dataset and checkpoint so subsequent builds can reuse them.

### Stockfish comparison

Training uses Stockfish to rescore selected issue and self-play positions, including positions where Choux's preferred move loses expected score. It samples Stockfish targets for about 15% of training examples and uses 48 separate Stockfish-labeled positions for early stopping and validation. The optional move policy learns from Stockfish scores for several legal moves per position, then helps order browser search. Older checkpoints still load without a policy.

Add `?search=tactical` to the browser URL to try time-bounded iterative search with tactical extensions. Run `bun run benchmark:matches <candidate> <incumbent> <report>` to play paired openings against a node-limited Stockfish opponent and the incumbent. Add `--search-ab` and pass the same checkpoint twice to compare the tactical search with the baseline. Set `STOCKFISH` to the executable if it is outside PATH. To produce the report in Actions, enable **match_benchmark** along with **retrain** under **Check code → Run workflow**.

[DeepMind's mctx](https://github.com/google-deepmind/mctx) runs offline through the [Python JAX chess bridge](experiments/mctx). The bridge reads a Choux checkpoint and searches exact [Pgx chess](https://www.sotets.uk/pgx/chess/) transitions. Browser play uses a JAX-JS adaptation of Gumbel MuZero search with chess.js transitions by default. Add `?search=baseline` to use the previous search.

The [engine training plan](docs/engine-training-plan.md) covers the Pgx action bridge, same-checkpoint mctx benchmarks, search targets from self-play, and the warm-start experiment.

Every retrain compares the candidate and incumbent against [Stockfish 18](https://github.com/official-stockfish/Stockfish/releases/tag/sf_18) on 202 fixed opening, middlegame, and endgame positions excluded from training. The expanded suite retains the original 22 and adds 180 positions from seeded continuations. Compare scores only within the same suite version. Choux gets the same 200 ms search budget as browser play. At 20,000 nodes per search, Stockfish estimates win, draw, and loss probabilities for its best move and for each chosen move. The benchmark reports the average expected-score points lost (`win + draw / 2`) and agreement with Stockfish's best move. A candidate must pass the validation MAE gate and chess smoke test and match or beat the incumbent's Stockfish mean loss before deployment.

The `stockfish-benchmark` Actions artifact contains the per-position report and validation metrics. The compact `public/model-history.jsonl` file records each run's summary, including rejected candidates, and feeds the **Model history** table in **Engine & model**.

### Self-play dataset

At 27 minutes past each hour, **Self-play dataset** generates 12 baseline self-play games, 16 mctx self-play games, and four games against Stockfish 18. Choux plays each color twice against Stockfish. Games start with six opening plies and are capped at 96 plies. Self-play uses seeded random openings. Stockfish games use seeded pairs from a separate opening list and a budget of 4,000 nodes per search. For sampled positions after those openings, Stockfish's expected score for the side to move is mapped from `[0, 1]` to `[-1, 1]` and used in place of the heuristic teacher. The [Lc0 transformer experiment](experiments/lc0) can also run in browser play and produce search distributions for local self-play. Scheduled batches generate no Leela games while transformer search parity is being evaluated.

Each run uploads `games.jsonl` as the **choux-self-play** artifact. Choose **Self-play dataset → Run workflow** to generate a downloadable artifact on demand. Each row records the move sequence, checkpoint SHA-256, seed, and result. Stockfish games also record the opponent, its color, and scores keyed by ply. A `null` result means the game reached the cap.

To generate a smaller batch locally and use it for training, run:

```sh
bun run self-play self-play/games.jsonl public/model.f32 4 80 example
bun run train self-play/candidate.f32 data/games.jsonl public/model.f32 self-play/games.jsonl
```

Set `STOCKFISH` to the executable path and add a final argument, such as `2` after `example`, to replace that many self-play games with Stockfish games.
