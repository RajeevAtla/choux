# Leela Chess Zero in JAX-JS

This implementation evaluates published historical Leela Chess Zero format-1 weights with JAX-JS Wasm. It implements the legacy 120-plane input, convolutional and residual layers, 1,924 move logits, and scalar value head. A compact PUCT search uses the network's move priors and position values. Modern protobuf and transformer checkpoints require additional implementations. [Original network implementation](https://github.com/LeelaChessZero/lczero/blob/master/src/Network.cpp) · [Modern weight format](https://lczero.org/dev/backend/weights/)

## Run the experiment

From the repository root, create the ignored `self-play/lc0` directory and download either checkpoint from the [public historical weight archive](https://github.com/glinscott/lczero-weights).

| Checkpoint                                                                                                           | Architecture                     | SHA-256                                                            |
| -------------------------------------------------------------------------------------------------------------------- | -------------------------------- | ------------------------------------------------------------------ |
| [weights.txt.gz](https://raw.githubusercontent.com/glinscott/lczero-weights/master/weights.txt.gz)                   | 8 channels, zero residual blocks | `0ef7e3d3106017dd8e28443a2f6a1b2c002d7d8b7bebb6640fa1c72c73cbfec4` |
| [kbb1-64x6-260000.txt.gz](https://raw.githubusercontent.com/glinscott/lczero-weights/master/kbb1-64x6-260000.txt.gz) | 64 channels, six residual blocks | `1c1ff3ff9e61f009377a30fa0bdf789d13c62436aed35c005b01a13ab62cbff1` |

```sh
bun experiments/lc0/run.ts self-play/lc0/weights.txt.gz e2e4 e7e5 g1f3
bun experiments/lc0/run.ts self-play/lc0/kbb1-64x6-260000.txt.gz
```

UCI moves after the checkpoint recreate the position and its history. The command evaluates that position twice and reports the first and second inference times, the scalar value from the side to move, and a legal-move policy. These are local inference timings. A moving search budget also has to cover move generation and multiple evaluations.

## Self-play integration

The hourly batch reserves one game for Leela versus Leela. Actions downloads a pinned six-block checkpoint and verifies its SHA-256 before use. The game uses four PUCT simulations per move and emits sampled root visit distributions as sparse Pgx action probabilities. The existing Choux policy trainer reads these alongside mctx policies. The artifact records the Leela checkpoint hash and the game's actual result when it finishes.

To generate one Leela-only game locally with the default weights path, run:

```sh
bun run self-play self-play/leela-games.jsonl public/model.f32 1 24 leela-example 0 0 1
```

Set `CHOUX_LEELA_WEIGHTS` to override the default path. The manual workflow exposes a **leela_games** input. Leela's weights are fixed during generation. Choux learns from the resulting games and policies.

## How Lc0 learns from self-play

1. **Generate games.** Volunteer clients obtain work and weights, then run the native engine in self-play mode. The games use tree search to choose moves and can use root noise or temperature to explore. The client uploads the generated training data. [Lc0 architecture overview](https://lczero.org/dev/overview/) · [Lc0 client](https://github.com/LeelaChessZero/lczero-client) · [Engine flags](https://github.com/LeelaChessZero/lc0/blob/master/FLAGS.md)
2. **Keep search targets and game outcomes.** A training position includes board history and search output. The primary policy target is the distribution of root visits. The value targets can include the final win/draw/loss result and a separate search-derived estimate. The selected heads and losses depend on the training configuration. [Training heads](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/heads.md)
3. **Shuffle and train centrally.** The documented loader keeps a bounded window of recent chunks, shuffles across games and frames, and can rescore suitable positions with tablebases. The training daemon waits for enough new data, trains the configured network, then exports and uploads the checkpoint. Workers can use the new weights on later games. [Data loader](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/loader.md) · [Training daemon](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/architecture.md)

Choux already records sparse mctx policies in part of its self-play. The closest experiment to Lc0's loop would use those policies and completed-game results to fine-tune a shared value-and-policy network, with a bounded pool of replay chunks from several model versions. Keep search-derived targets and final game outcomes separate so capped games can teach move preferences without being labeled draws.
