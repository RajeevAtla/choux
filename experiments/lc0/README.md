# Leela Chess Zero in JAX-JS

The transformer experiment targets the official **T1 256×10** checkpoint with its 112-plane input, 1,858 policy logits, WDL, and moves-left outputs. Export the original protobuf using the pinned native Lc0 release and use that same checkpoint to establish a native reference. [Official networks](https://lczero.org/play/networks/bestnets/) · [Modern weight format](https://lczero.org/dev/backend/weights/)

## Historical network diagnostic

The separate historical inference runner remains available for legacy checkpoints. These weights are excluded from Choux self-play.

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

## Transformer inference and self-play

Use [Lc0 v0.32.1](https://github.com/LeelaChessZero/lc0/releases/tag/v0.32.1) and the [T1-256x10-distilled-swa-2432500 checkpoint](https://storage.lczero.org/files/networks-contrib/t1-256x10-distilled-swa-2432500.pb.gz). The compressed checkpoint SHA-256 is `bc27a6cae8ad36f2b9a80a6ad9dabb0d6fda25b1e7f481a79bc359e14f563406`.

The browser can load this network from **Engine → Lc0 transformer**. The Pages build compiles the pinned v0.32.1 converter, verifies the public checkpoint hash, exports ONNX, and stores a gzip-compressed copy in the Pages artifact. The browser downloads the compressed network, currently about 60 MB, and expands it locally in a worker; no position or move is sent to a server. Its expanded ONNX graph is about 80 MB.

Browser play combines the transformer with an 8-simulation PUCT search. It is playable without a native engine or API server, but the tree selection, batching, and pruning do not yet match native Lc0. The native reference runner remains available for comparisons.

To convert the checkpoint locally, then run inference or generate one transformer self-play game:

```sh
lc0 leela2onnx --input=self-play/lc0/t1-256x10.pb.gz --output=self-play/lc0/t1.onnx
bun experiments/lc0/transformer-run.ts self-play/lc0/t1.onnx e2e4 e7e5 g1f3
bun run self-play self-play/leela-games.jsonl public/model.f32 1 24 leela-example 0 0 1
```

Set `CHOUX_LEELA_ONNX` to override the export path. The local game uses four simulations with Choux's compact PUCT search. It records the transformer export hash and sampled root visit distributions for policy training. Matching native Lc0's choices at fixed visits also requires parity for tree selection, backup, batching, and pruning. The hosted schedule has no Leela lane until that engine comparison is ready.

## How Lc0 learns from self-play

The **Check code** retraining run now also exports completed submitted games and recent hourly self-play as a `lc0-supervised-pgn` artifact. This PGN export preserves played moves and game results, so it is suitable for supervised conversion with Lc0's `trainingdata-tool`; it does not preserve the sparse MCTS visit distributions in Choux's JSONL records. The current issue dataset has only 58 games, so it is a conversion proof-of-path, not enough data to train a strong T1 network from random initialization.

1. **Generate games.** Volunteer clients obtain work and weights, then run the native engine in self-play mode. The games use tree search to choose moves and can use root noise or temperature to explore. The client uploads the generated training data. [Lc0 architecture overview](https://lczero.org/dev/overview/) · [Lc0 client](https://github.com/LeelaChessZero/lczero-client) · [Engine flags](https://github.com/LeelaChessZero/lc0/blob/master/FLAGS.md)
2. **Keep search targets and game outcomes.** A training position includes board history and search output. The primary policy target is the distribution of root visits. The value targets can include the final win/draw/loss result and a separate search-derived estimate. The selected heads and losses depend on the training configuration. [Training heads](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/heads.md)
3. **Shuffle and train centrally.** The documented loader keeps a bounded window of recent chunks, shuffles across games and frames, and can rescore suitable positions with tablebases. The training daemon waits for enough new data, trains the configured network, then exports and uploads the checkpoint. Workers can use the new weights on later games. [Data loader](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/loader.md) · [Training daemon](https://github.com/LeelaChessZero/lczero-training/blob/master/docs/architecture.md)

### AlphaZero-style trajectory data

The hourly Actions job runs four experimental Mctx self-play games from the initial position on the standard `ubuntu-latest` CPU runner. Those games search on every move (including the opening), sample from root visits for the first 30 plies, then choose the highest-visit move. Each JSONL game record stores:

- the complete move sequence and final `result` (`w`, `b`, `draw`, or `null` if the ply cap ended the game);
- `policyTargets`, sparse root visit probabilities keyed by ply in the existing Pgx action space;
- `lc0PolicyTargets`, the same sparse visit targets converted to LC0 classical move indices;
- `valueTargets`, final outcome from the player-to-move perspective at each searched ply (`+1`, `0`, `-1`). This is empty for capped games, so they are never mislabeled as draws.

Together, a replayed board position, its root-visit distribution π, and its outcome z form the basic AlphaZero training tuple. The moves reconstruct LC0's 112-plane history input with `encodeClassicalLeela`; records stay compact by storing moves instead of repeating all 7,168 input floats for every ply. The task artifact transfer already makes these records available to the later Actions retraining job. Submitted issue games and older self-play records do not have search distributions, so they are not full AlphaZero tuples; the PGN export is a separate supervised-data path.

The Actions retrainer now uses completed game outcomes as side-to-move value targets at every searched ply, and its Choux move-policy trainer consumes the corresponding root-visit distributions. Capped search games contribute policy targets only. This trains the existing Choux checkpoint; it does not update the Lc0 T1 transformer weights. A native LC0 chunk exporter and optimizer job remain future work, and the `lc0PolicyTargets` index mapping still needs parity validation against the pinned native converter. With 16 mctx games per scheduled batch and a 96-ply cap, the available data is a small proof of the pipeline, not a volume comparable to Lc0's distributed self-play network.
