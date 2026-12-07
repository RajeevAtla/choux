import { Chess } from 'chess.js';
import { replay } from '../../src/position';
import { loadTransformerEvaluator } from './transformer-evaluator';

const [, , weights, ...moves] = Bun.argv;
if (!weights)
  throw new Error(
    'Usage: bun experiments/lc0/transformer-run.ts <model.onnx> [uci moves...]',
  );
const game = new Chess();
replay(game, moves);
const model = await loadTransformerEvaluator(await Bun.file(weights).bytes());
const start = performance.now();
const prediction = await model.evaluate(game);
const coldMs = performance.now() - start;
const warmed = performance.now();
const { priors, ...output } = await model.evaluate(game);
const warmMs = performance.now() - warmed;
if (Math.abs(prediction.value - output.value) > 1e-6)
  throw new Error('Repeated transformer evaluation was inconsistent.');
console.log(
  JSON.stringify(
    {
      checkpoint: model.hash,
      fen: game.fen(),
      value: output.value,
      wdl: [...output.wdl],
      movesLeft: output.movesLeft,
      coldMs,
      warmMs,
      policy: [...priors].sort((a, b) => b[1] - a[1]),
    },
    null,
    2,
  ),
);
model.dispose();
process.exit(0);
