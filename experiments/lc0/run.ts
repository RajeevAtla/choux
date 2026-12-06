import { Chess } from 'chess.js';
import { replay } from '../../src/position';
import { loadLeelaEvaluator } from './evaluator';

const [, , weights, ...moves] = Bun.argv;
if (!weights)
  throw new Error('Usage: bun experiments/lc0/run.ts <weights> [uci moves...]');
const game = new Chess();
replay(game, moves);
const model = await loadLeelaEvaluator(weights);
const start = performance.now();
const first = await model.evaluate(game);
const coldMs = performance.now() - start;
const warmStart = performance.now();
const warm = await model.evaluate(game);
const warmMs = performance.now() - warmStart;
if (Math.abs(first.value - warm.value) > 1e-6)
  throw new Error('Leela inference produced inconsistent scores.');
const legalPolicy = [...first.priors]
  .map(([move, probability]) => ({ move, probability }))
  .sort((a, b) => b.probability - a.probability);
console.log(
  JSON.stringify(
    {
      format: 'legacy-leela-v1',
      backend: 'jax-js-wasm',
      blocks: model.blocks,
      width: model.width,
      fen: game.fen(),
      value: first.value,
      coldMs,
      warmMs,
      legalPolicy,
    },
    null,
    2,
  ),
);
process.exit(0);
