import type { Chess } from 'chess.js';
import { coordinate } from '../../src/position';
import {
  classicalLeelaAction,
  encodeClassicalLeela,
  transformerPolicySize,
} from './classical-encoder';
import { transformerLeela } from './transformer';

export async function loadTransformerEvaluator(path: string) {
  const file = Bun.file(path);
  if (!(await file.exists()))
    throw new Error(`Missing Leela transformer ONNX export at ${path}.`);
  const hash = new Bun.CryptoHasher('sha256')
    .update(await file.bytes())
    .digest('hex');
  const network = await transformerLeela(path);
  async function evaluate(game: Chess) {
    const output = await network.evaluate(encodeClassicalLeela(game));
    if (
      output.policy.length !== transformerPolicySize ||
      !Number.isFinite(output.value)
    )
      throw new Error('Invalid Leela transformer output.');
    const logits = game.moves({ verbose: true }).map((move) => {
      const logit = output.policy[classicalLeelaAction(move)];
      if (!Number.isFinite(logit))
        throw new Error('Invalid Leela policy logit.');
      return [coordinate(move), logit] as const;
    });
    const max = Math.max(...logits.map(([, logit]) => logit));
    const weights = logits.map(
      ([move, logit]) => [move, Math.exp(logit - max)] as const,
    );
    const total = weights.reduce((sum, [, weight]) => sum + weight, 0);
    return {
      value: output.value,
      wdl: output.wdl,
      movesLeft: output.movesLeft,
      priors: new Map(weights.map(([move, weight]) => [move, weight / total])),
    };
  }
  return { hash, evaluate };
}
