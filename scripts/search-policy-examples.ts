import { Chess } from 'chess.js';
import { policyFeatures } from '../src/move-policy';
import { pgxObservation } from '../src/pgx-chess';
import { playCoordinate } from '../src/position';
import { readGames } from './dataset';
import { positionKey } from './examples';
import { referencePositions } from './reference-positions';
import { stockfishValidationFens } from './stockfish-training';

type SearchGame = {
  moves: string[];
  search?: string;
  policyTargets?: Record<number, { action: number; probability: number }[]>;
};

export async function searchPolicyExamples(path: string) {
  const seen = new Set(
    [
      ...referencePositions.map(({ fen }) => fen),
      ...stockfishValidationFens,
    ].map(positionKey),
  );
  const examples: { features: number[]; weight: number }[][] = [];
  for (const game of await readGames<SearchGame>(path)) {
    if (
      (game.search !== 'mctx-js-v1' &&
        game.search !== 'leela-transformer-puct-v1') ||
      !game.policyTargets
    )
      continue;
    const position = new Chess();
    for (const [ply, uci] of game.moves.entries()) {
      const target = game.policyTargets[ply];
      const key = positionKey(position.fen());
      if (target?.length && !seen.has(key)) {
        const { legal } = pgxObservation(position);
        const probabilities = new Map(
          target.map(({ action, probability }) => [action, probability]),
        );
        if (
          legal.size > 1 &&
          probabilities.size === target.length &&
          target.every(
            ({ action, probability }) =>
              legal.has(action) &&
              Number.isFinite(probability) &&
              probability >= 0,
          ) &&
          target.some(({ probability }) => probability > 0)
        ) {
          seen.add(key);
          examples.push(
            [...legal].map(([action, move]) => ({
              features: policyFeatures(position, move),
              weight: probabilities.get(action) ?? 0,
            })),
          );
          if (examples.length === 64) return examples;
        }
      }
      playCoordinate(position, uci);
    }
  }
  return examples;
}
