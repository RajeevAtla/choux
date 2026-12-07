import { Chess } from 'chess.js';
import { INPUTS } from '../src/model';
import { encode, playCoordinate } from '../src/position';
import { teach } from './teacher';

export type Example = {
  features: Float32Array;
  value: number;
  stockfish?: boolean;
};
export type TrainingGame = {
  moves: string[];
  result?: 'w' | 'b' | 'draw' | null;
  search?: string;
  valueTargets?: Record<number, number>;
  stockfishValues?: Record<number, number>;
};

export function random(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

export function sample(game: Chess, value: number, stockfish = false): Example {
  const features = new Float32Array(INPUTS);
  encode(game, features);
  return { features, value, stockfish };
}

export function positionKey(fen: string) {
  return fen.split(' ', 4).join(' ');
}

export function generate(
  games: number,
  seed: number,
  excluded?: ReadonlySet<string>,
) {
  const rng = random(seed);
  const samples: Example[] = [];
  for (let index = 0; index < games; index++) {
    const game = new Chess();
    for (let ply = 0; ply < 52 && !game.isGameOver(); ply++) {
      const choices = game.moves({ verbose: true });
      const { move, value } = teach(game, choices);
      if (!move) break;
      if (ply >= 6 && !excluded?.has(positionKey(game.fen())))
        samples.push(sample(game, value));
      game.move(
        ply < 8 || rng() < 0.35
          ? choices[Math.floor(rng() * choices.length)]
          : move,
      );
    }
  }
  return samples;
}

export function sampledPly(ply: number, length: number) {
  const stride = Math.max(2, Math.ceil((length - 2) / 8));
  return ply >= 2 && (ply - 2) % stride === 0;
}

export function fromGames(
  games: readonly TrainingGame[],
  excluded?: ReadonlySet<string>,
  stockfishLabels?: ReadonlyMap<string, number>,
) {
  const samples: Example[] = [];
  for (const {
    moves,
    result,
    search,
    valueTargets,
    stockfishValues,
  } of games) {
    const game = new Chess();
    for (const [ply, move] of moves.entries()) {
      const key = positionKey(game.fen());
      const useEveryPly =
        search === 'mctx-js-v1' || search === 'leela-transformer-puct-v1';
      const outcome =
        valueTargets?.[ply] ??
        (result
          ? result === 'draw'
            ? 0
            : (ply % 2 === 0 ? 'w' : 'b') === result
              ? 1
              : -1
          : undefined);
      const stockfishValue =
        stockfishLabels?.get(key) ?? stockfishValues?.[ply];
      const value = stockfishValue ?? outcome;
      if (
        (useEveryPly || sampledPly(ply, moves.length)) &&
        !excluded?.has(key) &&
        (value !== undefined || !useEveryPly)
      ) {
        samples.push(
          sample(
            game,
            value ?? teach(game).value,
            stockfishValue !== undefined,
          ),
        );
      }
      playCoordinate(game, move);
    }
  }
  return samples;
}
