import { expect, test } from 'bun:test';
import { Chess } from 'chess.js';
import { pgxAction } from '../../src/pgx-chess';
import { coordinate } from '../../src/position';
import { searchLeela } from './search';

test('backs up side-to-move values and reports legal visit probabilities', async () => {
  const game = new Chess();
  const fen = game.fen();
  const legal = new Set(game.moves({ verbose: true }).map(pgxAction));
  const search = await searchLeela(
    game,
    async (position) => {
      const [opening] = position.history();
      const whiteValue = opening === 'd4' ? 1 : -1;
      return {
        value: position.turn() === 'w' ? whiteValue : -whiteValue,
        priors: opening
          ? new Map()
          : new Map([
              ['e2e4', 0.5],
              ['d2d4', 0.5],
            ]),
      };
    },
    32,
  );
  expect(search?.move.san).toBe('d4');
  expect(search?.simulations).toBe(32);
  expect(search?.policy.every(({ action }) => legal.has(action))).toBe(true);
  expect(search?.policy.reduce((sum, row) => sum + row.probability, 0)).toBe(1);
  expect(game.history()).toEqual([]);
  expect(game.fen()).toBe(fen);
});

test('uses the game result for terminal children and skips terminal roots', async () => {
  const game = new Chess('7k/5Q2/6K1/8/8/8/8/8 w - - 0 1');
  const mate = game
    .moves({ verbose: true })
    .find(({ san }) => san.endsWith('#'));
  if (!mate) throw new Error('Expected mate in one.');
  const search = await searchLeela(
    game,
    async (position) => {
      expect(position.history()).toEqual([]);
      return { value: -1, priors: new Map([[coordinate(mate), 1]]) };
    },
    8,
  );
  expect(search?.move.san).toBe(mate.san);
  expect(search?.policy).toEqual([{ action: pgxAction(mate), probability: 1 }]);
  game.move(mate);
  await expect(
    searchLeela(
      game,
      async () => {
        throw new Error('Unexpected terminal inference.');
      },
      8,
    ),
  ).resolves.toBeUndefined();
});

test('restores the original game when leaf evaluation fails', async () => {
  const game = new Chess();
  game.move('e4');
  const fen = game.fen();
  await expect(
    searchLeela(
      game,
      async (position) => {
        if (position.history().length > 1)
          throw new Error('Leaf inference failed.');
        return { value: 0, priors: new Map([['e7e5', 1]]) };
      },
      8,
    ),
  ).rejects.toThrow('Leaf inference failed.');
  expect(game.fen()).toBe(fen);
  expect(game.history()).toEqual(['e4']);
});
