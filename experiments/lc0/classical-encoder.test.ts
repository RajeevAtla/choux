import { expect, test } from 'bun:test';
import { Chess } from 'chess.js';
import { replay } from '../../src/position';
import {
  classicalLeelaAction,
  encodeClassicalLeela,
} from './classical-encoder';

test('encodes starting position and places old positions in root perspective', () => {
  const game = new Chess();
  const initial = encodeClassicalLeela(game);
  expect(initial).toHaveLength(112 * 64);
  expect(initial[8]).toBe(1);
  expect(initial[6 * 64 + 48]).toBe(1);
  expect(initial[111 * 64]).toBe(1);
  replay(game, ['e2e4']);
  const next = encodeClassicalLeela(game);
  expect(next[12]).toBe(1);
  expect(next[6 * 64 + 36]).toBe(1);
  expect(next[13 * 64 + 12]).toBe(1);
  expect(next[108 * 64]).toBe(1);
});

test('moves use the same policy index for opposite colors', () => {
  const game = new Chess();
  const e4 = game.moves({ verbose: true }).find(({ san }) => san === 'e4');
  if (!e4) throw new Error('e4 missing');
  game.move(e4);
  const e5 = game.moves({ verbose: true }).find(({ san }) => san === 'e5');
  if (!e5) throw new Error('e5 missing');
  expect(classicalLeelaAction(e4)).toBe(classicalLeelaAction(e5));
});

test('records repetitions and gives each promotion a distinct policy action', () => {
  const game = new Chess();
  replay(game, ['g1f3', 'g8f6', 'f3g1', 'f6g8']);
  expect(encodeClassicalLeela(game)[12 * 64]).toBe(1);
  const promotion = new Chess('7k/P7/8/8/8/8/8/7K w - - 0 1');
  const actions = promotion
    .moves({ verbose: true })
    .filter((move) => move.promotion)
    .map(classicalLeelaAction);
  expect(new Set(actions).size).toBe(4);
});
