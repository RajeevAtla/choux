import { expect, test } from 'bun:test';
import { Chess } from 'chess.js';
import { pgxObservation, stepPgx } from '../src/pgx-chess';
import { coordinate, replay } from '../src/position';

function legalMoves(game: Chess) {
  return Object.fromEntries(
    [...pgxObservation(game).legal].map(([action, move]) => [
      coordinate(move),
      action,
    ]),
  );
}

test('matches Pgx chess-v2 IDs and preserves move history', () => {
  const game = new Chess();
  const observation = pgxObservation(game);
  expect(observation.mask).toHaveLength(4672);
  expect(observation.legal.size).toBe(20);
  expect(legalMoves(game)).toMatchObject({ e2e4: 2426, g1f3: 3572 });
  expect(() => stepPgx(game, 0)).toThrow('Illegal Pgx chess action');
  const next = stepPgx(game, 2426);
  expect(game.history()).toEqual(['e4']);
  expect(legalMoves(game).e7e5).toBe(2426);
  expect(next.discount).toBe(-1);
  expect(next.reward).toBe(0);
});

test('covers castling, promotion and en passant action IDs', () => {
  const castle = new Chess('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1');
  expect(legalMoves(castle)).toMatchObject({ e8g8: 2367, e8c8: 2364 });
  const promotion = new Chess('7k/P7/8/8/8/8/8/7K w - - 0 1');
  expect(legalMoves(promotion)).toMatchObject({
    a7a8q: 454,
    a7a8r: 438,
    a7a8b: 441,
    a7a8n: 444,
  });
  const ep = new Chess();
  replay(ep, ['e2e4', 'a7a6', 'e4e5', 'd7d5']);
  expect(legalMoves(ep).e5d6).toBe(2685);
  expect(stepPgx(ep, 2685).move.captured).toBe('p');
});

test('returns mover-perspective rewards and masks terminal positions', () => {
  const mate = new Chess();
  replay(mate, ['f2f3', 'e7e5', 'g2g4']);
  const win = stepPgx(mate, legalMoves(mate).d8h4);
  expect(win.reward).toBe(1);
  expect(win.discount).toBe(0);
  expect(win.legal.size).toBe(0);
  const draw = new Chess();
  replay(draw, ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1']);
  const repeated = stepPgx(draw, legalMoves(draw).f6g8);
  expect(repeated.reward).toBe(0);
  expect(repeated.discount).toBe(0);
  expect(repeated.legal.size).toBe(0);
});
