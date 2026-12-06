import type { Chess, Move, Square } from 'chess.js';
import { INPUTS } from './modelShape';
import { encode } from './position';

export const pgxActionCount = 64 * 73;

function squareIndex(square: Square, black: boolean) {
  const file = square.charCodeAt(0) - 97;
  const rank = square.charCodeAt(1) - 49;
  return file * 8 + (black ? 7 - rank : rank);
}

const knights = [
  [-1, -2],
  [1, -2],
  [-2, -1],
  [2, -1],
  [-1, 2],
  [1, 2],
  [-2, 1],
  [2, 1],
];

// Pgx chess-v2 uses a file-major square and 73 side-relative move planes.
export function pgxAction(move: Move) {
  const from = squareIndex(move.from, move.color === 'b');
  const to = squareIndex(move.to, move.color === 'b');
  const rank = (to % 8) - (from % 8);
  const file = Math.floor(to / 8) - Math.floor(from / 8);
  let plane: number;
  if (move.promotion && move.promotion !== 'q') {
    plane = 'rbn'.indexOf(move.promotion) * 3 + ((file + 3) % 3);
  } else if (move.piece === 'n') {
    plane = 65 + knights.findIndex(([r, f]) => r === rank && f === file);
  } else if (file === 0) {
    plane = rank < 0 ? 16 + rank : 15 + rank;
  } else if (rank === 0) {
    plane = file < 0 ? 30 + file : 29 + file;
  } else if (file < 0) {
    plane = rank < 0 ? 44 + rank : 58 - rank;
  } else {
    plane = rank > 0 ? 43 + rank : 57 - rank;
  }
  return from * 73 + plane;
}

export function pgxObservation(game: Chess) {
  const features = new Float32Array(INPUTS);
  encode(game, features);
  const legal = new Map<number, Move>();
  const mask = new Uint8Array(pgxActionCount);
  if (!game.isGameOver()) {
    for (const move of game.moves({ verbose: true })) {
      const action = pgxAction(move);
      legal.set(action, move);
      mask[action] = 1;
    }
  }
  return { features, legal, mask };
}

// Apply to the owned game so chess.js retains the full repetition history.
export function stepPgx(game: Chess, action: number) {
  const move = pgxObservation(game).legal.get(action);
  if (!move) throw new Error(`Illegal Pgx chess action ${action}.`);
  game.move(move);
  const reward = Number(game.isCheckmate());
  const discount = game.isGameOver() ? 0 : -1;
  return { move, reward, discount, ...pgxObservation(game) };
}
