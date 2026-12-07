import type { Chess, Move } from 'chess.js';

const pieces = 'pnbrqk';
const files = 'abcdefgh';
export const transformerPlanes = 112;
export const transformerPolicySize = 1858;

// INPUT_CLASSICAL_112_PLANE for standard chess replayed from the initial board.
export function encodeClassicalLeela(game: Chess) {
  const history = [
    ...game.history({ verbose: true }).map(({ before }) => before),
    game.fen(),
  ];
  const [, color, rights, , halfmoves] = game.fen().split(' ');
  const black = color === 'b';
  const data = new Float32Array(transformerPlanes * 64);
  const repetitions = new Map<string, number>();
  for (const [index, fen] of history.entries()) {
    const key = fen.split(' ', 4).join(' ');
    const repeats = repetitions.get(key) ?? 0;
    repetitions.set(key, repeats + 1);
    const age = history.length - index - 1;
    if (age >= 8) continue;
    let square = 0;
    for (const character of fen.split(' ')[0]) {
      if (character === '/') continue;
      if (character >= '1' && character <= '8') {
        square += Number(character);
      } else {
        const own = (character === character.toUpperCase()) !== black;
        const piece = pieces.indexOf(character.toLowerCase());
        const plane = age * 13 + (own ? 0 : 6) + piece;
        data[plane * 64 + (black ? square : square ^ 56)] = 1;
        square++;
      }
    }
    if (repeats > 0) data.fill(1, (age * 13 + 12) * 64, (age + 1) * 13 * 64);
  }
  function fill(plane: number, value: number) {
    data.fill(value, plane * 64, (plane + 1) * 64);
  }
  for (const [index, right] of [...(black ? 'qkQK' : 'QKqk')].entries())
    fill(104 + index, Number(rights.includes(right)));
  fill(108, Number(black));
  fill(109, Number(halfmoves));
  fill(111, 1);
  return data;
}

function moveIndices() {
  const keys = new Map<string, number>();
  const name = (square: number) => files[square % 8] + (1 + (square >> 3));
  for (let from = 0; from < 64; from++) {
    for (let to = 0; to < 64; to++) {
      if (from === to) continue;
      const dx = Math.abs((to % 8) - (from % 8));
      const dy = Math.abs((to >> 3) - (from >> 3));
      if (!dx || !dy || dx === dy || dx * dy === 2)
        keys.set(name(from) + name(to), keys.size);
    }
  }
  for (let from = 0; from < 8; from++) {
    for (let to = Math.max(0, from - 1); to <= Math.min(7, from + 1); to++) {
      for (const piece of 'qrb')
        keys.set(`${files[from]}7${files[to]}8${piece}`, keys.size);
    }
  }
  return keys;
}

const indices = moveIndices();

export function classicalLeelaAction(move: Move) {
  const orient = (square: string) =>
    move.color === 'w' ? square : square[0] + (9 - Number(square[1]));
  // Lc0 internally represents castling as the king moving to the rook square.
  const destination = move.san.startsWith('O-O')
    ? (move.san.startsWith('O-O-O') ? 'a' : 'h') + move.from[1]
    : move.to;
  const promotion = move.promotion === 'n' ? '' : (move.promotion ?? '');
  const key = orient(move.from) + orient(destination) + promotion;
  const index = indices.get(key);
  if (index === undefined)
    throw new Error(`Missing Lc0 policy index for ${key}.`);
  return index;
}
