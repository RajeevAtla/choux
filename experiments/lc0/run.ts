import { Chess, type Move } from 'chess.js';
import { coordinate, playCoordinate } from '../../src/position';
import { legacyLeela } from './legacy';

function encodeHistory(moves: string[]) {
  const game = new Chess();
  const history = [game.fen()];
  for (const move of moves) {
    if (game.isGameOver()) throw new Error('Move after game ended.');
    playCoordinate(game, move);
    history.push(game.fen());
  }
  const input = new Float32Array(120 * 64);
  function fill(plane: number, value: number) {
    input.fill(value, plane * 64, (plane + 1) * 64);
  }
  const repetitions = new Map<string, number>();
  for (const [i, fen] of history.entries()) {
    const key = fen.split(' ', 4).join(' ');
    const repeats = repetitions.get(key) ?? 0;
    repetitions.set(key, repeats + 1);
    const age = history.length - 1 - i;
    if (age >= 8) continue;
    const [board, turn, rights, , clock] = fen.split(' ');
    const base = age * 14;
    let square = 0;
    for (const char of board) {
      if (char === '/') continue;
      if (/^[1-8]$/.test(char)) {
        square += Number(char);
        continue;
      }
      const own = (turn === 'w') === (char === char.toUpperCase());
      const plane = base + (own ? 0 : 6) + 'pnbrqk'.indexOf(char.toLowerCase());
      input[plane * 64 + (turn === 'w' ? square ^ 56 : square)] = 1;
      square++;
    }
    fill(base + 12, Number(repeats >= 1));
    fill(base + 13, Number(repeats >= 2));
    if (age === 0) {
      const order = turn === 'w' ? 'QKqk' : 'qkQK';
      for (const [index, right] of [...order].entries())
        fill(112 + index, Number(rights.includes(right)));
      fill(116, Number(turn === 'b'));
      fill(117, Number(clock));
    }
  }
  return { game, input };
}

function indexMoves() {
  const names: string[] = [];
  const square = (i: number) => 'abcdefgh'[i % 8] + (1 + (i >> 3));
  for (let from = 0; from < 64; from++) {
    for (let to = 0; to < 64; to++) {
      if (from === to) continue;
      const x = Math.abs((from % 8) - (to % 8));
      const y = Math.abs((from >> 3) - (to >> 3));
      if (!x || !y || x === y || x * y === 2)
        names.push(square(from) + square(to));
    }
  }
  for (const [fromRank, toRank] of [
    [7, 8],
    [2, 1],
  ]) {
    for (let from = 0; from < 8; from++) {
      for (let to = Math.max(0, from - 1); to <= Math.min(7, from + 1); to++) {
        for (const piece of 'qrb')
          names.push(
            `${'abcdefgh'[from]}${fromRank}${'abcdefgh'[to]}${toRank}${piece}`,
          );
      }
    }
  }
  return new Map(names.map((name, index) => [name, index]));
}

function policyKey(move: Move) {
  if (move.san.startsWith('O-O'))
    return (
      move.from + (move.san.startsWith('O-O-O') ? 'a' : 'h') + move.from[1]
    );
  return move.promotion === 'n'
    ? coordinate(move).slice(0, 4)
    : coordinate(move);
}

const [, , weights, ...moves] = Bun.argv;
if (!weights)
  throw new Error('Usage: bun experiments/lc0/run.ts <weights> [uci moves...]');
const { game, input } = encodeHistory(moves);
const model = await legacyLeela(weights);
const start = performance.now();
const { policy, value } = await model.evaluate(input);
const coldMs = performance.now() - start;
const warmStart = performance.now();
const warm = await model.evaluate(input);
const warmMs = performance.now() - warmStart;
if (
  !Number.isFinite(value) ||
  !policy.every(Number.isFinite) ||
  Math.abs(warm.value - value) > 1e-6
)
  throw new Error('Leela inference produced invalid or inconsistent scores.');
const index = indexMoves();
if (index.size !== policy.length)
  throw new Error('Unexpected policy dimensions.');
const scored = game.moves({ verbose: true }).map((move) => {
  const action = index.get(policyKey(move));
  if (action === undefined)
    throw new Error(`Missing policy move ${coordinate(move)}.`);
  return { move: coordinate(move), logit: policy[action] };
});
const max = Math.max(...scored.map(({ logit }) => logit));
const total = scored.reduce((sum, { logit }) => sum + Math.exp(logit - max), 0);
const legalPolicy = scored
  .sort((a, b) => b.logit - a.logit)
  .map(({ move, logit }) => ({
    move,
    probability: Math.exp(logit - max) / total,
  }));
console.log(
  JSON.stringify(
    {
      format: 'legacy-leela-v1',
      backend: 'jax-js-wasm',
      blocks: model.blocks,
      width: model.width,
      fen: game.fen(),
      value,
      coldMs,
      warmMs,
      legalPolicy,
    },
    null,
    2,
  ),
);
process.exit(0);
