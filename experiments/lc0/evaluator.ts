import type { Chess, Move } from 'chess.js';
import { coordinate } from '../../src/position';
import { legacyLeela } from './legacy';

function encodeHistory(game: Chess) {
  const history = [
    ...game.history({ verbose: true }).map(({ before }) => before),
    game.fen(),
  ];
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
  return input;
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

const policyIndex = indexMoves();

export async function loadLeelaEvaluator(path: string) {
  const weights = Bun.file(path);
  if (!(await weights.exists()))
    throw new Error('Leela weights file is missing.');
  const hash = new Bun.CryptoHasher('sha256')
    .update(await weights.bytes())
    .digest('hex');
  const model = await legacyLeela(path);
  async function evaluate(game: Chess) {
    const output = await model.evaluate(encodeHistory(game));
    if (
      output.policy.length !== policyIndex.size ||
      !Number.isFinite(output.value)
    )
      throw new Error('Invalid Leela network output.');
    const scored = game.moves({ verbose: true }).map((move) => {
      const index = policyIndex.get(policyKey(move));
      if (index === undefined || !Number.isFinite(output.policy[index]))
        throw new Error(`Missing policy for ${coordinate(move)}.`);
      return [coordinate(move), output.policy[index]] as const;
    });
    const max = Math.max(...scored.map(([, logit]) => logit));
    const weighted = scored.map(
      ([move, logit]) => [move, Math.exp(logit - max)] as const,
    );
    const total = weighted.reduce((sum, [, weight]) => sum + weight, 0);
    return {
      value: output.value,
      priors: new Map(weighted.map(([move, weight]) => [move, weight / total])),
    };
  }
  return { blocks: model.blocks, width: model.width, hash, evaluate };
}
