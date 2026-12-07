import { Chess, type Color } from 'chess.js';
import { playCoordinate, result } from '../src/position';
import { readGames } from './dataset';

type GameRecord = {
  moves: string[];
  result: 'w' | 'b' | 'draw' | null;
  side?: Color;
  opponent?: string;
  stockfishSide?: Color;
};

const [, , output, ...inputs] = Bun.argv;
if (!output || !inputs.length)
  throw new Error(
    'Usage: bun scripts/export-lc0-pgn.ts <output.pgn> <games.jsonl> [...games.jsonl]',
  );

const seen = new Set<string>();
const pgn: string[] = [];
for (const path of inputs) {
  for (const [index, record] of (await readGames<GameRecord>(path)).entries()) {
    if (!record.result || !record.moves.length) continue;
    const key = record.moves.join(' ');
    if (seen.has(key)) continue;
    seen.add(key);

    const game = new Chess();
    for (const move of record.moves) playCoordinate(game, move);
    if (result(game) !== record.result)
      throw new Error(`Result mismatch in ${path}, game ${index + 1}.`);

    const white = record.opponent
      ? record.stockfishSide === 'w'
        ? record.opponent
        : 'Choux'
      : record.side === 'b'
        ? 'Choux'
        : 'Player';
    const black = record.opponent
      ? record.stockfishSide === 'b'
        ? record.opponent
        : 'Choux'
      : record.side === 'b'
        ? 'Player'
        : 'Choux';
    const score =
      record.result === 'w' ? '1-0' : record.result === 'b' ? '0-1' : '1/2-1/2';
    game.header(
      'Event',
      'Choux game data',
      'Site',
      'github.com/RajeevAtla/choux',
      'Round',
      String(index + 1),
      'White',
      white,
      'Black',
      black,
      'Result',
      score,
    );
    pgn.push(game.pgn());
  }
}

await Bun.write(output, pgn.length ? `${pgn.join('\n\n')}\n` : '');
console.log(`Exported ${pgn.length} completed games to ${output}.`);
