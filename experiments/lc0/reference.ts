import { basename, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { Readable } from 'node:stream';
import { Chess } from 'chess.js';
import { referencePositions } from '../../scripts/reference-positions';
import { coordinate, playCoordinate, replay } from '../../src/position';

const [executable, weights, output, backend, ...settings] = Bun.argv.slice(2);
const [nodesArg = '64', limitArg, ...moves] = settings;
const nodes = Number(nodesArg);
const fromStart = limitArg === 'startpos';
const limit = fromStart ? 1 : Number(limitArg ?? referencePositions.length);
if (
  !executable ||
  !weights ||
  !output ||
  !backend ||
  !/^[\w-]+$/.test(backend) ||
  !Number.isSafeInteger(nodes) ||
  nodes < 1 ||
  !Number.isInteger(limit) ||
  (!fromStart && moves.length > 0) ||
  limit < 1 ||
  limit > referencePositions.length
) {
  throw new Error(
    'Usage: bun experiments/lc0/reference.ts <lc0.exe> <weights> <report.json> <backend> [nodes=64] [positions | startpos [moves...]]',
  );
}

async function identify(path: string) {
  const file = Bun.file(path);
  const sha256 = new Bun.CryptoHasher('sha256');
  for await (const chunk of file.stream()) sha256.update(chunk);
  return {
    file: basename(path),
    bytes: file.size,
    sha256: sha256.digest('hex'),
  };
}

const [nativeFile, weightFile] = await Promise.all([
  identify(executable),
  identify(weights),
]);
const weightsPath = resolve(weights);
if (/[\r\n]/.test(weightsPath))
  throw new Error('The weights path must fit on a single UCI line.');

const engine = Bun.spawn([resolve(executable), '--config='], {
  stdin: 'pipe',
  stdout: 'pipe',
  stderr: 'inherit',
  env: { ...Bun.env, OMP_NUM_THREADS: '1' },
});
const lines = createInterface({ input: Readable.from(engine.stdout) });
const reader = lines[Symbol.asyncIterator]();

function send(command: string) {
  engine.stdin.write(`${command}\n`);
  engine.stdin.flush();
}

async function readUntil(end: RegExp, observe?: (line: string) => void) {
  const timeout = setTimeout(() => engine.kill(), 120_000);
  try {
    for (;;) {
      const { value: line, done } = await reader.next();
      if (done) throw new Error(`Lc0 exited before returning ${end}.`);
      if (end.test(line)) return line;
      observe?.(line);
    }
  } finally {
    clearTimeout(timeout);
  }
}

function rootPolicy(game: Chess, info: readonly string[]) {
  const castling = new Map<string, string>();
  for (const move of game.moves({ verbose: true })) {
    if (move.isKingsideCastle())
      castling.set(`${move.from}h${move.from[1]}`, coordinate(move));
    if (move.isQueensideCastle())
      castling.set(`${move.from}a${move.from[1]}`, coordinate(move));
  }
  return info.flatMap((line) => {
    const match =
      /^info string ([a-h][1-8][a-h][1-8][qrbn]?)\s+\(\s*(\d+)\s*\) N:\s*(\d+).*?\(P:\s*([\d.]+)%\)/.exec(
        line,
      );
    if (!match) return [];
    const [, move, index, visits, percentage] = match;
    return [
      {
        move: castling.get(move) ?? move,
        index: Number(index),
        visits: Number(visits),
        prior: Number(percentage) / 100,
      },
    ];
  });
}

try {
  let name = '';
  const options = new Map<string, string>();
  send('uci');
  await readUntil(/^uciok$/, (line) => {
    if (line.startsWith('id name ')) name = line.slice(8);
    const option = /^option name (.+?) type /.exec(line);
    if (option) options.set(option[1], line);
  });
  if (!name || !options.has('WeightsFile') || !options.has('Backend'))
    throw new Error('The executable did not advertise the Lc0 UCI options.');
  const backendOption = options.get('Backend');
  if (!backendOption?.split(' var ').slice(1).includes(backend))
    throw new Error(
      `The Lc0 executable does not advertise backend ${backend}.`,
    );

  const configuration: Record<string, string> = {
    Backend: backend,
    Threads: '1',
    MinibatchSize: '1',
    VerboseMoveStats: 'true',
    UCI_ShowWDL: 'true',
    SmartPruningFactor: '0',
  };
  for (const [key, value] of Object.entries(configuration)) {
    if (options.has(key)) send(`setoption name ${key} value ${value}`);
    else delete configuration[key];
  }
  send(`setoption name WeightsFile value ${weightsPath}`);
  send('isready');
  await readUntil(/^readyok$/);

  const opening = new Chess();
  replay(opening, moves);
  const fixtures = fromStart
    ? [{ name: 'From start position', fen: opening.fen() }]
    : referencePositions.slice(0, limit);
  const positions = [];
  for (const { name, fen } of fixtures) {
    const game = new Chess(fen);
    send('ucinewgame');
    send('isready');
    await readUntil(/^readyok$/);
    send(
      fromStart
        ? `position startpos${moves.length ? ` moves ${moves.join(' ')}` : ''}`
        : `position fen ${fen}`,
    );
    const info: string[] = [];
    let visits: number | null = null;
    const started = performance.now();
    send(`go nodes ${nodes}`);
    const best = await readUntil(/^bestmove /, (line) => {
      if (!line.startsWith('info ')) return;
      info.push(line);
      if (line.startsWith('info string ')) return;
      const searched = /\bnodes (\d+)\b/.exec(line);
      if (searched) visits = Number(searched[1]);
    });
    const elapsedMs = performance.now() - started;
    const bestMove = best.split(/\s+/)[1];
    const policy = rootPolicy(game, info);
    const rootStats = info.find((line) => line.startsWith('info string node '));
    // The root's V is the cached network value from the side-to-move perspective.
    const networkValue = /\(V:\s*(-?\d+\.\d+)\)/.exec(rootStats ?? '');
    playCoordinate(game, bestMove);
    positions.push({
      name,
      fen,
      bestMove,
      visits,
      elapsedMs,
      rootValue: networkValue ? Number(networkValue[1]) : null,
      rootPolicy: policy,
      info,
    });
    console.log(`${name} ${bestMove} (${visits ?? '?'} nodes)`);
  }

  const report = {
    ...(fromStart ? { moves } : { suite: 'choux-reference-v2-positions' }),
    reference: 'native-lc0-uci',
    engine: { name, ...nativeFile },
    weights: weightFile,
    backend,
    configuration,
    nodes,
    positions,
  };
  await Bun.write(output, `${JSON.stringify(report, null, 2)}\n`);
} finally {
  lines.close();
  engine.kill();
  await engine.exited;
}
