import { Chess } from 'chess.js';
import { searchLeela } from '../experiments/lc0/search';
import { loadTransformerEvaluator } from '../experiments/lc0/transformer-evaluator';
import { chooseMove, chooseMoveTactical, evaluator } from './engine';
import type { EngineRequest, EngineResponse } from './engineMessages';
import { chooseMoveMctx } from './mctx-search';
import { coordinate, replay } from './position';

const searches = { tactical: chooseMoveTactical, baseline: chooseMove };

let loading: ReturnType<typeof load> | undefined;

async function load(
  url: string,
  engine: 'choux' | 'lc0',
  progress: (message: string) => void,
) {
  progress(
    engine === 'lc0' ? 'Downloading Lc0 transformer…' : 'Loading Choux model…',
  );
  const response = await fetch(url);
  if (!response.ok)
    throw new Error(`Checkpoint request failed (${response.status}).`);
  if (engine === 'lc0') {
    if (!response.body || typeof DecompressionStream === 'undefined')
      throw new Error('This browser cannot decompress the Lc0 model.');
    const body = response.body.pipeThrough(new DecompressionStream('gzip'));
    const bytes = new Uint8Array(await new Response(body).arrayBuffer());
    progress('Preparing Lc0 transformer in Wasm…');
    const network = await loadTransformerEvaluator(bytes);
    return { evaluate: network.evaluate, model: network.hash, engine };
  }
  const checkpoint = await response.arrayBuffer();
  const digest = new Uint8Array(
    await crypto.subtle.digest('SHA-256', checkpoint),
  );
  const model = Array.from(digest, (byte) =>
    byte.toString(16).padStart(2, '0'),
  ).join('');
  return { evaluate: await evaluator(checkpoint), model, engine };
}

self.onmessage = async ({ data }: MessageEvent<EngineRequest>) => {
  function send(result: EngineResponse) {
    self.postMessage(result);
  }
  try {
    loading ??= load(data.checkpoint, data.engine, (message) =>
      send({ type: 'progress', id: data.id, message }),
    );
    const loaded = await loading;
    if (data.type === 'load') {
      send({ type: 'ready', id: data.id, model: loaded.model });
    } else {
      const game = new Chess();
      replay(game, data.moves);
      if (loaded.engine === 'lc0') {
        const result = await searchLeela(
          game,
          loaded.evaluate,
          8,
          (done, total) =>
            send({
              type: 'progress',
              id: data.id,
              message: `Searching with Lc0 (${done}/${total})…`,
            }),
        );
        if (!result) throw new Error('No legal move remains.');
        send({ type: 'move', id: data.id, move: coordinate(result.move) });
        return;
      }
      const search = data.search ? searches[data.search] : chooseMoveMctx;
      const move = await search(game, loaded.evaluate);
      if (!move) throw new Error('No legal move remains.');
      send({ type: 'move', id: data.id, move: coordinate(move) });
    }
  } catch (error) {
    send({
      type: 'error',
      id: data.id,
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
