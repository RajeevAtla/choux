import type { Chess, Move } from 'chess.js';
import { pgxAction } from '../../src/pgx-chess';
import { coordinate } from '../../src/position';

type Evaluate = (
  game: Chess,
) => Promise<{ value: number; priors: Map<string, number> }>;

type Edge = {
  move: Move;
  prior: number;
  visits: number;
  total: number;
  child: Node;
};

type Node = {
  edges?: Edge[];
  terminalValue?: number;
};

const exploration = 1.25;

async function expand(node: Node, game: Chess, evaluate: Evaluate) {
  if (node.terminalValue !== undefined) return node.terminalValue;
  if (game.isGameOver()) {
    node.terminalValue = game.isCheckmate() ? -1 : 0;
    return node.terminalValue;
  }

  const { priors, value } = await evaluate(game);
  if (!Number.isFinite(value) || Math.abs(value) > 1)
    throw new Error('Expected a finite Leela value between -1 and 1.');
  const edges: Edge[] = [];
  let priorSum = 0;
  for (const move of game.moves({ verbose: true })) {
    const prior = priors.get(coordinate(move)) ?? 0;
    if (!Number.isFinite(prior) || prior < 0 || prior > 1)
      throw new Error('Expected finite Leela move probabilities.');
    priorSum += prior;
    edges.push({ move, prior, visits: 0, total: 0, child: {} });
  }
  for (const edge of edges)
    edge.prior = priorSum ? edge.prior / priorSum : 1 / edges.length;
  node.edges = edges;
  return value;
}

function select(edges: Edge[]) {
  const visits = edges.reduce((sum, edge) => sum + edge.visits, 0);
  const scale = exploration * Math.sqrt(Math.max(1, visits));
  let best = edges[0];
  let bestScore = -Infinity;
  for (const edge of edges) {
    const q = edge.visits ? edge.total / edge.visits : 0;
    const score = q + (scale * edge.prior) / (1 + edge.visits);
    if (score > bestScore) {
      best = edge;
      bestScore = score;
    }
  }
  return best;
}

export async function searchLeela(
  game: Chess,
  evaluate: Evaluate,
  simulations: number,
  progress?: (completed: number, total: number) => void,
) {
  if (!Number.isSafeInteger(simulations) || simulations < 1)
    throw new Error('Expected a positive Leela simulation count.');
  const root: Node = {};
  await expand(root, game, evaluate);
  if (!root.edges?.length) return undefined;

  for (let simulation = 0; simulation < simulations; simulation++) {
    const path: Edge[] = [];
    let node: Node = root;
    try {
      while (node.edges?.length) {
        const edge = select(node.edges);
        game.move(edge.move);
        path.push(edge);
        node = edge.child;
      }
      let value = await expand(node, game, evaluate);
      for (let index = path.length - 1; index >= 0; index--) {
        // Every edge's Q is from its parent's (the mover's) perspective.
        value = -value;
        path[index].visits++;
        path[index].total += value;
      }
      progress?.(simulation + 1, simulations);
    } finally {
      for (const _edge of path) game.undo();
    }
  }

  const best = root.edges.reduce((leader, candidate) =>
    candidate.visits > leader.visits ? candidate : leader,
  );
  return {
    move: best.move,
    policy: root.edges
      .filter(({ visits }) => visits > 0)
      .map(({ move, visits }) => ({
        action: pgxAction(move),
        probability: visits / simulations,
      })),
    simulations,
  };
}
