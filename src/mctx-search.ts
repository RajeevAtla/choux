import type { Chess, Move } from 'chess.js';
import { moveBudgetMs, rankMoves } from './engine';
import { evaluateMctxPolicy } from './mctx-policy';
import { pgxAction } from './pgx-chess';

type Evaluate = Parameters<typeof rankMoves>[1];
type Edge = {
  index: number;
  move: Move;
  estimate: number;
  terminal: boolean;
  prior: number;
  visits: number;
  total: number;
  children?: Edge[];
};

const maxRootActions = 8;
const maxDepth = 4;

async function edges(
  game: Chess,
  evaluate: Evaluate,
  deadline: number,
): Promise<Edge[]> {
  const ranked = await rankMoves(game, evaluate, deadline);
  return ranked.map(({ move, score, terminal }, index) => {
    const estimate = Math.min(1, score);
    return {
      index,
      move,
      estimate,
      terminal,
      prior: estimate + Math.tanh(evaluate.movePrior?.(game, move) ?? 0),
      visits: 0,
      total: 0,
    };
  });
}

// Adapt Gumbel MuZero's root sequential halving for deterministic browser play.
async function search(
  game: Chess,
  evaluate: Evaluate,
  budgetMs: number,
  includePolicy: boolean,
  useVisits: boolean,
) {
  const immediate = (move: Move) => ({
    move,
    policy: includePolicy ? [{ action: pgxAction(move), probability: 1 }] : [],
    simulations: 0,
  });
  if (game.isGameOver()) return undefined;
  const deadline = performance.now() + budgetMs;
  const legal = game.moves({ verbose: true });
  const mate = legal.find((move) => move.san.endsWith('#'));
  if (mate || legal.length === 1) return immediate(mate ?? legal[0]);
  if (performance.now() >= deadline) return immediate(legal[0]);

  const allActions = await edges(game, evaluate, deadline);
  let root = [...allActions]
    .sort((a, b) => b.prior - a.prior)
    .slice(0, maxRootActions);
  if (!root.length) return immediate(legal[0]);
  const value = allActions[0].estimate;
  let best = root[0];
  let rootPolicy: Float32Array | undefined;
  let simulations = 0;

  async function simulate(
    edge: Edge,
    depth: number,
  ): Promise<number | undefined> {
    if (performance.now() >= deadline) return undefined;
    let value = edge.estimate;
    if (!edge.terminal && depth > 0) {
      game.move(edge.move);
      try {
        if (edge.children?.length) {
          const { action } = await evaluateMctxPolicy(
            edge.children,
            -edge.estimate,
          );
          const response = await simulate(edge.children[action], depth - 1);
          if (response === undefined) return undefined;
          value = -response;
        } else {
          edge.children = await edges(game, evaluate, deadline);
          if (performance.now() >= deadline) return undefined;
          if (edge.children.length) value = -edge.children[0].estimate;
        }
      } finally {
        game.undo();
      }
    }
    edge.visits++;
    edge.total += value;
    return value;
  }

  rounds: for (let round = 0; root.length > 1; round++) {
    const target = 2 ** round;
    for (let visit = 0; visit < target; visit++) {
      for (const edge of root) {
        if ((await simulate(edge, maxDepth)) === undefined) break rounds;
        simulations++;
      }
      // Equal simulation counts let incomplete rounds use the last fair pass.
      const improved = await evaluateMctxPolicy(allActions, value);
      rootPolicy = improved.probabilities;
      root.sort((a, b) => improved.logits[b.index] - improved.logits[a.index]);
      best = root[0];
    }
    root = root.slice(0, Math.ceil(root.length / 2));
  }

  const policy: { action: number; probability: number }[] = [];
  if (includePolicy) {
    const probabilities = useVisits
      ? (() => {
          const total = allActions.reduce((sum, edge) => sum + edge.visits, 0);
          return total
            ? allActions.map((edge) => edge.visits / total)
            : undefined;
        })()
      : undefined;
    rootPolicy ??= (await evaluateMctxPolicy(allActions, value)).probabilities;
    for (const [index, probability] of (
      probabilities ?? rootPolicy
    ).entries()) {
      if (probability > 0)
        policy.push({ action: pgxAction(allActions[index].move), probability });
    }
  }
  return { move: best.move, policy, simulations };
}

export function searchMctx(
  game: Chess,
  evaluate: Evaluate,
  budgetMs = moveBudgetMs,
  useVisits = false,
) {
  return search(game, evaluate, budgetMs, true, useVisits);
}

export async function chooseMoveMctx(
  game: Chess,
  evaluate: Evaluate,
  budgetMs = moveBudgetMs,
) {
  return (await search(game, evaluate, budgetMs, false, false))?.move;
}
