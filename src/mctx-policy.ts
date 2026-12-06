import { jit, nn, numpy as np } from '@jax-js/jax';

export type MctxActionStats = { prior: number; total: number; visits: number };

// Pad to a stable shape so every chess position shares the same compiled kernel.
const actionCapacity = 256;
const epsilon = 1e-8;

const improvedPolicy = jit(
  (
    prior: np.Array,
    totals: np.Array,
    visits: np.Array,
    legal: np.Array,
    nodeValue: np.Array,
  ) => {
    const mask = np.greater(legal, 0);
    const priorLogits = np.where(mask.ref, prior, -1e9);
    const counts = np.where(mask.ref, visits, 0);
    const visited = np.greater(counts.ref, 0);
    const q = np.where(visited.ref, totals.div(np.maximum(counts.ref, 1)), 0);

    // Gumbel MuZero completes unvisited Q-values using a prior-weighted mean.
    const visitedPriors = nn.softmax(
      np.where(visited.ref, priorLogits.ref, -1e9),
    );
    const expected = visitedPriors.mul(q.ref).sum();
    const totalVisits = counts.ref.sum();
    const denominator = totalVisits.ref.add(1);
    const mixed = nodeValue.add(totalVisits.mul(expected)).div(denominator.ref);
    const completed = np.where(visited, q, mixed);
    const min = np.where(mask.ref, completed.ref, Infinity).min();
    const max = np.where(mask.ref, completed.ref, -Infinity).max();
    const normalized = completed
      .sub(min.ref)
      .div(np.maximum(max.sub(min), epsilon));
    const qScale = counts.ref.max().add(50).mul(0.1);
    const logits = np.where(
      mask.ref,
      priorLogits.add(normalized.mul(qScale)),
      -1e9,
    );
    const probabilities = nn.softmax(logits.ref);
    const priorities = np.where(
      mask,
      probabilities.ref.sub(counts.div(denominator)),
      -Infinity,
    );
    const action = np.argmax(priorities);
    return { action, logits, probabilities };
  },
);

export async function evaluateMctxPolicy(
  actions: readonly MctxActionStats[],
  nodeValue: number,
) {
  if (!actions.length || actions.length > actionCapacity) {
    throw new Error(`Expected 1 to ${actionCapacity} legal actions.`);
  }
  const prior = new Float32Array(actionCapacity);
  const totals = new Float32Array(actionCapacity);
  const visits = new Float32Array(actionCapacity);
  const legal = new Float32Array(actionCapacity);
  for (const [index, action] of actions.entries()) {
    prior[index] = action.prior;
    totals[index] = action.total;
    visits[index] = action.visits;
    legal[index] = 1;
  }
  const output = improvedPolicy(
    np.array(prior),
    np.array(totals),
    np.array(visits),
    np.array(legal),
    np.array(nodeValue, { dtype: np.float32 }),
  );
  const [action, logits, probabilities] = await Promise.all([
    output.action.data(),
    output.logits.data(),
    output.probabilities.data(),
  ]);
  return {
    action: Number(action[0]),
    logits: Float32Array.from(logits).subarray(0, actions.length),
    probabilities: Float32Array.from(probabilities).subarray(0, actions.length),
  };
}
