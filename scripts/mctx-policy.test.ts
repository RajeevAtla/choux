import { beforeAll, expect, test } from 'bun:test';
import { defaultDevice, init } from '@jax-js/jax';
import { evaluateMctxPolicy } from '../src/mctx-policy';

beforeAll(async () => {
  if (!(await init('wasm')).includes('wasm'))
    throw new Error('Wasm initialization failed.');
  defaultDevice('wasm');
});

test('uses the legal prior when every action is unvisited', async () => {
  const policy = await evaluateMctxPolicy(
    [
      { prior: -4, total: 0, visits: 0 },
      { prior: -3, total: 0, visits: 0 },
    ],
    0,
  );
  expect(policy.action).toBe(1);
  expect([...policy.logits]).toEqual([-4, -3]);
  expect(policy.probabilities[0]).toBeCloseTo(1 / (1 + Math.E));
  expect(policy.probabilities[1]).toBeCloseTo(Math.E / (1 + Math.E));
});

test('completes unvisited Q-values using the normalized visited priors', async () => {
  const policy = await evaluateMctxPolicy(
    [
      { prior: 0, total: 1, visits: 1 },
      { prior: 0, total: -1, visits: 1 },
      { prior: 0, total: 0, visits: 0 },
    ],
    0.5,
  );
  expect(policy.action).toBe(0);
  expect(policy.logits[0]).toBeCloseTo(5.1);
  expect(policy.logits[1]).toBe(0);
  expect(policy.logits[2]).toBeCloseTo(5.1 * (7 / 12));
  expect([...policy.probabilities].reduce((sum, p) => sum + p, 0)).toBeCloseTo(
    1,
  );
});

test('selects the least visited action when preferences are equal', async () => {
  const policy = await evaluateMctxPolicy(
    [
      { prior: 0, total: 0, visits: 2 },
      { prior: 0, total: 0, visits: 1 },
      { prior: 0, total: 0, visits: 0 },
    ],
    0,
  );
  expect(policy.action).toBe(2);
  for (const probability of policy.probabilities)
    expect(probability).toBeCloseTo(1 / 3);
});
