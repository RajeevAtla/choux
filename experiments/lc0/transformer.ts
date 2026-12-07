import { defaultDevice, init, numpy as np } from '@jax-js/jax';
import { readOnnx } from './onnx-file';
import { type GraphValue, runOnnxNode } from './onnx-ops';

const inputPlanes = 112;

function reference(value: GraphValue) {
  return Array.isArray(value) ? value : value.ref;
}

export async function transformerLeela(path: string) {
  if (!(await init('wasm')).includes('wasm'))
    throw new Error('Wasm initialization failed.');
  defaultDevice('wasm');
  const { nodes, tensors, inputs, outputs } = readOnnx(
    await Bun.file(path).bytes(),
  );
  if (
    inputs.length !== 1 ||
    inputs[0] !== '/input/planes' ||
    !['/output/policy', '/output/wdl', '/output/mlh'].every((name) =>
      outputs.includes(name),
    )
  ) {
    throw new Error(
      'Expected an Lc0 ONNX graph with policy, WDL, and moves-left heads.',
    );
  }

  const constants = new Map<string, GraphValue>();
  for (const [name, { data, shape }] of tensors) {
    constants.set(name, Array.isArray(data) ? data : np.array(data, { shape }));
  }
  tensors.clear();
  const uses = new Map<string, number>();
  for (const name of nodes.flatMap(({ inputs }) => inputs).concat(outputs))
    uses.set(name, (uses.get(name) ?? 0) + 1);

  async function evaluate(input: Float32Array<ArrayBuffer>) {
    if (input.length !== 64 * inputPlanes)
      throw new Error(`Expected ${inputPlanes} Lc0 input planes.`);
    const values = new Map<string, GraphValue>([
      [inputs[0], np.array(input, { shape: [1, inputPlanes, 8, 8] })],
    ]);
    const remaining = new Map(uses);
    function read(name: string) {
      const saved = constants.get(name);
      if (saved) return reference(saved);
      const value = values.get(name);
      if (!value) throw new Error(`Missing Lc0 ONNX input ${name}.`);
      const left = remaining.get(name);
      if (left === 1) {
        values.delete(name);
        return value;
      }
      remaining.set(name, (left ?? 1) - 1);
      return reference(value);
    }
    async function head(name: string) {
      const value = read(name);
      if (Array.isArray(value))
        throw new Error(`Expected float output ${name}.`);
      return Float32Array.from(await value.data());
    }

    try {
      for (const node of nodes) {
        const result = runOnnxNode(node, node.inputs.map(read));
        for (const [index, name] of node.outputs.entries())
          values.set(name, result[index]);
      }
      const [policy, wdl, movesLeft] = await Promise.all([
        head('/output/policy'),
        head('/output/wdl'),
        head('/output/mlh'),
      ]);
      return { policy, wdl, value: wdl[0] - wdl[2], movesLeft: movesLeft[0] };
    } finally {
      for (const value of values.values()) {
        if (!Array.isArray(value)) value.dispose();
      }
    }
  }

  function dispose() {
    for (const value of constants.values()) {
      if (!Array.isArray(value)) value.dispose();
    }
    constants.clear();
  }
  return { evaluate, dispose };
}
