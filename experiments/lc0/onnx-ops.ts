import { nn, numpy as np } from '@jax-js/jax';
import type { OnnxNode } from './onnx-file';

export type GraphValue = np.Array | number[];

function tensor(value: GraphValue) {
  if (Array.isArray(value)) throw new Error('Expected an ONNX float tensor.');
  return value;
}

function integers(value: GraphValue) {
  if (!Array.isArray(value)) throw new Error('Expected ONNX integers.');
  return value;
}

function numberAttr(node: OnnxNode, name: string, fallback: number) {
  const value = node.attrs.get(name) ?? fallback;
  if (typeof value !== 'number')
    throw new Error(`Expected numeric attribute ${name}.`);
  return value;
}

function slice(input: GraphValue, starts: number[], ends: number[]) {
  if (Array.isArray(input)) return input.slice(starts[0], ends[0]);
  const indexes = input.shape.map((size, index): [] | [number, number] =>
    index < starts.length ? [starts[index], Math.min(ends[index], size)] : [],
  );
  return input.slice(...indexes);
}

function layerNorm(
  input: np.Array,
  scale: np.Array,
  bias: np.Array,
  axis: number,
  epsilon: number,
) {
  const axes = input.shape.map((_, index) => index).slice(axis);
  const centered = input.ref.sub(np.mean(input, axes, { keepdims: true }));
  const variance = np.mean(np.square(centered.ref), axes, { keepdims: true });
  return centered
    .div(np.sqrt(variance.add(epsilon)))
    .mul(scale)
    .add(bias);
}

export function runOnnxNode(node: OnnxNode, args: GraphValue[]): GraphValue[] {
  const a = args[0];
  const b = args[1];
  const axis = () => numberAttr(node, 'axis', -1);
  switch (node.op) {
    case 'Add':
      return [tensor(a).add(tensor(b))];
    case 'MatMul':
      return [np.matmul(tensor(a), tensor(b))];
    case 'Mul':
      return [tensor(a).mul(tensor(b))];
    case 'Relu':
      return [nn.relu(tensor(a))];
    case 'Sigmoid':
      return [nn.sigmoid(tensor(a))];
    case 'Softmax':
      return [nn.softmax(tensor(a), axis())];
    case 'Softplus':
      return [nn.softplus(tensor(a))];
    case 'Tanh':
      return [np.tanh(tensor(a))];
    case 'LayerNormalization':
      return [
        layerNorm(
          tensor(a),
          tensor(b),
          tensor(args[2]),
          axis(),
          numberAttr(node, 'epsilon', 1e-5),
        ),
      ];
    case 'Transpose': {
      const perm = node.attrs.get('perm');
      if (!Array.isArray(perm))
        throw new Error('Expected a Transpose permutation.');
      return [tensor(a).transpose(perm)];
    }
    case 'Reshape': {
      const input = tensor(a);
      const shape = integers(b).map(
        (size, index) => size || input.shape[index],
      );
      return [input.reshape(shape)];
    }
    case 'Shape': {
      const input = tensor(a);
      const shape = [...input.shape];
      input.dispose();
      return [shape];
    }
    case 'Slice':
      if (args.length !== 3)
        throw new Error('Unsupported ONNX Slice axes or steps.');
      return [slice(a, integers(b), integers(args[2]))];
    case 'Concat':
      return [
        Array.isArray(a)
          ? args.flatMap(integers)
          : np.concatenate(args.map(tensor), axis()),
      ];
    case 'Expand':
      return [np.broadcastTo(tensor(a), integers(b))];
    case 'Split': {
      let total = 0;
      const indices = integers(b)
        .slice(0, -1)
        .map((size) => (total += size));
      return np.split(tensor(a), indices, axis());
    }
    case 'Gather':
      return [
        np.take(tensor(a), np.array(integers(b), { dtype: np.int32 }), axis()),
      ];
    default:
      throw new Error(`Unsupported Lc0 ONNX operator ${node.op}.`);
  }
}
