import { defaultDevice, init, lax, nn, numpy as np } from '@jax-js/jax';

const inputPlanes = 120;
const policySize = 1924;
type Conv = { kernel: np.Array; offset: np.Array; scale: np.Array };
type Dense = { kernel: np.Array; bias: np.Array };

async function load(path: string) {
  const file = await Bun.file(path).bytes();
  const raw = file[0] === 31 && file[1] === 139 ? Bun.gunzipSync(file) : file;
  const [version, ...lines] = new TextDecoder()
    .decode(raw)
    .trim()
    .split(/\r?\n/);
  const blocks = (lines.length - 18) / 8;
  if (version.trim() !== '1' || blocks < 0 || !Number.isInteger(blocks))
    throw new Error('Expected a legacy Leela Chess Zero format-1 checkpoint.');
  const width = lines[1].trim().split(/\s+/).length;
  let cursor = 0;
  function read(length: number) {
    const weights = Float32Array.from(
      lines[cursor++].trim().split(/\s+/),
      Number,
    );
    if (weights.length !== length || !weights.every(Number.isFinite))
      throw new Error(`Invalid weights on line ${cursor + 1}.`);
    return weights;
  }
  function convolution(inputs: number, outputs: number, size: number): Conv {
    const kernel = np.array(read(outputs * inputs * size * size), {
      shape: [outputs, inputs, size, size],
    });
    const bias = read(outputs);
    const mean = read(outputs);
    const variance = read(outputs);
    return {
      kernel,
      offset: np.array(
        mean.map((value, i) => bias[i] - value),
        {
          shape: [1, outputs, 1, 1],
        },
      ),
      scale: np.array(
        variance.map((value) => 1 / Math.sqrt(value + 1e-5)),
        {
          shape: [1, outputs, 1, 1],
        },
      ),
    };
  }
  function dense(inputs: number, outputs: number): Dense {
    return {
      kernel: np.array(read(inputs * outputs), { shape: [outputs, inputs] }),
      bias: np.array(read(outputs)),
    };
  }
  const input = convolution(inputPlanes, width, 3);
  const tower = Array.from({ length: blocks }, () => [
    convolution(width, width, 3),
    convolution(width, width, 3),
  ]);
  const policyConv = convolution(width, 32, 1);
  const policyDense = dense(2048, policySize);
  const valueConv = convolution(width, 32, 1);
  const valueHidden = dense(2048, 128);
  const valueOutput = dense(128, 1);
  function conv(x: np.Array, layer: Conv) {
    return lax
      .conv(x, layer.kernel.ref, [1, 1], 'SAME')
      .add(layer.offset.ref)
      .mul(layer.scale.ref);
  }
  function affine(x: np.Array, layer: Dense) {
    return np.matmul(x, layer.kernel.ref.transpose()).add(layer.bias.ref);
  }
  async function evaluate(features: Float32Array<ArrayBuffer>) {
    let x = nn.relu(
      conv(
        np.array(features, {
          shape: [1, inputPlanes, 8, 8],
        }),
        input,
      ),
    );
    for (const [first, second] of tower)
      x = nn.relu(conv(nn.relu(conv(x.ref, first)), second).add(x));
    const logits = affine(
      nn.relu(conv(x.ref, policyConv)).reshape([1, 2048]),
      policyDense,
    );
    const hidden = nn.relu(
      affine(nn.relu(conv(x, valueConv)).reshape([1, 2048]), valueHidden),
    );
    const value = np.tanh(affine(hidden, valueOutput));
    const [policy, score] = await Promise.all([logits.data(), value.data()]);
    return { policy: Float32Array.from(policy), value: Number(score[0]) };
  }
  return { blocks, width, evaluate };
}

export async function legacyLeela(path: string) {
  if (!(await init('wasm')).includes('wasm'))
    throw new Error('JAX-JS Wasm initialization failed.');
  defaultDevice('wasm');
  return load(path);
}
