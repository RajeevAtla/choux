type Bytes = Uint8Array<ArrayBuffer>;
type Field = [number, number | Bytes];
export type OnnxTensor = {
  data: Float32Array<ArrayBuffer> | number[];
  shape: number[];
};
export type OnnxNode = {
  op: string;
  inputs: string[];
  outputs: string[];
  attrs: Map<string, number | number[]>;
};

const decode = new TextDecoder();

function* fields(bytes: Bytes): Generator<Field> {
  let offset = 0;
  function varint() {
    let value = 0n;
    for (let shift = 0n; shift < 70n && offset < bytes.length; shift += 7n) {
      const byte = bytes[offset++];
      value |= BigInt(byte & 127) << shift;
      if (byte < 128) return Number(BigInt.asIntN(64, value));
    }
    throw new Error('Invalid ONNX protobuf varint.');
  }
  while (offset < bytes.length) {
    const tag = varint();
    const wire = tag & 7;
    if (wire === 0) yield [tag >>> 3, varint()];
    else {
      const length =
        wire === 2 ? varint() : wire === 5 ? 4 : wire === 1 ? 8 : -1;
      if (length < 0 || offset + length > bytes.length)
        throw new Error('Invalid ONNX protobuf field.');
      yield [tag >>> 3, bytes.subarray(offset, offset + length)];
      offset += length;
    }
  }
}

function bytes(value: Field[1] | undefined) {
  if (!(value instanceof Uint8Array)) throw new Error('Expected ONNX bytes.');
  return value;
}

function str(value: Field[1] | undefined) {
  return decode.decode(bytes(value));
}

function integer(value: Field[1]) {
  if (typeof value !== 'number') throw new Error('Expected ONNX integer.');
  return value;
}

function first(message: ReadonlyArray<Field>, key: number) {
  return message.find(([tag]) => tag === key)?.[1];
}

function all(message: ReadonlyArray<Field>, key: number) {
  return message.filter(([tag]) => tag === key).map(([, value]) => value);
}

function tensor(encoded: Bytes): [string, OnnxTensor] {
  const message = [...fields(encoded)];
  const shape = all(message, 1).map(integer);
  const dtype = first(message, 2);
  const name = str(first(message, 8));
  const raw = bytes(first(message, 9));
  const width = dtype === 7 ? 8 : 4;
  if (raw.length !== shape.reduce((size, dimension) => size * dimension, width))
    throw new Error(`Invalid ONNX tensor size for ${name}.`);
  if (dtype === 1)
    return [name, { data: new Float32Array(raw.slice().buffer), shape }];
  if (dtype !== 6 && dtype !== 7)
    throw new Error(`Unsupported ONNX tensor type ${dtype}.`);
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const data = Array.from({ length: raw.length / width }, (_, index) =>
    width === 4
      ? view.getInt32(index * width, true)
      : Number(view.getBigInt64(index * width, true)),
  );
  return [name, { data, shape }];
}

function node(encoded: Bytes): OnnxNode {
  const message = [...fields(encoded)];
  const attrs = new Map<string, number | number[]>();
  for (const value of all(message, 5)) {
    const attr = [...fields(bytes(value))];
    const name = str(first(attr, 1));
    const type = first(attr, 20);
    if (type === 1) {
      const raw = bytes(first(attr, 2));
      attrs.set(
        name,
        new DataView(raw.buffer, raw.byteOffset, 4).getFloat32(0, true),
      );
    } else if (type === 2) {
      attrs.set(name, integer(first(attr, 3) ?? 0));
    } else if (type === 7) {
      attrs.set(name, all(attr, 8).map(integer));
    } else {
      throw new Error(`Unsupported ONNX attribute type ${type}.`);
    }
  }
  return {
    op: str(first(message, 4)),
    inputs: all(message, 1).map(str),
    outputs: all(message, 2).map(str),
    attrs,
  };
}

// This reader targets the standard fp32 graph emitted by Lc0's converter.
export function readOnnx(data: Bytes) {
  const graph = [...fields(bytes(first([...fields(data)], 7)))];
  return {
    nodes: all(graph, 1).map((value) => node(bytes(value))),
    tensors: new Map(all(graph, 5).map((value) => tensor(bytes(value)))),
    inputs: all(graph, 11).map((value) =>
      str(first([...fields(bytes(value))], 1)),
    ),
    outputs: all(graph, 12).map((value) =>
      str(first([...fields(bytes(value))], 1)),
    ),
  };
}
