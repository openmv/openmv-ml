# Exports a model trained with --int8 to an int8 .tflite, for the NPUs. For each stride,
# the outputs are the boxes, the objectness logits, the best class logit of each cell, and
# all of its class logits. With one class, the last two are the same and there is only one.
# Usage: python export.py <int8 model.pt or exported .tflite> <out.tflite> [neuralart.json]
#
# With the firmware's lib/stai/scripts/neuralart.json, and stedgeai in the PATH, this also makes
# sure that the N6 runs all of the activations on the NPU. That needs the compiler, so if it's
# not on the machine that exports the model, do it later with the .tflite as the input.
import copy
import os
import re
import shutil
import subprocess
import sys
import tempfile
import torch
import torchao.quantization.pt2e as pt2e
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e


class ChannelsLast(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return tuple(y.permute(0, 2, 3, 1) for y in self.model(x.permute(0, 3, 1, 2)))


def add_best_class(path):
    # Adds the maximum over the classes. It has the type and the scale of its input, so
    # it's exact in int8.
    import flatbuffers
    import numpy as np
    from ai_edge_litert import schema_py_generated as s
    with open(path, "rb") as f:
        m = s.ModelT.InitFromPackedBuf(bytearray(f.read()), 0)
    g = m.subgraphs[0]
    code = s.OperatorCodeT()
    code.builtinCode = code.deprecatedBuiltinCode = s.BuiltinOperator.REDUCE_MAX
    code.version = 2
    m.operatorCodes.append(code)
    axis = s.BufferT()
    axis.data = np.frombuffer(np.array([3], np.int32).tobytes(), np.uint8)
    m.buffers.append(axis)
    t = s.TensorT()
    t.name, t.shape, t.type, t.buffer = b"class_axis", [1], s.TensorType.INT32, len(m.buffers) - 1
    g.tensors.append(t)
    at = len(g.tensors) - 1
    for i in list(g.outputs)[2::3]:     # The class logits, the third output of each stride.
        best = copy.deepcopy(g.tensors[i])
        best.name = b"best_class_%d" % best.shape[1]
        best.shape = [*best.shape[:3], 1]
        best.shapeSignature = None
        m.buffers.append(s.BufferT())
        best.buffer = len(m.buffers) - 1
        g.tensors.append(best)
        op = s.OperatorT()
        op.opcodeIndex = len(m.operatorCodes) - 1
        op.inputs, op.outputs = [i, at], [len(g.tensors) - 1]
        op.builtinOptionsType, op.builtinOptions = s.BuiltinOptions.ReducerOptions, s.ReducerOptionsT()
        op.builtinOptions.keepDims = True
        g.operators.append(op)
        g.outputs = [*g.outputs, op.outputs[0]]
        if m.signatureDefs:
            n = s.TensorMapT()
            n.name, n.tensorIndex = best.name, op.outputs[0]
            m.signatureDefs[0].outputs.append(n)
    b = flatbuffers.Builder(0)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    with open(path, "wb") as f:
        f.write(b.Output())


def keep_sums_in_range(path):
    # Works around a bug in the N6 compiler (ST Edge AI 4.0.1). The NPU keeps the sums of a
    # convolution in 16 bits, scaled by one shift for the whole layer. The compiler picks the
    # shift from abs(sum(w)) of each kernel, which is what a flat input gives, instead of from
    # sum(abs(w)). In the kernels of the first layer that find edges, the positive and the
    # negative weights cancel out, so the shift is too small and the sums saturate. There's no
    # error, the outputs are just wrong: a person model found 3 of the 11 people in a photo.
    #
    # This adds a channel to the layer with all of its weights positive, and a sum as large as
    # the largest one that the other channels can reach, so the shift is right for all of them.
    # The 1x1 convolution at the end of the branch has zero weights for it, so the outputs of
    # the model are exactly the same. It only fixes the first layers, which take the image: in
    # the models so far the sums of the others fit, check them again if the model changes.
    import flatbuffers
    import numpy as np
    from ai_edge_litert import schema_py_generated as s
    with open(path, "rb") as f:
        m = s.ModelT.InitFromPackedBuf(bytearray(f.read()), 0)
    g, ops = m.subgraphs[0], s.BuiltinOperator
    types = {s.TensorType.INT8: np.int8, s.TensorType.INT32: np.int32}

    def kind(op):
        code = m.operatorCodes[op.opcodeIndex]
        return max(code.builtinCode, code.deprecatedBuiltinCode)

    def values(i):
        t = g.tensors[i]
        return np.frombuffer(bytes(m.buffers[t.buffer].data), types[t.type]).reshape(t.shape)

    def extend(i, value, axis, scale=None):
        # Returns a copy of a constant tensor, with one more channel.
        t, v = copy.deepcopy(g.tensors[i]), values(i)
        shape = list(v.shape)
        shape[axis] = 1
        v = np.concatenate([v, np.full(shape, value, v.dtype)], axis)
        data = s.BufferT()
        data.data = np.frombuffer(v.tobytes(), np.uint8)
        m.buffers.append(data)
        t.name, t.buffer = bytes(t.name) + b"_extended", len(m.buffers) - 1
        t.shape, t.shapeSignature = np.array(v.shape, np.int32), None
        if scale is not None:
            q = t.quantization
            q.scale = np.append(q.scale, scale).astype(np.float32)
            q.zeroPoint = np.append(q.zeroPoint, 0).astype(np.int64)
            q.quantizedDimension = axis     # Not always set, with only one channel.
        g.tensors.append(t)
        return len(g.tensors) - 1

    def widen(i, channels):
        t = g.tensors[i]
        t.shape, t.shapeSignature = np.array([*t.shape[:3], channels], np.int32), None

    for k, op in enumerate(g.operators):
        if kind(op) != ops.CONV_2D or op.inputs[0] != g.inputs[0]:
            continue
        x, w, b = op.inputs
        v = values(w).astype(int)
        v = v.reshape(len(v), -1)
        need = max(np.maximum(v, 0).sum(1).max(), np.maximum(-v, 0).sum(1).max())
        if abs(v.sum(1)).max() >= need / 2:
            continue                        # At most one bit short, and never seen to matter.
        channels = len(v) + 1
        scale = max(g.tensors[w].quantization.scale)
        op.inputs = [x, extend(w, int(np.ceil(need / v.shape[1])), 0, scale),
                     extend(b, 0, 0, scale * g.tensors[x].quantization.scale[0])]
        widen(op.outputs[0], channels)
        conv = op.opcodeIndex
        branch = {int(op.outputs[0])}       # The tensors with the extra channel.
        for op in g.operators[k + 1:]:
            if not branch & {int(i) for i in op.inputs}:
                continue
            if kind(op) == ops.CONV_2D:     # The end of the branch.
                x, w, b = op.inputs
                op.inputs = [x, extend(w, 0, 3), b]
                continue
            if kind(op) == ops.DEPTHWISE_CONV_2D and op.builtinOptions.depthMultiplier > 1:
                # Also the end of the branch: the converter writes a convolution that has only
                # one input channel as a depthwise one, so change it back to add a channel.
                x, w, b = op.inputs
                t, v = copy.deepcopy(g.tensors[w]), values(w).transpose(3, 1, 2, 0)
                if len(values(w)) != 1 or v.shape[1:3] != (1, 1):
                    raise ValueError("Unexpected convolution after the first layer")
                data = s.BufferT()
                data.data = np.frombuffer(v.tobytes(), np.uint8)
                m.buffers.append(data)
                t.buffer, t.shape, t.shapeSignature = len(m.buffers) - 1, np.array(v.shape, np.int32), None
                t.quantization.quantizedDimension = 0
                g.tensors.append(t)
                old, new = op.builtinOptions, s.Conv2DOptionsT()
                new.padding, new.strideW, new.strideH = old.padding, old.strideW, old.strideH
                new.dilationWFactor = new.dilationHFactor = 1
                new.fusedActivationFunction = old.fusedActivationFunction
                op.opcodeIndex = conv
                op.builtinOptionsType, op.builtinOptions = s.BuiltinOptions.Conv2DOptions, new
                op.inputs = [x, extend(len(g.tensors) - 1, 0, 3), b]
                continue
            if kind(op) == ops.DEPTHWISE_CONV_2D:
                x, w, b = op.inputs
                scale = min(g.tensors[w].quantization.scale)
                op.inputs = [x, extend(w, 0, 3, scale),
                             extend(b, 0, 0, scale * g.tensors[x].quantization.scale[0])]
            elif kind(op) not in (ops.LOGISTIC, ops.MUL, ops.PAD):
                raise ValueError("Unexpected operator after the first layer")
            widen(op.outputs[0], channels)
            branch.add(int(op.outputs[0]))
    b = flatbuffers.Builder(0)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    with open(path, "wb") as f:
        f.write(b.Output())


def software_epochs(path, config):
    # Compiles the model for the N6, and returns the number of steps that run on the CPU.
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["stedgeai", "generate", "--target", "stm32n6", "--model", os.path.abspath(path),
                        "--st-neural-art", "default@" + os.path.abspath(config), "--workspace", d + "/ws",
                        "--output", d + "/gen", "--quiet"], check=True, cwd=d, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL)
        with open(d + "/gen/network_generate_report.txt") as f:
            return int(re.search(r"pure software \(SW\) epochs\s+(\d+)", f.read()).group(1))


def keep_activations_on_npu(path, config):
    # Works around another problem of the N6 compiler (ST Edge AI 4.0.1). With some output
    # scales it can't fit a SiLU on the NPU, and runs it on the CPU in floating point instead.
    # One in 108 of them doubled the time of a person model, from 8 to 16 ms. There's no simple
    # rule for the scales that work, so this tries slightly larger ones until they all do. A
    # larger scale clips nothing, and the layers after it are updated to match. The ones seen so
    # far had the smallest output scale for their input scale, so it starts with those. This
    # changes the outputs a little, so score the model again.
    import flatbuffers
    import numpy as np
    from ai_edge_litert import schema_py_generated as s
    ops = s.BuiltinOperator

    def load():
        with open(path, "rb") as f:
            return s.ModelT.InitFromPackedBuf(bytearray(f.read()), 0)

    def kind(m, op):
        code = m.operatorCodes[op.opcodeIndex]
        return max(code.builtinCode, code.deprecatedBuiltinCode)

    def activations(m):
        # The multiplications of the SiLUs, x * sigmoid(x), by output scale / input scale.
        g, found = m.subgraphs[0], []
        made = {int(op.outputs[0]): op for op in g.operators}
        for k, op in enumerate(g.operators):
            if kind(m, op) != ops.MUL:
                continue
            for x, y in (op.inputs[:2], op.inputs[1::-1]):
                if y in made and kind(m, made[y]) == ops.LOGISTIC and made[y].inputs[0] == x:
                    found.append((g.tensors[op.outputs[0]].quantization.scale[0] /
                                  g.tensors[x].quantization.scale[0], k))
        return [k for _, k in sorted(found)]

    def scale_output(m, k, factor):
        g = m.subgraphs[0]
        todo = [int(g.operators[k].outputs[0])]
        while todo:
            i = todo.pop()
            if i in g.outputs:
                raise ValueError("The activation is an output of the model")
            q = g.tensors[i].quantization
            q.scale = (np.asarray(q.scale, np.float64) * factor).astype(np.float32)
            for op in g.operators:
                if i not in op.inputs:
                    continue
                if kind(m, op) == ops.PAD:          # Has the scale of its input.
                    todo.append(int(op.outputs[0]))
                    continue
                if kind(m, op) not in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
                    raise ValueError("Unexpected operator after the activation")
                # The scale of the bias is the scale of the input * the scale of the weights.
                w, b = g.tensors[op.inputs[1]], g.tensors[op.inputs[2]]
                if sum(t.buffer == b.buffer for t in g.tensors) != 1 or \
                        sum(op.inputs[2] in o.inputs for o in g.operators) != 1:
                    raise ValueError("The bias is shared")
                v = np.frombuffer(bytes(m.buffers[b.buffer].data), np.int32).astype(np.float64)
                old = np.asarray(b.quantization.scale, np.float64)
                b.quantization.scale = (float(q.scale[0]) *
                                        np.asarray(w.quantization.scale, np.float64)).astype(np.float32)
                v = np.round(v * old / b.quantization.scale).astype(np.int32)
                m.buffers[b.buffer].data = np.frombuffer(v.tobytes(), np.uint8)

    count, skip = software_epochs(path, config), []
    print("Steps on the CPU:", count)
    while count:
        k = next(k for k in activations(load()) if k not in skip)
        for factor in np.arange(1.02, 1.21, 0.02):
            m = load()
            try:
                scale_output(m, k, factor)
            except ValueError as e:
                print(f"Activation {k}: {e}")
                break
            b = flatbuffers.Builder(0)
            b.Finish(m.Pack(b), file_identifier=b"TFL3")
            with tempfile.TemporaryDirectory() as d:
                test = os.path.join(d, "model.tflite")
                with open(test, "wb") as f:
                    f.write(b.Output())
                left = software_epochs(test, config)
                if left < count:
                    shutil.copyfile(test, path)
                    print(f"Activation {k}: output scale * {factor:.2f}, {left} steps left on the CPU")
                    count = left
                    break
        skip.append(k)
        if len(skip) == 5 and count:
            raise RuntimeError(f"{count} steps still run on the CPU")


def convert():
    import litert_torch
    from litert_torch.quantize.quant_config import QuantConfig
    from quant import prepare, quantizer
    ckpt, out = torch.load(sys.argv[1], map_location="cpu", weights_only=False), sys.argv[2]
    size = ckpt["size"]
    graph = prepare(ckpt["model"], size)
    graph.load_state_dict(ckpt["int8"])
    graph.apply(pt2e.disable_observer)
    pt2e.move_exported_model_to_eval(graph)
    model = ChannelsLast(convert_pt2e(graph, fold_quantize=False))
    for m in model.modules():
        m.training = False
    litert_torch.convert(model, (torch.rand(1, size, size, 3),),
                         quant_config=QuantConfig(pt2e_quantizer=quantizer())).export(out)
    if ckpt["model"].head.cls_preds[0].out_channels > 1:
        add_best_class(out)
    keep_sums_in_range(out)


def main():
    if sys.argv[1].endswith(".tflite"):
        shutil.copyfile(sys.argv[1], sys.argv[2])
    else:
        convert()
    if len(sys.argv) > 3:
        keep_activations_on_npu(sys.argv[2], sys.argv[3])
    print(sys.argv[2])


if __name__ == "__main__":
    main()
