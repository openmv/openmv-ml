# Quantization-aware training (QAT) wrapper for NanoFlowNet, with tfmot. Layers the default 8-bit
# scheme doesn't know (Multiply, ...) get their output quantized only, which is what the TFLite
# int8 converter does for those ops.
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import tensorflow_model_optimization as tfmot

qk = tfmot.quantization.keras
L = tf.keras.layers

# Layers without weights whose output gets a quantizer.
OUTPUT_ONLY = (L.Multiply, L.GlobalAveragePooling2D, L.Reshape, L.UpSampling2D, L.Add, L.Concatenate)


class OutputQuantizeConfig(qk.QuantizeConfig):
    def get_weights_and_quantizers(self, layer):
        return []

    def get_activations_and_quantizers(self, layer):
        return []

    def set_quantize_weights(self, layer, quantize_weights):
        pass

    def set_quantize_activations(self, layer, quantize_activations):
        pass

    def get_output_quantizers(self, layer):
        return [qk.quantizers.MovingAverageQuantizer(num_bits=8, per_axis=False, symmetric=False,
                                                     narrow_range=False)]

    def get_config(self):
        return {}


def strip(qat_model):
    """The float model of a QAT model: the same graph (with the separable convolutions split as
    QAT split them) and the trained float weights, without fake quantization. Converted to INT8
    with calibration, it matches float more closely than converting the QAT graph, which inserts
    requantize ops at concatenations and average pools that training never simulated."""
    weights = {}

    def clone(layer):
        kind = type(layer).__name__
        if kind == "QuantizeWrapperV2":
            cfg = layer.layer.get_config()
            act = cfg.get("activation")
            if isinstance(act, dict) and act.get("class_name") == "QuantizeAwareActivation":
                cfg["activation"] = act["config"]["activation"]
            new = layer.layer.__class__.from_config(cfg)
            # The float variables belong to the wrapper and are named after the inner layer.
            weights[new.name] = {w.name.split("/")[-1]: w.numpy() for w in layer.weights
                                 if not w.name.startswith("quant_")}
            return new
        if kind == "QuantizeLayer":
            return L.Activation("linear", name=layer.name)
        return layer.__class__.from_config(layer.get_config())

    model = tf.keras.models.clone_model(qat_model, clone_function=clone)
    for layer in model.layers:
        if layer.name in weights and layer.weights:
            layer.set_weights([weights[layer.name][w.name.split("/")[-1]] for w in layer.weights])
    return model


def quantize(model):
    """model: the float training model. Returns the QAT model (same inputs and outputs)."""

    def annotate(layer):
        if layer.name == "context_broadcast" or type(layer).__name__ in ("PoolNPU", "UpsampleNPU"):
            # nanoflownet_model expand_context / npu_ops: export-time rewrites without trained
            # weights, kept out of QAT (the converter calibrates them).
            return layer
        if isinstance(layer, OUTPUT_ONLY):
            return qk.quantize_annotate_layer(layer, OutputQuantizeConfig())
        if isinstance(layer, L.InputLayer):
            return layer
        return qk.quantize_annotate_layer(layer)

    annotated = tf.keras.models.clone_model(model, clone_function=annotate)
    with qk.quantize_scope({"OutputQuantizeConfig": OutputQuantizeConfig}):
        return qk.quantize_apply(annotated)
