"""Strict metadata-only layer inventory for the supported qwen35moe GGUF layout.

No tensor bytes are loaded and no forward pass is implied. A complete,
shape-checked inventory is a prerequisite for planning bounded layer windows.
"""

from collections import Counter
from dataclasses import dataclass
import re

from .gguf_index import GGUFIndex, TensorSpan
from .gguf_matrix import SUPPORTED_CPU_TYPES


MAX_LAYERS = 4096
_HEAD = frozenset(("token_embd.weight", "output.weight", "output_norm.weight"))
_COMMON = frozenset((
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
    "ffn_down_shexp.weight", "attn_norm.weight",
    "post_attention_norm.weight"))
_SSM = frozenset((
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_a",
    "ssm_conv1d.weight", "ssm_dt.bias", "ssm_alpha.weight",
    "ssm_beta.weight", "ssm_norm.weight"))
_ATTENTION = frozenset((
    "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"))
_LAYER_NAME = re.compile(r"blk\.(0|[1-9][0-9]*)\.(.+)\Z")


@dataclass(frozen=True)
class LayerInventory:
    index: int
    kind: str
    tensors: tuple[TensorSpan, ...]
    exact_bytes: int


@dataclass(frozen=True)
class Qwen35Manifest:
    path: str
    embedding_width: int
    vocabulary_size: int
    expert_count: int
    expert_width: int
    head: tuple[TensorSpan, ...]
    layers: tuple[LayerInventory, ...]
    exact_tensor_bytes: int
    tensor_types: tuple[tuple[int, int], ...]
    cpu_row_unsupported_types: tuple[int, ...]

    @property
    def tensor_count(self) -> int:
        return len(self.head) + sum(len(layer.tensors) for layer in self.layers)


@dataclass(frozen=True)
class PairedLayer:
    index: int
    per_model_bytes: tuple[int, ...]
    total_bytes: int


def _shape(tensors: dict[str, TensorSpan], name: str,
           dimensions: tuple[int, ...]) -> None:
    if tensors[name].dimensions != dimensions:
        raise ValueError(f"invalid qwen35moe shape: {name}")


def inspect_qwen35(index: GGUFIndex) -> Qwen35Manifest:
    """Reject missing, extra or incompatible tensors before weight I/O.

    This validates observed layout relations, not the numerical meaning of
    recurrence, attention, expert routing or quantization.
    """
    if index.architecture != "qwen35moe":
        raise ValueError("unsupported GGUF model architecture")
    if not index.tensors or any(not t.exact_payload_size or t.size <= 0 or
                                not t.dimensions or any(d <= 0 for d in t.dimensions)
                                for t in index.tensors):
        raise ValueError("qwen35moe requires exact, nonempty tensor spans")
    head: dict[str, TensorSpan] = {}
    groups: dict[int, dict[str, TensorSpan]] = {}
    for tensor in index.tensors:
        match = _LAYER_NAME.fullmatch(tensor.name)
        if match:
            digits, suffix = match.groups()
            if len(digits) > 4 or int(digits) >= MAX_LAYERS:
                raise ValueError("qwen35moe layer index exceeds supported bound")
            layer = groups.setdefault(int(digits), {})
            if suffix in layer:
                raise ValueError("duplicate qwen35moe tensor")
            layer[suffix] = tensor
        else:
            if tensor.name not in _HEAD or tensor.name in head:
                raise ValueError(f"unrecognized qwen35moe tensor: {tensor.name}")
            head[tensor.name] = tensor
    if set(head) != _HEAD or not groups or sorted(groups) != list(range(len(groups))):
        raise ValueError("incomplete qwen35moe head or layer sequence")
    emb = head["output_norm.weight"].dimensions
    tokens = head["token_embd.weight"].dimensions
    if (len(emb) != 1 or len(tokens) != 2 or
            tokens != head["output.weight"].dimensions or tokens[0] != emb[0] or
            not 1 <= emb[0] <= 65536 or not 1 <= tokens[1] <= 4_000_000):
        raise ValueError("invalid qwen35moe embedding or output layout")
    width, vocabulary = tokens
    first = groups[0]
    if "ffn_gate_exps.weight" not in first:
        raise ValueError("missing qwen35moe expert tensor")
    expert_shape = first["ffn_gate_exps.weight"].dimensions
    if (len(expert_shape) != 3 or expert_shape[0] != width or
            not 1 <= expert_shape[1] <= 65536 or
            not 1 <= expert_shape[2] <= 4096):
        raise ValueError("invalid qwen35moe expert layout")
    expert_width, experts = expert_shape[1:]
    layers = []
    for number in range(len(groups)):
        layer = groups[number]
        names = set(layer)
        kind = ("ssm" if names == _COMMON | _SSM else
                "attention" if names == _COMMON | _ATTENTION else None)
        if kind is None:
            raise ValueError(f"incomplete or mixed qwen35moe layer {number}")
        _shape(layer, "ffn_gate_exps.weight", (width, expert_width, experts))
        _shape(layer, "ffn_up_exps.weight", (width, expert_width, experts))
        _shape(layer, "ffn_down_exps.weight", (expert_width, width, experts))
        _shape(layer, "ffn_gate_inp.weight", (width, experts))
        _shape(layer, "ffn_gate_shexp.weight", (width, expert_width))
        _shape(layer, "ffn_up_shexp.weight", (width, expert_width))
        _shape(layer, "ffn_down_shexp.weight", (expert_width, width))
        gate = layer["ffn_gate_inp_shexp.weight"].dimensions
        if gate not in ((width,), (width, 1)):
            raise ValueError("invalid qwen35moe shared expert gate")
        _shape(layer, "attn_norm.weight", (width,))
        _shape(layer, "post_attention_norm.weight", (width,))
        if kind == "ssm":
            state = layer["ssm_a"].dimensions
            if len(state) != 1 or state[0] > width or state[0] < 1:
                raise ValueError("invalid qwen35moe recurrent state")
            _shape(layer, "attn_qkv.weight", (width, 4 * width))
            _shape(layer, "attn_gate.weight", (width, 2 * width))
            _shape(layer, "ssm_out.weight", (2 * width, width))
            _shape(layer, "ssm_dt.bias", state)
            _shape(layer, "ssm_alpha.weight", (width, state[0]))
            _shape(layer, "ssm_beta.weight", (width, state[0]))
            _shape(layer, "ssm_norm.weight", (4 * state[0],))
            conv = layer["ssm_conv1d.weight"].dimensions
            if len(conv) != 2 or not 1 <= conv[0] <= 64 or conv[1] != 4 * width:
                raise ValueError("invalid qwen35moe convolution layout")
        else:
            norm = layer["attn_q_norm.weight"].dimensions
            if len(norm) != 1 or not 1 <= norm[0] <= width:
                raise ValueError("invalid qwen35moe attention norm")
            _shape(layer, "attn_k_norm.weight", norm)
            _shape(layer, "attn_q.weight", (width, 4 * width))
            _shape(layer, "attn_k.weight", (width, 2 * norm[0]))
            _shape(layer, "attn_v.weight", (width, 2 * norm[0]))
            _shape(layer, "attn_output.weight", (2 * width, width))
        ordered = tuple(layer[name] for name in sorted(layer))
        layers.append(LayerInventory(number, kind, ordered,
                                     sum(t.size for t in ordered)))
    ordered_head = tuple(head[name] for name in sorted(head))
    return Qwen35Manifest(index.path, width, vocabulary, experts, expert_width,
                          ordered_head, tuple(layers),
                          sum(t.size for t in index.tensors),
                          tuple(sorted(Counter(t.type_code for t in index.tensors).items())),
                          tuple(sorted({t.type_code for t in index.tensors
                                        if t.type_code not in SUPPORTED_CPU_TYPES})))


def pair_layer_footprints(manifests: tuple[Qwen35Manifest, ...]) -> tuple[PairedLayer, ...]:
    """Read-only per-layer footprint for two or more distinct checkpoints.

    All models must have the same number of layers. A positive footprint is
    only a necessary bound; it is not an executable placement or schedule.
    """
    if (len(manifests) < 2 or len({item.path for item in manifests}) != len(manifests)
            or len({len(item.layers) for item in manifests}) != 1):
        raise ValueError("pairing needs distinct models with equal layer counts")
    return tuple(PairedLayer(number, tuple(item.layers[number].exact_bytes
                                           for item in manifests),
                             sum(item.layers[number].exact_bytes
                                 for item in manifests))
                 for number in range(len(manifests[0].layers)))
