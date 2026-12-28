"""Reject incomplete hybrid model layouts before staging full checkpoints."""

import unittest
from dataclasses import replace
from math import prod

from plasma.gguf_index import GGUFIndex, TensorSpan
from plasma.qwen35_manifest import inspect_qwen35, pair_layer_footprints


def synthetic_index(path="first.gguf", kinds=("ssm", "attention", "ssm")):
    shapes = {"token_embd.weight": (8, 16), "output.weight": (8, 16),
              "output_norm.weight": (8,)}
    for layer, kind in enumerate(kinds):
        prefix = f"blk.{layer}."
        common = {
            "ffn_gate_exps.weight": (8, 4, 3),
            "ffn_up_exps.weight": (8, 4, 3),
            "ffn_down_exps.weight": (4, 8, 3),
            "ffn_gate_inp.weight": (8, 3),
            "ffn_gate_inp_shexp.weight": (8,),
            "ffn_gate_shexp.weight": (8, 4),
            "ffn_up_shexp.weight": (8, 4),
            "ffn_down_shexp.weight": (4, 8),
            "attn_norm.weight": (8,),
            "post_attention_norm.weight": (8,)}
        branch = ({"attn_qkv.weight": (8, 32), "attn_gate.weight": (8, 16),
                   "ssm_out.weight": (16, 8), "ssm_a": (2,),
                   "ssm_conv1d.weight": (3, 32), "ssm_dt.bias": (2,),
                   "ssm_alpha.weight": (8, 2), "ssm_beta.weight": (8, 2),
                   "ssm_norm.weight": (8,)} if kind == "ssm" else
                  {"attn_q.weight": (8, 32), "attn_k.weight": (8, 4),
                   "attn_v.weight": (8, 4), "attn_output.weight": (16, 8),
                   "attn_q_norm.weight": (2,), "attn_k_norm.weight": (2,)})
        shapes.update({prefix + name: dims for name, dims in (common | branch).items()})
    offset = 0
    tensors = []
    for name, dimensions in shapes.items():
        size = prod(dimensions) * 4
        tensors.append(TensorSpan(name, dimensions, 0, offset, size, True))
        offset += size
    return GGUFIndex(path, "qwen35moe", 32, tuple(tensors), (1, 1, offset, 1), ())


class ManifestTests(unittest.TestCase):
    def test_complete_mixed_layers_and_two_model_footprints(self):
        first = inspect_qwen35(synthetic_index())
        second = inspect_qwen35(synthetic_index("second.gguf", ("attention", "ssm", "attention")))
        self.assertEqual((first.embedding_width, first.vocabulary_size,
                          first.expert_count, first.expert_width), (8, 16, 3, 4))
        self.assertEqual(tuple(layer.kind for layer in first.layers),
                         ("ssm", "attention", "ssm"))
        self.assertEqual(first.tensor_count, len(synthetic_index().tensors))
        pairs = pair_layer_footprints((first, second))
        self.assertEqual(len(pairs), 3)
        self.assertEqual(tuple(item.total_bytes for item in pairs),
                         tuple(sum(item.layers[i].exact_bytes for item in (first, second))
                               for i in range(3)))

    def test_missing_extra_or_incompatible_layers_fail_before_bytes(self):
        valid = synthetic_index()
        missing = replace(valid, tensors=tuple(t for t in valid.tensors
                                               if t.name != "blk.1.attn_k.weight"))
        with self.assertRaisesRegex(ValueError, "incomplete or mixed"):
            inspect_qwen35(missing)
        wrong = replace(valid, tensors=tuple(replace(t, dimensions=(4, 8, 3))
                                            if t.name == "blk.0.ffn_gate_exps.weight" else t
                                            for t in valid.tensors))
        with self.assertRaisesRegex(ValueError, "expert layout"):
            inspect_qwen35(wrong)
        extra = replace(valid, tensors=(*valid.tensors,
                         TensorSpan("blk.1.unrecognized.weight", (8,), 0, 100000, 32, True)))
        with self.assertRaisesRegex(ValueError, "incomplete or mixed"):
            inspect_qwen35(extra)
        opaque = replace(valid, tensors=(replace(valid.tensors[0], exact_payload_size=False),
                                         *valid.tensors[1:]))
        with self.assertRaisesRegex(ValueError, "exact"):
            inspect_qwen35(opaque)

    def test_reject_gaps_and_invalid_pairing(self):
        valid = synthetic_index()
        gap = replace(valid, tensors=tuple(replace(t, name=t.name.replace("blk.2.", "blk.3."))
                                           for t in valid.tensors))
        with self.assertRaisesRegex(ValueError, "layer sequence"):
            inspect_qwen35(gap)
        first = inspect_qwen35(valid)
        with self.assertRaisesRegex(ValueError, "distinct"):
            pair_layer_footprints((first, first))
        smaller = inspect_qwen35(synthetic_index("second.gguf", ("ssm", "attention")))
        with self.assertRaisesRegex(ValueError, "equal layer counts"):
            pair_layer_footprints((first, smaller))


if __name__ == "__main__":
    unittest.main()
