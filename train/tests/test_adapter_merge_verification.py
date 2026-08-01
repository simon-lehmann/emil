"""T14 — the quantizer's ADAPTER path is delta-verified and lineage-carrying:

* a no-op merge (merged weight == base weight) fails verify_merge_deltas and
  merge_verified raises — the quant aborts instead of serving BASE weights
  labeled as tuned;
* quantize_nvfp4's ADAPTER branch goes through merge_lora's verified path,
  never a bare merge_and_unload;
* ADAPTER-path lineage carries dataset_id from the adapter dir
  (merge_lora.adapter_lineage -> build_lineage), not from the source model;
* W4A4 calibration hard-fails when the chat template rejects a row — no
  json.dumps fallback text ever calibrates activation scales;
* every calibration render carries the serve-time tools block (T4: the served
  format always does — a tools-free render is a distribution shift);
* the mtp draft head survives the WHOLE pipeline (2026-08-01): one shared model
  class resolution, load parity vs the base index, post-merge tensor parity,
  and post-quant survival of every ignore-listed tensor — with source-level
  asserts so no call site can be deleted silently.

Stub tensors/modules stand in for torch (unavailable outside the container);
the verification math is the same arithmetic either way.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _util import run_standalone  # noqa: E402

import merge_lora  # noqa: E402
import quantize_nvfp4 as qn  # noqa: E402


class T:
    """Minimal tensor stub: the ops verify_merge_deltas/snapshot_sample use."""

    def __init__(self, vals):
        self.v = [float(x) for x in vals]

    def detach(self):
        return self

    def float(self):
        return self

    def clone(self):
        return T(self.v)

    def __add__(self, o):
        return T([a + b for a, b in zip(self.v, o.v)])

    def __sub__(self, o):
        return T([a - b for a, b in zip(self.v, o.v)])

    def __matmul__(self, o):
        return T([a * b for a, b in zip(self.v, o.v)])

    def __mul__(self, s):
        return T([a * s for a in self.v])

    def abs(self):
        return T([abs(a) for a in self.v])

    def max(self):
        return T([max(self.v)])

    def item(self):
        return self.v[0]


class _Weight:
    def __init__(self, t):
        self.weight = t


class _LoraModule:
    def __init__(self, base, a, b, scale=1.0):
        self.base_layer = _Weight(base)
        self.lora_A = {"default": _Weight(a)}
        self.lora_B = {"default": _Weight(b)}
        self.scaling = {"default": scale}


class _StubPeft:
    """One expert LoRA module; merge_and_unload applies the delta honestly or
    not at all (the no-op bug under test)."""

    def __init__(self, noop):
        self.noop = noop
        self.mod = _LoraModule(base=T([1.0, 2.0]), a=T([0.5, 0.5]),
                               b=T([1.0, 1.0]), scale=1.0)

    def named_modules(self):
        return [("base_model.model.backbone.layers.0.mixer.experts.3.up",
                 self.mod)]

    def merge_and_unload(self):
        outer = self

        class _Merged:
            def named_parameters(self):
                pre = outer.mod.base_layer.weight
                delta = (outer.mod.lora_B["default"].weight
                         @ outer.mod.lora_A["default"].weight) * 1.0
                post = pre if outer.noop else pre + delta
                return [("backbone.layers.0.mixer.experts.3.up.weight", post)]

        return _Merged()


def test_a_noop_merge_fails_verification_and_aborts():
    ok_model = merge_lora.merge_verified(_StubPeft(noop=False), sample_n=1)
    assert ok_model is not None
    try:
        merge_lora.merge_verified(_StubPeft(noop=True), sample_n=1)
    except RuntimeError as exc:
        assert "MERGE VERIFICATION FAILED" in str(exc)
    else:
        raise AssertionError("no-op merge must raise, not return a model")


def test_verify_merge_deltas_counts_missing_and_unmoved_modules():
    snap = [("base_model.model.lin", T([1.0]), T([0.5]))]
    assert merge_lora.verify_merge_deltas(snap, {"lin.weight": T([1.5])}) == 0
    assert merge_lora.verify_merge_deltas(snap, {"lin.weight": T([1.0])}) == 1
    assert merge_lora.verify_merge_deltas(snap, {}) == 1


def test_quantizer_adapter_branch_uses_the_verified_path_only():
    src = inspect.getsource(qn)
    assert "attach_and_merge_verified" in src
    assert "merge_and_unload" not in src, \
        "quantize must never call a bare, unverified merge"


def test_adapter_path_lineage_carries_dataset_id_from_the_adapter_dir():
    with tempfile.TemporaryDirectory() as d:
        run_dir = os.path.join(d, "npc-v9")
        ckpt = os.path.join(run_dir, "checkpoint-120")
        os.makedirs(ckpt)
        with open(os.path.join(run_dir, "dataset_manifest.json"), "w") as fh:
            json.dump({"dataset_id": "ds-adapterrun00"}, fh)
        lin = merge_lora.adapter_lineage(ckpt)
        assert lin["train_run"] == "npc-v9"
        assert lin["dataset_id"] == "ds-adapterrun00"
        lineage = qn.build_lineage(
            "NVFP4A16", "/models/some-merged-base",
            parent={"dataset_id": "ds-stalebase000", "train_run": "old-run"},
            adapter=ckpt, adapter_lin=lin)
        assert lineage["dataset_id"] == "ds-adapterrun00"
        assert lineage["train_run"] == "npc-v9"
        assert lineage["adapter"] == ckpt
    # without an adapter the source model's own lineage carries through
    base_lineage = qn.build_lineage("NVFP4A16", "/models/merged",
                                    parent={"dataset_id": "ds-merged000000",
                                            "train_run": "npc-v9"})
    assert base_lineage["dataset_id"] == "ds-merged000000"
    assert "adapter" not in base_lineage
    hub = qn.build_lineage("NVFP4A16", "nvidia/some-base")
    assert hub["dataset_id"] is None and hub["train_run"] is None


class _RejectingTokenizer:
    def apply_chat_template(self, msgs, **kw):
        raise ValueError("unknown tool_calls shape")


class _OkTokenizer:
    def __init__(self):
        self.calls = []  # kwargs of every render, for argument-level asserts

    def apply_chat_template(self, msgs, **kw):
        self.calls.append(kw)
        return "rendered:" + json.dumps(msgs)


def _index(dir_, names):
    os.makedirs(dir_, exist_ok=True)
    with open(os.path.join(dir_, "model.safetensors.index.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"weight_map": {n: "model-00001.safetensors" for n in names}}, fh)


def test_tensor_parity_catches_a_dropped_mtp_head():
    # The Qwen3.6 base ships an MTP draft head (mtp.* tensors, 1.55x of -Fast's
    # serving speed). A loader whose model class skips the module loses those
    # tensors at save_pretrained behind a warning — the parity check must turn
    # that into a hard abort before quantize/serve.
    with tempfile.TemporaryDirectory() as root:
        base, out = os.path.join(root, "base"), os.path.join(root, "out")
        _index(base, ["model.layers.0.w", "mtp.fc.weight", "lm_head.weight"])
        _index(out, ["model.layers.0.w", "lm_head.weight"])  # mtp dropped
        try:
            merge_lora.verify_tensor_parity(base, out)
        except RuntimeError as exc:
            assert "mtp.fc.weight" in str(exc)
        else:
            raise AssertionError("dropped mtp tensor must abort the merge")
        _index(out, ["model.layers.0.w", "mtp.fc.weight", "lm_head.weight"])
        merge_lora.verify_tensor_parity(base, out)  # parity -> no raise


def test_load_parity_catches_a_class_that_never_materialized_the_mtp_head():
    # The other half of the same guard: the ADAPTER path's delta verification is
    # blind to tensors the model class never materialized (no adapter attaches
    # to a module that does not exist), so the LOADED state dict must be checked
    # against the base index before any expensive work.
    with tempfile.TemporaryDirectory() as root:
        base = os.path.join(root, "base")
        _index(base, ["model.layers.0.w", "mtp.fc.weight"])
        try:
            merge_lora.verify_load_parity(base, {"model.layers.0.w"})
        except RuntimeError as exc:
            assert "mtp.fc.weight" in str(exc)
        else:
            raise AssertionError("a load that dropped mtp tensors must raise")
        # full parity (extra loaded tensors are fine — buffers etc.) -> no raise
        merge_lora.verify_load_parity(
            base, {"model.layers.0.w", "mtp.fc.weight", "rotary.inv_freq"})


def test_post_save_check_scopes_to_ignore_listed_tensors_and_catches_mtp_loss():
    # Full parity is impossible post-quant (Linear weights repack into
    # weight_packed/scales), so the post-save check covers exactly what the
    # ignore list promises to keep BF16 — the mtp draft head above all. A
    # quantized output missing it would serve at ~71 instead of ~108 tok/s
    # while looking perfectly servable.
    class _Cfg:  # no hybrid_override_pattern: the non-Nemotron default path
        pass
    ignore = qn.build_ignore(_Cfg())
    with tempfile.TemporaryDirectory() as root:
        base, out = os.path.join(root, "base"), os.path.join(root, "out")
        _index(base, ["model.layers.0.mlp.up.weight", "mtp.fc.weight",
                      "lm_head.weight", "model.norm.weight"])
        # quantized output: Linear weights repacked, mtp DROPPED
        _index(out, ["model.layers.0.mlp.up.weight_packed",
                     "model.layers.0.mlp.up.weight_scale",
                     "lm_head.weight", "model.norm.weight"])
        try:
            qn.verify_kept_tensors_survived(base, out, ignore)
        except RuntimeError as exc:
            assert "mtp.fc.weight" in str(exc)
        else:
            raise AssertionError("a quant output missing mtp tensors must raise")
        # with the head intact, the repacked Linears must NOT fail the check
        _index(out, ["model.layers.0.mlp.up.weight_packed",
                     "model.layers.0.mlp.up.weight_scale",
                     "mtp.fc.weight", "lm_head.weight", "model.norm.weight"])
        qn.verify_kept_tensors_survived(base, out, ignore)


def test_pipeline_call_sites_cannot_silently_lose_the_parity_checks():
    # Lockstep-style source assertions: deleting a call site fails the suite.
    merge_main = inspect.getsource(merge_lora.main)
    assert "verify_tensor_parity(" in merge_main, \
        "merge_lora.main must verify tensor parity after saving"
    assert "verify_load_parity(" in merge_main, \
        "merge_lora.main must verify the load materialized every base tensor"
    assert "resolve_model_class(" in merge_main, \
        "merge must load through the shared class resolution (not a hardcoded Auto class)"
    quant_main = inspect.getsource(qn.main)
    assert "verify_load_parity(" in quant_main, \
        "quantize main must verify the load (delta verification alone is blind to " \
        "tensors the class never materialized)"
    assert "verify_kept_tensors_survived(" in quant_main, \
        "quantize main must verify ignore-listed tensors survived oneshot's save"
    assert "resolve_model_class(" in quant_main
    # one definition, both callers — quantize must alias merge_lora's resolver
    assert qn.resolve_model_class is merge_lora.resolve_model_class


def test_quantize_default_ignore_keeps_the_mtp_head_bf16():
    import quantize_nvfp4 as qn
    class _Cfg:  # no hybrid_override_pattern: the non-Nemotron default path
        pass
    ignore = qn.build_ignore(_Cfg())
    assert "re:mtp\\..*" in ignore, \
        "the MTP draft head must stay BF16 (vLLM's mtp path serves it unquantized)"


def test_w4a4_calibration_hard_fails_on_template_exception():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "train.jsonl")
        with open(path, "w") as fh:
            fh.write(json.dumps({"messages": [{"role": "user", "content": "x"}]})
                     + "\n")
        texts = qn.calib_texts(_OkTokenizer(), path=path, max_n=8)
        assert texts and texts[0].startswith("rendered:")
        try:
            qn.calib_texts(_RejectingTokenizer(), path=path, max_n=8)
        except RuntimeError as exc:
            assert "chat template rejected" in str(exc)
        else:
            raise AssertionError("template rejection must abort calibration, "
                                 "not fall back to raw JSON")


def test_w4a4_calibration_renders_with_the_served_tools_block():
    # T4: serve sends body["tools"] on every request — the served format always
    # carries the tools block, so a calibration render without it calibrates on
    # bytes serve never produces. Stub-level: asserts the render-call arguments;
    # no transformers needed.
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "train.jsonl")
        with open(path, "w") as fh:
            fh.write(json.dumps({"messages": [{"role": "user", "content": "x"}]})
                     + "\n")
        tok = _OkTokenizer()
        texts = qn.calib_texts(tok, path=path, max_n=8)
        assert texts and tok.calls
        for kw in tok.calls:
            assert kw.get("tools"), \
                "calibration render must pass tools= (the served format, T4)"
        names = {t["function"]["name"] for t in tok.calls[0]["tools"]}
        assert {"hit", "use", "craft"} <= names, \
            f"tools must be the controls-1 dump, got {sorted(names)}"


if __name__ == "__main__":
    sys.exit(run_standalone(globals()))
