"""Repo-managed Clef vLLM wrapper with low-latency encoding, caching, and fast head.

Replaces the model-dir `clef_vllm.py` at runtime (mounted by `serve/clef.sh`).
Works with any Cloudflare Clef release (`Cloudflare/clef`, `Cloudflare/clef-flash`,
`Cloudflare/clef-omni` / NVFP4 / FP8 / BF16) that ships `joint_schema_model.py`,
`joint_head_config.json`, and `joint_head.safetensors`.

Key optimizations over the stock `clef_vllm.py`:
  1. Single encode per request: eliminates the duplicate `encode_record()` call in
     `systemone()` that previously re-ran tokenization and `Qwen2VLImageProcessor`.
  2. Zero-pixel media token counting: computes exact `<|image_pad|>` counts via
     `smart_resize` instead of running `Qwen2VLImageProcessor` on CPU before vLLM
     (which runs it again internally). Falls back to `encode_record` for videos or
     custom `media_kwargs`.
  3. Cross-step vision caching via `multi_modal_uuids`: passes stable image hashes
     to vLLM so `mm_processor_cache` and `EncoderCacheManager` reuse both CPU
     preprocessing and GPU vision embeddings for `past_frames` (t-2, t-1).
  4. Schema LRU cache: caches tokenized `SCHEMA FIELDS`, `span_matrix`, `type_ids`,
     and `lm_head` lexical embeddings/projections on GPU per unique schema.
  5. Fast batch-1 `JointSchemaHead`: eliminates `collate_records` H2D copies,
     `.sum().item()` GPU-CPU sync, duplicate `memory_norm` calls, and per-option
     Python loops (replaced by a single `span_matrix @ hidden` GEMM).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The engine runs in this process: no __main__ guard needed, no IPC per decision.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

_SCHEMA_CACHE_MAX = 64


def _import_joint_schema_model(model_path: Path):
    model_dir = str(model_path)
    if model_dir not in sys.path:
        sys.path.append(model_dir)
    import joint_schema_model as jsm  # noqa: E402

    return jsm


def _load_lm_head(path: Path, device: torch.device) -> torch.Tensor:
    """Load lm_head (or tied embed_tokens) from sharded or single-file safetensors."""
    candidate_keys = (
        "lm_head.weight",
        "thinker.lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "thinker.model.embed_tokens.weight",
    )
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        for key in candidate_keys:
            if key in weight_map:
                with safe_open(str(path / weight_map[key]), framework="pt", device=str(device)) as f:
                    return f.get_tensor(key).to(torch.bfloat16)
    single_path = path / "model.safetensors"
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device=str(device)) as f:
            keys = set(f.keys())
            for key in candidate_keys:
                if key in keys:
                    return f.get_tensor(key).to(torch.bfloat16)
    raise FileNotFoundError(f"Could not locate lm_head/embed_tokens weight in {path}")


def _smart_resize(
    height: int,
    width: int,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> tuple[int, int]:
    """Exact Qwen2VL/Qwen3VL smart_resize without touching image pixels."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"aspect ratio must be <= 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


@dataclass
class _CachedSchema:
    schema_ids: list[int]
    questions: tuple[Any, ...]  # tuple[EncodedQuestion, ...] with spans relative to schema_ids
    option_counts: tuple[int, ...]
    type_ids: torch.Tensor  # [num_q] long on device
    span_matrix: torch.Tensor  # [num_q + total_opts, len(schema_ids)] bf16 on device
    option_q_indices: torch.Tensor  # [total_opts] long on device
    projected_lexical: torch.Tensor  # [total_opts, width] bf16 on device
    normalized_lexical: tuple[torch.Tensor, ...]  # per-question [n_opts, hidden_size] bf16 on device


@dataclass
class _FastEncoded:
    total_len: int
    prompt_token_ids: list[int]
    schema_offset: int
    schema: _CachedSchema
    # Set only on fallback path (videos / custom media_kwargs)
    fallback_record: Any | None = None


class ClefVLLM:
    def __init__(
        self,
        path: str | Path,
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.4,
        max_images: int = 1,
        max_videos: int = 0,
        **llm_kwargs: Any,
    ) -> None:
        from transformers import AutoProcessor
        from vllm import LLM
        from vllm.config import PoolerConfig

        path = Path(path)
        self.jsm = _import_joint_schema_model(path)
        self.processor = AutoProcessor.from_pretrained(path)
        self.tokenizer = self.processor.tokenizer
        self.media_pads = {
            self.tokenizer.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|video_pad|>")
        }
        self._vision_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self._image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self._vision_end_id = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self._newline_ids = self.tokenizer("\n", add_special_tokens=False).input_ids
        self._prefix_ids = self.tokenizer(
            f"<|im_start|>system\n{self.jsm.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n",
            add_special_tokens=False,
        ).input_ids
        self._suffix_ids = self.tokenizer(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
            add_special_tokens=False,
        ).input_ids

        # Detect Qwen2VL/Qwen3VL image processor geometry for zero-pixel pad counting.
        self._img_geometry: tuple[int, int, int] | None = None
        ip = getattr(self.processor, "image_processor", None)
        if ip is not None and hasattr(ip, "patch_size") and hasattr(ip, "merge_size") and hasattr(ip, "size"):
            size = ip.size
            shortest = size.get("shortest_edge") if isinstance(size, dict) else getattr(size, "shortest_edge", None)
            longest = size.get("longest_edge") if isinstance(size, dict) else getattr(size, "longest_edge", None)
            if shortest and longest:
                self._img_geometry = (int(ip.patch_size) * int(ip.merge_size), int(shortest), int(longest))
        self._image_pad_count_cache: dict[tuple[int, int], int] = {}

        # Default mm_processor_cache_gb to 0.5 GiB (vLLM defaults to 4 GiB, wasteful on unified memory).
        llm_kwargs.setdefault("mm_processor_cache_gb", float(os.environ.get("CLEF_MM_CACHE_GB", 0.5)))

        # vLLM >=0.34 auto-promotes Qwen3_5 checkpoints containing joint_head_config.json to
        # ClefFlashForJointSchema (which only supports token_classify, not raw token_embed).
        # Keep Qwen3_5ForConditionalGeneration so our fast in-process JointSchemaHead works
        # identically across both vLLM 0.23.x and >=0.34.x.
        try:
            import vllm.transformers_utils.model_arch_config_convertor as _macc

            if hasattr(_macc, "Qwen3_5ModelArchConfigConvertor"):
                _macc.Qwen3_5ModelArchConfigConvertor.__init__ = (
                    lambda _self, hf_config, hf_text_config, revision=None:
                    _macc.ModelArchConfigConvertorBase.__init__(_self, hf_config, hf_text_config, revision)
                )
        except Exception:
            pass

        self.llm = LLM(
            model=str(path),
            runner="pooling",
            pooler_config=PoolerConfig(task="token_embed", tok_pooling_type="ALL", use_activation=False),
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": max_images, "video": max_videos},
            enable_prefix_caching=False,
            **llm_kwargs,
        )
        self.device = torch.device("cuda")
        head = self.jsm.JointSchemaHead(**json.loads((path / "joint_head_config.json").read_text()))
        head.load_state_dict(load_file(path / "joint_head.safetensors"), strict=True)
        self.head = head.to(self.device, torch.bfloat16).eval()
        self.lm_head = _load_lm_head(path, self.device)

        # Precompute scalar head gates/scales (eval-only).
        with torch.inference_mode():
            self._prior_scale = self.head.prior_logit_scale.clamp(max=math.log(100.0)).exp().detach()
            self._joint_scale = self.head.joint_logit_scale.clamp(max=math.log(100.0)).exp().detach()
            self._residual_gate = torch.sigmoid(self.head.residual_gate).detach()

        self._schema_cache: OrderedDict[str, _CachedSchema] = OrderedDict()

    def _get_image_pad_count(self, width: int, height: int) -> int:
        key = (width, height)
        cached = self._image_pad_count_cache.get(key)
        if cached is not None:
            return cached
        assert self._img_geometry is not None
        factor, min_pixels, max_pixels = self._img_geometry
        rh, rw = _smart_resize(height, width, factor, min_pixels, max_pixels)
        n_pads = (rh // factor) * (rw // factor)
        self._image_pad_count_cache[key] = n_pads
        return n_pads

    def _get_cached_schema(self, questions_dict: dict[str, Any]) -> _CachedSchema:
        cache_key = json.dumps(questions_dict, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        cached = self._schema_cache.get(cache_key)
        if cached is not None:
            self._schema_cache.move_to_end(cache_key)
            return cached

        tok = self.tokenizer
        jsm = self.jsm
        schema_ids: list[int] = tok("\n\nSCHEMA FIELDS:\n", add_special_tokens=False).input_ids
        questions: list[Any] = []
        option_counts: list[int] = []

        for q_idx, (question_id, question) in enumerate(questions_dict.items()):
            schema_ids.extend(
                tok(
                    f"\nFIELD {q_idx + 1}\nID: {question_id}\nTYPE: {question['type']}\nINSTRUCTION: ",
                    add_special_tokens=False,
                ).input_ids
            )
            q_start = len(schema_ids)
            instructions = question.get("instructions")
            if instructions is None or instructions == "":
                instructions = str(question_id)
            schema_ids.extend(tok(jsm.render(instructions), add_special_tokens=False).input_ids)
            q_end = len(schema_ids)
            schema_ids.extend(tok("\nALLOWED OPTIONS:\n", add_special_tokens=False).input_ids)

            opt_spans: list[tuple[int, int]] = []
            opt_ids: list[str] = []
            for o_idx, (option_id, description) in enumerate(jsm.question_options(question)):
                schema_ids.extend(tok(f"OPTION {o_idx + 1}: ", add_special_tokens=False).input_ids)
                o_start = len(schema_ids)
                semantics: dict[str, Any] = {"option_id": option_id}
                if description is not None:
                    semantics["description"] = description
                schema_ids.extend(tok(jsm.render(semantics), add_special_tokens=False).input_ids)
                opt_spans.append((o_start, len(schema_ids)))
                opt_ids.append(option_id)
                schema_ids.extend(tok("\n", add_special_tokens=False).input_ids)
            schema_ids.extend(tok("END FIELD\n", add_special_tokens=False).input_ids)

            questions.append(
                jsm.EncodedQuestion(
                    question_id=str(question_id),
                    question_type=jsm.QUESTION_TYPES[str(question["type"])],
                    question_span=(q_start, q_end),
                    option_spans=tuple(opt_spans),
                    option_ids=tuple(opt_ids),
                )
            )
            option_counts.append(len(opt_spans))

        num_q = len(questions)
        total_opts = sum(option_counts)
        schema_len = len(schema_ids)

        # Build span averaging matrix [num_q + total_opts, schema_len] on CPU then move once.
        span_mat = torch.zeros((num_q + total_opts, schema_len), dtype=torch.bfloat16)
        opt_q_idx: list[int] = []
        row = num_q
        for qi, q in enumerate(questions):
            qs, qe = q.question_span
            span_mat[qi, qs:qe] = 1.0 / (qe - qs)
            for os_, oe in q.option_spans:
                span_mat[row, os_:oe] = 1.0 / (oe - os_)
                opt_q_idx.append(qi)
                row += 1

        # Precompute lexical option embeddings, projections, and normalized anchors on GPU.
        with torch.inference_mode():
            schema_ids_gpu = torch.tensor(schema_ids, dtype=torch.long, device=self.device)
            lexical_per_q: list[torch.Tensor] = []
            norm_lexical_per_q: list[torch.Tensor] = []
            for q in questions:
                lex_vecs = [
                    self.lm_head[schema_ids_gpu[os_:oe]].mean(dim=0)
                    for os_, oe in q.option_spans
                ]
                lex = torch.stack(lex_vecs, dim=0)
                lexical_per_q.append(lex)
                norm_lexical_per_q.append(F.normalize(lex, dim=-1))
            projected_lexical = self.head.option_lexical_projection(torch.cat(lexical_per_q, dim=0))

        entry = _CachedSchema(
            schema_ids=schema_ids,
            questions=tuple(questions),
            option_counts=tuple(option_counts),
            type_ids=torch.tensor([q.question_type for q in questions], dtype=torch.long, device=self.device),
            span_matrix=span_mat.to(self.device),
            option_q_indices=torch.tensor(opt_q_idx, dtype=torch.long, device=self.device),
            projected_lexical=projected_lexical,
            normalized_lexical=tuple(norm_lexical_per_q),
        )
        self._schema_cache[cache_key] = entry
        if len(self._schema_cache) > _SCHEMA_CACHE_MAX:
            self._schema_cache.popitem(last=False)
        return entry

    def _encode_fast(self, record: dict[str, Any], max_length: int) -> _FastEncoded:
        images = record.get("images") or []
        videos = record.get("videos") or []
        media_kwargs = record.get("media_kwargs")

        # Fallback for videos, custom media_kwargs, or unknown image processor geometry.
        if videos or media_kwargs or (images and self._img_geometry is None):
            enc = self.jsm.encode_record(self.tokenizer, record, max_length=max_length, processor=self.processor)
            # Collapse media pad runs for vLLM prompt_token_ids.
            ids: list[int] = []
            for i, token in enumerate(enc.input_ids):
                if token in self.media_pads and i and enc.input_ids[i - 1] == token:
                    continue
                ids.append(token)
            return _FastEncoded(
                total_len=len(enc.input_ids),
                prompt_token_ids=ids,
                schema_offset=0,
                schema=self._get_cached_schema(record["questions"]),
                fallback_record=enc,
            )

        schema = self._get_cached_schema(record["questions"])
        n_imgs = len(images)
        if n_imgs:
            expanded_media_len = sum(self._get_image_pad_count(img.width, img.height) + 2 for img in images) + len(
                self._newline_ids
            )
            collapsed_media_ids = (
                [self._vision_start_id, self._image_pad_id, self._vision_end_id] * n_imgs + self._newline_ids
            )
        else:
            expanded_media_len = 0
            collapsed_media_ids = []

        prefix_expanded_len = len(self._prefix_ids) + expanded_media_len
        fixed_length = prefix_expanded_len + len(schema.schema_ids) + len(self._suffix_ids)
        if fixed_length > max_length:
            raise ValueError(f"schema requires {fixed_length} tokens before state; maximum is {max_length}")

        state_ids = self.tokenizer(self.jsm.render(record["state"]), add_special_tokens=False).input_ids
        state_ids = state_ids[: max_length - fixed_length]
        schema_offset = prefix_expanded_len + len(state_ids)
        total_len = schema_offset + len(schema.schema_ids) + len(self._suffix_ids)
        prompt_token_ids = self._prefix_ids + collapsed_media_ids + state_ids + schema.schema_ids + self._suffix_ids
        if not prompt_token_ids or not schema.questions:
            raise ValueError("record produced no model input or questions")

        return _FastEncoded(
            total_len=total_len,
            prompt_token_ids=prompt_token_ids,
            schema_offset=schema_offset,
            schema=schema,
            fallback_record=None,
        )

    def _build_prompt(self, record: dict[str, Any], enc: _FastEncoded) -> dict[str, Any]:
        prompt: dict[str, Any] = {"prompt_token_ids": enc.prompt_token_ids}
        media: dict[str, Any] = {}
        uuids: dict[str, Any] = {}
        images = record.get("images")
        if images:
            media["image"] = images if len(images) > 1 else images[0]
            img_uuids = record.get("_image_uuids")
            if img_uuids and len(img_uuids) == len(images):
                uuids["image"] = img_uuids if len(img_uuids) > 1 else img_uuids[0]
        videos = record.get("videos")
        if videos:
            media["video"] = videos if len(videos) > 1 else videos[0]
        if media:
            prompt["multi_modal_data"] = media
        if uuids:
            prompt["multi_modal_uuids"] = uuids
        return prompt

    def _fast_head_forward(self, hidden: torch.Tensor, enc: _FastEncoded) -> list[torch.Tensor]:
        """Fast batch-1 JointSchemaHead forward with cached schema & zero GPU-CPU syncs."""
        head = self.head
        schema = enc.schema
        num_q = len(schema.questions)
        schema_len = len(schema.schema_ids)

        seq_hidden = head.hidden_norm(hidden)  # [seq_len, hidden_size]
        memory = head.memory_projection(seq_hidden).unsqueeze(0)  # [1, seq_len, width]
        global_vector = seq_hidden[-1]  # [hidden_size]

        # Single GEMM computes all question & option span means.
        schema_hidden = seq_hidden[enc.schema_offset : enc.schema_offset + schema_len]
        span_means = torch.matmul(schema.span_matrix, schema_hidden)
        question_vectors = span_means[:num_q]  # [num_q, hidden_size]
        option_contexts = span_means[num_q:]  # [total_opts, hidden_size]

        q_for_opts = head.option_question_projection(question_vectors)[schema.option_q_indices]
        routed_options = (
            head.option_context_projection(option_contexts)
            + schema.projected_lexical
            + q_for_opts
        ).unsqueeze(0)  # [1, total_opts, width]

        for layer in head.evidence_layers:
            normed_mem = layer.memory_norm(memory)
            routed, _ = layer.attention(
                layer.query_norm(routed_options),
                normed_mem,
                normed_mem,
                need_weights=False,
            )
            routed_options = routed_options + routed
            routed_options = routed_options + layer.feedforward(layer.feedforward_norm(routed_options))
        routed_options = routed_options[0]  # [total_opts, width]

        base_fields = head.question_projection(question_vectors)  # [num_q, width]
        if num_q == 1:
            split_options = (routed_options,)
        else:
            split_options = torch.split(routed_options, schema.option_counts, dim=0)

        inv_sqrt_w = 1.0 / math.sqrt(routed_options.shape[-1])
        option_summaries = []
        for field, opts in zip(base_fields, split_options):
            weights = torch.softmax(torch.matmul(opts, field) * inv_sqrt_w, dim=0)
            option_summaries.append(torch.matmul(weights, opts))

        fields = (
            base_fields
            + head.option_summary_norm(torch.stack(option_summaries, dim=0))
            + head.global_projection(global_vector).unsqueeze(0)
            + head.type_embedding(schema.type_ids)
        ).unsqueeze(0)  # [1, num_q, width]

        for layer in head.layers:
            fields = layer(fields, memory)
        fields = head.field_norm(fields[0])  # [num_q, width]

        # Vectorized joint score across all options.
        all_options_norm = head.option_norm(routed_options)
        repeated_fields = fields[schema.option_q_indices]
        cosine = F.cosine_similarity(repeated_fields, all_options_norm, dim=-1)
        features = torch.cat(
            (
                repeated_fields,
                all_options_norm,
                repeated_fields * all_options_norm,
                torch.abs(repeated_fields - all_options_norm),
            ),
            dim=-1,
        )
        residual = head.residual_scorer(features).squeeze(-1)
        joint_all = self._joint_scale * cosine + residual
        if num_q == 1:
            split_joint = (joint_all,)
        else:
            split_joint = torch.split(joint_all, schema.option_counts, dim=0)

        anchors = F.normalize(question_vectors + global_vector.unsqueeze(0), dim=-1)
        record_logits: list[torch.Tensor] = []
        for qi, (lex_norm, joint) in enumerate(zip(schema.normalized_lexical, split_joint)):
            prior = self._prior_scale * torch.matmul(lex_norm, anchors[qi])
            record_logits.append(prior + self._residual_gate * joint)
        return record_logits

    @torch.inference_mode()
    def _run_records(
        self,
        records: list[dict[str, Any]],
        max_length: int = 16384,
        collect_timing: bool = False,
    ) -> tuple[list[dict[str, dict[str, float]]], list[int], dict[str, float] | None]:
        t0 = time.perf_counter() if collect_timing else 0.0
        encoded = [self._encode_fast(r, max_length=max_length) for r in records]
        prompts = [self._build_prompt(r, e) for r, e in zip(records, encoded)]
        t1 = time.perf_counter() if collect_timing else 0.0

        outputs = self.llm.encode(prompts, pooling_task="token_embed", use_tqdm=False)
        t2 = time.perf_counter() if collect_timing else 0.0

        results: list[dict[str, dict[str, float]]] = []
        lengths: list[int] = []
        for enc, out in zip(encoded, outputs):
            hidden = out.outputs.data.to(self.device, torch.bfloat16, non_blocking=True)
            if hidden.shape[0] != enc.total_len:
                raise RuntimeError(f"vLLM returned {hidden.shape[0]} positions for {enc.total_len} input tokens")
            if enc.fallback_record is not None:
                batch = self.jsm.collate_records([enc.fallback_record], self.tokenizer.pad_token_id, self.device)
                logits = self.head(
                    hidden.unsqueeze(0),
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["records"],
                    self.lm_head,
                )[0]
                questions = enc.fallback_record.questions
            else:
                logits = self._fast_head_forward(hidden, enc)
                questions = enc.schema.questions

            # Compute softmax on GPU, single CPU transfer per question (tiny: ~30 floats).
            probs_cpu = [l.float().softmax(-1).cpu().tolist() for l in logits]
            results.append(
                {q.question_id: dict(zip(q.option_ids, p)) for q, p in zip(questions, probs_cpu)}
            )
            lengths.append(enc.total_len)

        timing = None
        if collect_timing:
            t3 = time.perf_counter()
            timing = {
                "encode_ms": round((t1 - t0) * 1000, 2),
                "vllm_ms": round((t2 - t1) * 1000, 2),
                "head_ms": round((t3 - t2) * 1000, 2),
            }
        return results, lengths, timing

    @torch.inference_mode()
    def probabilities(
        self, records: list[dict[str, Any]], max_length: int = 16384
    ) -> list[dict[str, dict[str, float]]]:
        """Per record, per question: {option_id: probability}. Records are batched through vLLM."""
        results, _, _ = self._run_records(records, max_length=max_length)
        return results

    def systemone(
        self,
        request: dict[str, Any],
        max_length: int = 16384,
        collect_timing: bool = False,
    ) -> dict[str, Any]:
        """Same request/response body as joint_schema_model.systemone (Jev/SystemOne /v1/systemone)."""
        questions = request.get("questions")
        if not isinstance(request.get("model"), str) or "state" not in request:
            raise ValueError("model and state are required")
        if not isinstance(questions, dict) or not questions:
            raise ValueError("at least one question is required")
        for question_id, question in questions.items():
            if question.get("type") not in self.jsm.QUESTION_TYPES:
                raise ValueError(f"{question_id}: type must be noul, choice, or score")
            if question["type"] != "noul" and not question.get("criteria"):
                raise ValueError(f"{question_id}: criteria must not be empty")
        probs_list, lengths, timing = self._run_records(
            [request], max_length=max_length, collect_timing=collect_timing
        )
        probs = probs_list[0]
        resp: dict[str, Any] = {
            "model": request["model"],
            "answers": {qid: self.jsm.systemone_answer(questions[qid], p) for qid, p in probs.items()},
            "usage": {"input_tokens": lengths[0], "output_tokens": 0},
        }
        if timing is not None:
            resp["timing_ms"] = timing
        return resp
