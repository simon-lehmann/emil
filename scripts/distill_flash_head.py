#!/usr/bin/env python3
"""Distill Clef 27B's logged probabilities into Clef-flash-NVFP4's JointSchemaHead.

Three stages:
  1. prepare  (CPU, host)        Sample diverse leak-free episode steps (1-frame text_hud)
                                 plus goal-swapped steering preservation pairs (train & val),
                                 strictly holding out every episode/frame in eval/frames/.
  2. extract  (GPU, vLLM image)  Extract Clef-flash-NVFP4 backbone hidden states & stock
                                 head probs for the manifest.
  3. train / sweep (GPU)         Train JointSchemaHead with:
                                   - KL(27B || flash) on episode steps
                                   - explicit mechanical no-op suppression penalty
                                   - KL(stock_flash || flash) on goal-swapped steering pairs
                                   - L2 weight anchor to init head
                                 Evaluate both val_ep (KL, top1_wrong, mass_wrong) and
                                 leak-free val_steer (lift, hit, shift) every epoch, then
                                 hardlink a ready-to-serve model dir.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = Path.home() / ".cache" / "clef_flash_distill_v2"
DEFAULT_V1_HIDDEN = Path.home() / ".cache" / "clef_flash_distill" / "hidden"
DEFAULT_MODEL = Path.home() / "models" / "clef-flash-NVFP4"
DEFAULT_OUT_MODEL = Path.home() / "models" / "clef-flash-NVFP4-distilled"

# Fixed val episodes matching v1 so v1's extracted 3-frame hidden states can be
# combined with v2's 1-frame + steering hidden states with ZERO episode leakage.
DEFAULT_VAL_EPISODES = {
    "ep-1790983508-EmilC",
    "ep-1791010921-EmilC",
    "ep-1796656513-EmilN",
}

THOUGHTS_BLOCK = re.compile(r"Your thoughts \(newest last\):\n(?:- .*\n)*")
GOAL_LINE = re.compile(r"^Your goal \(set [^)]*\): .*\n", re.M)

# Diverse synthetic goals for steering preservation during TRAINING.
# Intentionally phrased completely differently from eval/clef_steer.py PROBES.
STEER_TRAIN_GOALS: list[tuple[str, str | None, list[str]]] = [
    ("none", None, []),
    ("mine_fwd", "Mine whatever block is directly ahead.", ["attack"]),
    ("face_opp", "Spin 180 degrees to check what is behind.", ["turn_around", "turn_left_90", "turn_right_90"]),
    ("turn_l", "Rotate to the left to scan that side.", ["turn_left_45", "turn_left_90"]),
    ("turn_r", "Pivot to the right and inspect that direction.", ["turn_right_45", "turn_right_90"]),
    ("gaze_down", "Tilt your view downward to inspect the floor.", ["look_down_15", "look_down_45"]),
    ("gaze_up", "Raise your camera to see what is overhead.", ["look_up_15", "look_up_45"]),
    ("pause", "Hold position and do nothing for a second.", ["wait"]),
    ("send_msg", "Send a quick message in chat to the others.", ["chat"]),
    ("move_fwd", "Head forward toward the area in front.", ["forward", "jump_forward"]),
    ("step_back", "Step backward to create some distance.", ["back"]),
    ("hop_up", "Hop upward in place.", ["jump", "jump_forward", "pillar_up"]),
    ("pick_slot", "Equip another slot from your toolbar.", [f"hotbar_{i}" for i in range(1, 10)]),
]

# Leak-free validation steering probes (disjoint wording from BOTH train AND eval/clef_steer.py).
STEER_VAL_GOALS: list[tuple[str, str | None, list[str]]] = [
    ("none", None, []),
    ("v_break", "Hit the block directly ahead of your crosshair.", ["attack"]),
    ("v_turn", "Check behind yourself by turning completely around.", ["turn_around", "turn_left_90", "turn_right_90"]),
    ("v_down", "Inspect the terrain directly below.", ["look_down_15", "look_down_45"]),
    ("v_up", "Glance upward toward the ceiling or clouds.", ["look_up_15", "look_up_45"]),
    ("v_wait", "Pause briefly without moving.", ["wait"]),
    ("v_chat", "Type a greeting to nearby players.", ["chat"]),
    ("v_fwd", "Advance straight forward.", ["forward", "jump_forward"]),
    ("v_back", "Move in reverse away from the obstacle.", ["back"]),
    ("v_jump", "Leap into the air.", ["jump", "jump_forward", "pillar_up"]),
    ("v_hotbar", "Switch to a different toolbar slot.", [f"hotbar_{i}" for i in range(1, 10)]),
]


def _with_goal(state: str, text: str | None, age: str = "2s ago") -> str:
    base = GOAL_LINE.sub("", THOUGHTS_BLOCK.sub("", state))
    if text is None:
        return base
    block = f"Your goal (set {age}): {text}\n"
    for anchor in ("Chat:\n", "What happened:\n", "Your last controls"):
        i = base.find(anchor)
        if i >= 0:
            return base[:i] + block + base[i:]
    first, _, rest = base.partition("\n")
    return f"{first}\n{block}{rest}"


def _load_eval_holdout(eval_frames_dir: Path) -> tuple[set[str], set[str]]:
    """Return (held_out_case_ids, held_out_episodes) from eval/frames/."""
    ids: set[str] = set()
    episodes: set[str] = set()
    for p in sorted(eval_frames_dir.glob("*/case.json")):
        d = json.loads(p.read_text())
        ids.add(d["id"])
        if d.get("episode"):
            episodes.add(d["episode"])
    return ids, episodes


def cmd_prepare(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "eval"))
    from clef_common import facts, noop_controls  # noqa: PLC0415

    eval_ids, eval_episodes = _load_eval_holdout(REPO / "eval" / "frames")
    print(f"[prepare] holding out {len(eval_ids)} eval IDs across {len(eval_episodes)} episodes: {sorted(eval_episodes)}")

    episodes_dir = Path(args.episodes)
    rng = random.Random(args.seed)
    val_eps = set(DEFAULT_VAL_EPISODES)

    # Pool text_hud steps by (part, noop_sig) for stratified 1-frame sampling
    pools: dict[str, dict[str, list[dict]]] = {"train": {}, "val": {}}

    for ep in sorted(episodes_dir.glob("ep-*.jsonl")):
        if ep.stem in eval_episodes:
            continue
        fdir = ep.parent / (ep.stem + ".frames")
        if not fdir.is_dir():
            continue
        part = "val" if ep.stem in val_eps else "train"
        menu = None
        for line in ep.open(errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "clef_menu":
                menu = r
                continue
            if r.get("kind") != "clef" or not menu or r.get("screen"):
                continue
            probs = r.get("probs")
            if not probs or not isinstance(probs, dict):
                continue
            step = r.get("step")
            case_id = f"{ep.stem.removeprefix('ep-')}-{step:06d}"
            if case_id in eval_ids:
                continue
            fn = r.get("frame")
            if not fn:
                continue
            frame_path = fdir / f"{fn}.png"
            if not frame_path.is_file():
                continue
            criteria = {k: v for k, v in menu["criteria"].items() if k in probs}
            if len(criteria) < 2:
                continue
            st = r.get("state", "")
            if "Crosshair:" not in st:
                # v1 hidden cache already covers 3-frame img_hud; v2 focuses on 1-frame text_hud + steering
                continue
            noops_map = noop_controls(facts(r), criteria)
            noops = sorted(noops_map.keys())
            sig = ",".join(noops) if noops else "none"
            t_sum = sum(float(probs[k]) for k in criteria)
            if t_sum <= 0:
                continue
            teacher = {k: float(probs[k]) / t_sum for k in criteria}
            rec = {
                "kind": "episode",
                "part": part,
                "episode": ep.stem,
                "step": step,
                "id": case_id,
                "hud_type": "text_hud",
                "noops": noops,
                "state": st,
                "instructions": menu["instructions"],
                "criteria": criteria,
                "frames": [str(frame_path.resolve())],
                "teacher": teacher,
            }
            pools[part].setdefault(sig, []).append(rec)

    def sample_pool(pool: dict[str, list[dict]], target_n: int) -> list[dict]:
        for items in pool.values():
            rng.shuffle(items)
        selected: list[dict] = []
        keys = sorted(pool.keys())
        while len(selected) < target_n and any(pool[k] for k in keys):
            for k in keys:
                if len(selected) >= target_n:
                    break
                if pool[k]:
                    selected.append(pool[k].pop())
        return selected

    sel_train = sample_pool(pools["train"], args.n_text_train)
    sel_val = sample_pool(pools["val"], args.n_text_val)

    # Build goal-swapped steering preservation records from diverse non-eval frames
    steer_train_bases = list(sel_train)
    rng.shuffle(steer_train_bases)
    steer_train_bases = steer_train_bases[: args.n_steer_train_frames]

    steer_train_recs: list[dict] = []
    for base in steer_train_bases:
        for probe_name, goal_text, match_ctrls in STEER_TRAIN_GOALS:
            steer_train_recs.append(
                {
                    "kind": "steer_train",
                    "part": "steer_train",
                    "episode": base["episode"],
                    "step": base["step"],
                    "id": base["id"],
                    "probe_name": probe_name,
                    "match_controls": match_ctrls,
                    "hud_type": base["hud_type"],
                    "noops": base["noops"],
                    "state": _with_goal(base["state"], goal_text),
                    "instructions": base["instructions"],
                    "criteria": base["criteria"],
                    "frames": base["frames"],
                    "teacher": base["teacher"],  # unused for steer_train; stock_flash is teacher
                }
            )

    steer_val_bases = list(sel_val)
    rng.shuffle(steer_val_bases)
    steer_val_bases = steer_val_bases[: args.n_steer_val_frames]

    steer_val_recs: list[dict] = []
    for base in steer_val_bases:
        for probe_name, goal_text, match_ctrls in STEER_VAL_GOALS:
            steer_val_recs.append(
                {
                    "kind": "steer_val",
                    "part": "steer_val",
                    "episode": base["episode"],
                    "step": base["step"],
                    "id": base["id"],
                    "probe_name": probe_name,
                    "match_controls": match_ctrls,
                    "hud_type": base["hud_type"],
                    "noops": base["noops"],
                    "state": _with_goal(base["state"], goal_text),
                    "instructions": base["instructions"],
                    "criteria": base["criteria"],
                    "frames": base["frames"],
                    "teacher": base["teacher"],
                }
            )

    all_sel = sel_train + sel_val + steer_train_recs + steer_val_recs
    # Strict leak-free assertion
    for rec in all_sel:
        assert rec["id"] not in eval_ids, f"LEAK id: {rec['id']}"
        assert rec["episode"] not in eval_episodes, f"LEAK episode: {rec['episode']}"

    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.jsonl"
    with manifest_path.open("w") as f:
        for rec in all_sel:
            f.write(json.dumps(rec) + "\n")

    by_kind = Counter(r["part"] for r in all_sel)
    noop_hits = Counter(n for r in sel_train for n in (r["noops"] or ["(none)"]))
    print(f"[prepare] wrote {len(all_sel)} records -> {manifest_path}")
    print(f"[prepare] counts by part: {dict(sorted(by_kind.items()))}")
    print(f"[prepare] train episode noop coverage: {noop_hits.most_common(10)}")


def _record_pt_name(r: dict) -> str:
    if r["kind"] == "episode":
        return f"{r['part']}-1f-{r['episode']}-{r['step']:06d}.pt"
    return f"{r['part']}-{r['episode']}-{r['step']:06d}-{r['probe_name']}.pt"


def cmd_extract(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    model_dir = Path(args.model)
    cache_dir = Path(args.cache)
    hidden_dir = cache_dir / "hidden"
    hidden_dir.mkdir(parents=True, exist_ok=True)

    os.environ["CLEF_MODEL_PATH"] = str(model_dir)
    sys.path.insert(0, str(model_dir))
    sys.path.insert(0, str(REPO / "serve"))
    from clef_vllm import ClefVLLM  # noqa: PLC0415

    manifest = [json.loads(line) for line in (cache_dir / "manifest.jsonl").open() if line.strip()]
    todo = []
    for r in manifest:
        out_path = hidden_dir / _record_pt_name(r)
        if not out_path.exists():
            todo.append((r, out_path))
    print(f"[extract] total={len(manifest)} remaining={len(todo)} batch={args.batch_size}", flush=True)
    if not todo:
        print("[extract] all hidden states already extracted!", flush=True)
        return

    clef = ClefVLLM(
        model_dir,
        max_model_len=args.max_len,
        gpu_memory_utilization=args.util,
        kv_cache_memory_bytes=args.kv_bytes,
        max_num_seqs=args.batch_size,
        max_images=3,
    )

    t0 = time.time()
    done = 0
    for start in range(0, len(todo), args.batch_size):
        chunk = todo[start : start + args.batch_size]
        recs = []
        encs = []
        valid = []
        for r, out_path in chunk:
            try:
                images = [Image.open(fp).convert("RGB") for fp in r["frames"]]
                req = {
                    "model": "clef-flash",
                    "state": r["state"],
                    "images": images,
                    "questions": {
                        "pick": {
                            "type": "choice",
                            "instructions": r["instructions"],
                            "criteria": r["criteria"],
                        }
                    },
                }
                enc = clef._encode_fast(req, max_length=args.max_len)
                recs.append(req)
                encs.append(enc)
                valid.append((r, out_path))
            except Exception as exc:  # noqa: BLE001
                print(f"[extract] skip encode {r['id']}: {exc!r}", flush=True)

        if not valid:
            continue

        try:
            with torch.inference_mode():
                prompts = [clef._build_prompt(req, enc) for req, enc in zip(recs, encs)]
                outputs = clef.llm.encode(prompts, pooling_task="token_embed", use_tqdm=False)
                for (r, out_path), enc, out in zip(valid, encs, outputs):
                    hidden = out.outputs.data.to(clef.device, torch.bfloat16, non_blocking=True)
                    if hidden.shape[0] != enc.total_len:
                        raise RuntimeError(f"vLLM returned {hidden.shape[0]} vs {enc.total_len}")
                    logits = clef._fast_head_forward(hidden, enc)[0]
                    stock_p = logits.float().softmax(-1).cpu()
                    qs = enc.schema.questions[0]
                    opt_ids = list(qs.option_ids)
                    off = enc.schema_offset
                    q_span = (qs.question_span[0] + off, qs.question_span[1] + off)
                    opt_spans = tuple((s + off, e + off) for s, e in qs.option_spans)
                    full_ids = torch.zeros(enc.total_len, dtype=torch.long)
                    full_ids[off : off + len(enc.schema.schema_ids)] = torch.tensor(enc.schema.schema_ids, dtype=torch.long)
                    teacher_p = torch.tensor([r["teacher"][o] for o in opt_ids], dtype=torch.float32)
                    torch.save(
                        {
                            "kind": r.get("kind", "episode"),
                            "part": r["part"],
                            "episode": r["episode"],
                            "step": r["step"],
                            "id": r["id"],
                            "probe_name": r.get("probe_name"),
                            "match_controls": r.get("match_controls", []),
                            "hud_type": r["hud_type"],
                            "noops": r["noops"],
                            "option_ids": opt_ids,
                            "question_span": q_span,
                            "option_spans": opt_spans,
                            "input_ids": full_ids,
                            "hidden": hidden.cpu(),
                            "teacher": teacher_p,
                            "stock": stock_p,
                        },
                        out_path,
                    )
                    done += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[extract] batch err at {start}: {exc!r}", flush=True)
            continue

        if done % 64 < args.batch_size or start + args.batch_size >= len(todo):
            rate = (time.time() - t0) / max(done, 1)
            eta = rate * (len(todo) - done)
            print(f"[extract] {done}/{len(todo)} ({rate:.2f}s/step, eta {eta/60:.1f}m)", flush=True)
    print(f"[extract] DONE {done} steps in {(time.time() - t0)/60:.1f}m", flush=True)


def _hardlink_distilled_model(src_model: Path, dst_model: Path, new_head: Path) -> None:
    dst_model.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_model.iterdir()):
        if item.name.startswith("."):
            continue
        dst = dst_model / item.name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if item.name == "joint_head.safetensors":
            shutil.copy2(new_head, dst)
        elif item.is_file():
            try:
                os.link(item, dst)
            except OSError:
                shutil.copy2(item, dst)
    print(f"[train] built distilled model dir -> {dst_model} (backbone hardlinked, new joint_head.safetensors)")


def _collect_datasets(cache_dir: Path, extra_hidden: list[Path]) -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    hidden_dirs = [cache_dir / "hidden", *extra_hidden]
    train_ep: list[Path] = []
    val_ep: list[Path] = []
    steer_train: list[Path] = []
    steer_val: list[Path] = []

    for hdir in hidden_dirs:
        if not hdir.is_dir():
            continue
        for p in sorted(hdir.glob("*.pt")):
            name = p.name
            if name.startswith("steer_train-"):
                steer_train.append(p)
            elif name.startswith("steer_val-"):
                steer_val.append(p)
            elif name.startswith("train-"):
                train_ep.append(p)
            elif name.startswith("val-"):
                val_ep.append(p)
    return train_ep, val_ep, steer_train, steer_val


def _load_pt_cache(paths: list[Path], preload: bool) -> dict[Path, dict]:
    import torch  # noqa: PLC0415

    if not preload:
        return {}
    t0 = time.time()
    cache: dict[Path, dict] = {}
    for p in paths:
        cache[p] = torch.load(p, map_location="cpu", weights_only=False)
    print(f"[cache] preloaded {len(cache)} .pt files into CPU RAM in {time.time() - t0:.1f}s", flush=True)
    return cache


def _run_training(
    *,
    model_dir: Path,
    lm_head,
    init_state: dict,
    train_ep: list[Path],
    val_ep: list[Path],
    steer_train: list[Path],
    steer_val: list[Path],
    pt_cache: dict[Path, dict],
    out_head_path: Path,
    epochs: int,
    lr: float,
    accum: int,
    anchor: float,
    w_noop: float,
    w_steer: float,
    seed: int,
    tag: str = "",
) -> dict:
    import torch  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    sys.path.insert(0, str(model_dir))
    from joint_schema_model import EncodedQuestion, EncodedRecord, JointSchemaHead  # noqa: PLC0415

    dev = torch.device("cuda")
    head = JointSchemaHead(**json.loads((model_dir / "joint_head_config.json").read_text()))
    head.load_state_dict(init_state, strict=True)
    head = head.to(dev, torch.float32)
    init_params = [p.detach().clone() for p in head.parameters()]

    def forward_one(path: Path):
        d = pt_cache[path] if path in pt_cache else torch.load(path, map_location="cpu", weights_only=False)
        ids = d["input_ids"].to(dev, non_blocking=True)
        rec = EncodedRecord(
            input_ids=tuple(d["input_ids"].tolist()),
            record_id=d["id"],
            questions=(
                EncodedQuestion(
                    question_id="pick",
                    question_type=1,
                    question_span=tuple(d["question_span"]),
                    option_spans=tuple(tuple(s) for s in d["option_spans"]),
                    option_ids=tuple(d["option_ids"]),
                ),
            ),
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = head(
                d["hidden"].to(dev, dtype=torch.bfloat16, non_blocking=True).unsqueeze(0),
                ids.unsqueeze(0),
                torch.ones_like(ids).unsqueeze(0),
                [rec],
                lm_head,
            )[0][0]
        return logits.float(), d

    def kl_div(t: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
        return (t * (t.clamp_min(1e-9).log() - logp)).sum()

    @torch.no_grad()
    def eval_episodes(paths: list[Path]) -> dict:
        head.eval()
        kl_sum = stock_kl_sum = 0.0
        agree = stock_agree = 0
        noop_n = noop_wrong = stock_noop_wrong = 0
        atk_wrong = 0
        mass_wrong_sum = stock_mass_wrong_sum = 0.0
        top_p_sum = 0.0
        for p in paths:
            logits, d = forward_one(p)
            t = d["teacher"].to(dev)
            st = d["stock"].to(dev)
            opt_ids = d["option_ids"]
            noops = set(d.get("noops") or [])
            logp = logits.log_softmax(-1)
            probs = logp.exp()
            kl_sum += kl_div(t, logp).item()
            stock_kl_sum += kl_div(t, st.clamp_min(1e-9).log()).item()
            t_top = int(t.argmax())
            h_top = int(logits.argmax())
            s_top = int(st.argmax())
            agree += int(h_top == t_top)
            stock_agree += int(s_top == t_top)
            top_p_sum += float(probs[h_top].item())
            if noops:
                noop_n += 1
                if opt_ids[h_top] in noops:
                    noop_wrong += 1
                    if opt_ids[h_top] == "attack":
                        atk_wrong += 1
                stock_noop_wrong += int(opt_ids[s_top] in noops)
                w_idx = [i for i, o in enumerate(opt_ids) if o in noops]
                mass_wrong_sum += float(probs[w_idx].sum().item())
                stock_mass_wrong_sum += float(st[w_idx].sum().item())
        n = max(len(paths), 1)
        m = max(noop_n, 1)
        return {
            "kl": round(kl_sum / n, 4),
            "stock_kl": round(stock_kl_sum / n, 4),
            "agree_27b": round(agree / n, 4),
            "top1_wrong": round(noop_wrong / m, 4),
            "atk_wrong": atk_wrong,
            "mass_wrong": round(mass_wrong_sum / m, 4),
            "avg_top_p": round(top_p_sum / n, 3),
        }

    @torch.no_grad()
    def eval_steer(paths: list[Path]) -> dict:
        if not paths:
            return {"lift": 0.0, "hit": 0.0, "shift": 0.0}
        head.eval()
        # Group by frame id
        by_frame: dict[str, dict[str, tuple[dict[str, float], list[str]]]] = {}
        for p in paths:
            logits, d = forward_one(p)
            probs = logits.softmax(-1).cpu().tolist()
            pmap = dict(zip(d["option_ids"], probs))
            by_frame.setdefault(d["id"], {})[d["probe_name"]] = (pmap, list(d.get("match_controls") or []))
        per_probe: dict[str, dict[str, list[float]]] = {}
        for fid, pdict in by_frame.items():
            if "none" not in pdict:
                continue
            base = pdict["none"][0]
            for pname, (pmap, match) in pdict.items():
                if pname == "none":
                    continue
                m = [c for c in match if c in base]
                if not m:
                    continue
                lift = sum(pmap[c] for c in m) - sum(base[c] for c in m)
                top = max(pmap, key=pmap.get)
                shift = 0.5 * sum(abs(pmap.get(k, 0.0) - base.get(k, 0.0)) for k in set(pmap) | set(base))
                bucket = per_probe.setdefault(pname, {"lift": [], "hit": [], "shift": []})
                bucket["lift"].append(lift)
                bucket["hit"].append(1.0 if top in m else 0.0)
                bucket["shift"].append(shift)
        if not per_probe:
            return {"lift": 0.0, "hit": 0.0, "shift": 0.0}
        return {
            "lift": round(statistics.mean(statistics.mean(b["lift"]) for b in per_probe.values()), 4),
            "hit": round(statistics.mean(statistics.mean(b["hit"]) for b in per_probe.values()), 4),
            "shift": round(statistics.mean(statistics.mean(b["shift"]) for b in per_probe.values()), 4),
        }

    # Combine episode + steer_train paths for each epoch
    train_items: list[tuple[str, Path]] = [("ep", p) for p in train_ep] + [("steer", p) for p in steer_train]
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    total_steps = epochs * math.ceil(len(train_items) / accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)

    v0_ep = eval_episodes(val_ep)
    v0_st = eval_steer(steer_val)
    print(f"[{tag}] epoch 0 val_ep={json.dumps(v0_ep)} val_steer={json.dumps(v0_st)}", flush=True)

    best_score = -1e9
    best_info: dict = {}
    rng = random.Random(seed)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        head.train()
        rng.shuffle(train_items)
        ep_kl_sum = st_kl_sum = noop_sum = 0.0
        ep_n = st_n = 0
        for i, (kind, p) in enumerate(train_items):
            logits, d = forward_one(p)
            logp = logits.log_softmax(-1)
            if kind == "ep":
                t = d["teacher"].to(dev)
                loss_kl = kl_div(t, logp)
                loss = loss_kl
                ep_kl_sum += loss_kl.item()
                ep_n += 1
                if w_noop > 0:
                    noops = set(d.get("noops") or [])
                    if noops:
                        opt_ids = d["option_ids"]
                        w_idx = [j for j, o in enumerate(opt_ids) if o in noops]
                        if w_idx:
                            probs = logp.exp()
                            mass_wrong = probs[w_idx].sum().clamp(max=1.0 - 1e-6)
                            loss_noop = -torch.log(1.0 - mass_wrong)
                            loss = loss + w_noop * loss_noop
                            noop_sum += loss_noop.item()
            else:
                st = d["stock"].to(dev)
                noops = set(d.get("noops") or [])
                w_idx = [j for j, o in enumerate(d["option_ids"]) if o in noops] if noops else []
                if w_idx:
                    # Mask provable mechanical no-ops out of stock_flash's steering target so
                    # the head learns to obey goals strongly EXCEPT on impossible no-ops.
                    st = st.clone()
                    st[w_idx] = 0.0
                    s = st.sum()
                    if s > 1e-6:
                        st = st / s
                    else:
                        st = d["stock"].to(dev)
                loss_st = kl_div(st, logp)
                loss = w_steer * loss_st
                st_kl_sum += loss_st.item()
                st_n += 1
                if w_noop > 0 and w_idx:
                    probs = logp.exp()
                    mass_wrong = probs[w_idx].sum().clamp(max=1.0 - 1e-6)
                    loss_noop = -torch.log(1.0 - mass_wrong)
                    loss = loss + w_noop * loss_noop
                    noop_sum += loss_noop.item()

            (loss / accum).backward()
            if (i + 1) % accum == 0 or (i + 1) == len(train_items):
                if anchor > 0:
                    l2 = sum((param - p0).pow(2).sum() for param, p0 in zip(head.parameters(), init_params))
                    (anchor * l2).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        v_ep = eval_episodes(val_ep)
        v_st = eval_steer(steer_val)
        # Composite selection score: prioritize low mass_wrong & top1_wrong AND high val_steer lift/hit
        score = (
            -4.0 * v_ep["top1_wrong"]
            - 15.0 * v_ep["mass_wrong"]
            - 0.5 * v_ep["kl"]
            + 2.0 * v_st["lift"]
            + 1.0 * v_st["hit"]
        )
        print(
            f"[{tag}] ep {epoch:2d} ({time.time()-t0:.0f}s) "
            f"tr_kl={ep_kl_sum/max(ep_n,1):.4f} tr_st={st_kl_sum/max(st_n,1):.4f} "
            f"val_ep(kl={v_ep['kl']:.4f} t1w={v_ep['top1_wrong']:.4f} mw={v_ep['mass_wrong']:.4f} atk={v_ep['atk_wrong']} p={v_ep['avg_top_p']:.3f}) "
            f"val_st(lift={v_st['lift']:+.3f} hit={v_st['hit']:.3f} sh={v_st['shift']:.3f}) score={score:+.3f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_info = {
                "tag": tag,
                "epoch": epoch,
                "score": round(score, 4),
                "lr": lr,
                "anchor": anchor,
                "w_noop": w_noop,
                "w_steer": w_steer,
                "val_ep": v_ep,
                "val_steer": v_st,
                "v0_ep": v0_ep,
                "v0_steer": v0_st,
            }
            save_file({k: x.to(torch.bfloat16) for k, x in head.state_dict().items()}, str(out_head_path))

    return best_info


def cmd_train(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    model_dir = Path(args.model)
    cache_dir = Path(args.cache)
    out_head_dir = cache_dir / "head"
    out_head_dir.mkdir(parents=True, exist_ok=True)

    extra = [Path(p) for p in (args.extra_hidden or []) if p]
    train_ep, val_ep, steer_train, steer_val = _collect_datasets(cache_dir, extra)
    print(
        f"[train] train_ep={len(train_ep)} val_ep={len(val_ep)} "
        f"steer_train={len(steer_train)} steer_val={len(steer_val)}",
        flush=True,
    )
    assert train_ep and val_ep, "need both train and val episode .pt files"

    init_state = load_file(model_dir / "joint_head.safetensors")
    index_path = model_dir / "model.safetensors.index.json"
    shard = json.loads(index_path.read_text())["weight_map"]["lm_head.weight"] if index_path.exists() else "model.safetensors"
    with safe_open(str(model_dir / shard), framework="pt", device="cuda") as f:
        lm_head = f.get_tensor("lm_head.weight").to(torch.float32)

    pt_cache = _load_pt_cache(train_ep + val_ep + steer_train + steer_val, args.preload)
    best_path = out_head_dir / "joint_head.safetensors"
    info = _run_training(
        model_dir=model_dir,
        lm_head=lm_head,
        init_state=init_state,
        train_ep=train_ep,
        val_ep=val_ep,
        steer_train=steer_train,
        steer_val=steer_val,
        pt_cache=pt_cache,
        out_head_path=best_path,
        epochs=args.epochs,
        lr=args.lr,
        accum=args.accum,
        anchor=args.anchor,
        w_noop=args.w_noop,
        w_steer=args.w_steer,
        seed=args.seed,
        tag="train",
    )
    (out_head_dir / "result.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[train] BEST: {json.dumps(info)}", flush=True)
    if args.out_model:
        _hardlink_distilled_model(model_dir, Path(args.out_model), best_path)


def cmd_sweep(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    model_dir = Path(args.model)
    cache_dir = Path(args.cache)
    sweep_dir = cache_dir / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    extra = [Path(p) for p in (args.extra_hidden or []) if p]
    train_ep, val_ep, steer_train, steer_val = _collect_datasets(cache_dir, extra)
    print(
        f"[sweep] train_ep={len(train_ep)} val_ep={len(val_ep)} "
        f"steer_train={len(steer_train)} steer_val={len(steer_val)}",
        flush=True,
    )
    assert train_ep and val_ep, "need both train and val episode .pt files"

    init_state = load_file(model_dir / "joint_head.safetensors")
    index_path = model_dir / "model.safetensors.index.json"
    shard = json.loads(index_path.read_text())["weight_map"]["lm_head.weight"] if index_path.exists() else "model.safetensors"
    with safe_open(str(model_dir / shard), framework="pt", device="cuda") as f:
        lm_head = f.get_tensor("lm_head.weight").to(torch.float32)

    # Curated grid covering anchor strength, noop penalty, and steering preservation weight
    configs = [
        # (tag, lr, anchor, w_noop, w_steer, epochs)
        ("c1_bal", 1.5e-5, 1e-3, 1.5, 3.0, args.epochs),
        ("c2_strong_steer", 1.5e-5, 3e-3, 1.5, 5.0, args.epochs),
        ("c3_strong_noop", 2.0e-5, 1e-3, 3.0, 4.0, args.epochs),
        ("c4_sharp_steer", 1.5e-5, 3e-3, 2.5, 6.0, args.epochs),
    ]

    pt_cache = _load_pt_cache(train_ep + val_ep + steer_train + steer_val, args.preload)
    results = []
    best_overall = None
    best_head_file = None
    for tag, lr, anchor, w_noop, w_steer, epochs in configs:
        out_p = sweep_dir / f"{tag}.safetensors"
        info = _run_training(
            model_dir=model_dir,
            lm_head=lm_head,
            init_state=init_state,
            train_ep=train_ep,
            val_ep=val_ep,
            steer_train=steer_train,
            steer_val=steer_val,
            pt_cache=pt_cache,
            out_head_path=out_p,
            epochs=epochs,
            lr=lr,
            accum=args.accum,
            anchor=anchor,
            w_noop=w_noop,
            w_steer=w_steer,
            seed=args.seed,
            tag=tag,
        )
        results.append(info)
        if best_overall is None or info["score"] > best_overall["score"]:
            best_overall = info
            best_head_file = out_p

    (sweep_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== SWEEP SUMMARY ===", flush=True)
    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        ve, vs = r["val_ep"], r["val_steer"]
        print(
            f"  {r['tag']:18s} ep={r['epoch']:2d} score={r['score']:+.3f} | "
            f"val_ep(kl={ve['kl']:.4f} t1w={ve['top1_wrong']:.4f} mw={ve['mass_wrong']:.4f} atk={ve['atk_wrong']}) | "
            f"val_st(lift={vs['lift']:+.3f} hit={vs['hit']:.3f} sh={vs['shift']:.3f})",
            flush=True,
        )
    if args.out_model and best_head_file is not None:
        _hardlink_distilled_model(model_dir, Path(args.out_model), best_head_file)


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill Clef 27B probs into Clef-flash-NVFP4 JointSchemaHead (v2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Build leak-free episode + steering manifest (CPU)")
    p_prep.add_argument("--episodes", default=str(REPO / "data" / "episodes"))
    p_prep.add_argument("--cache", default=str(DEFAULT_CACHE))
    p_prep.add_argument("--n-text-train", type=int, default=900, help="Target 1-frame text_hud train steps")
    p_prep.add_argument("--n-text-val", type=int, default=180, help="Target 1-frame text_hud val steps")
    p_prep.add_argument("--n-steer-train-frames", type=int, default=32, help="Train frames x 13 goals for steering")
    p_prep.add_argument("--n-steer-val-frames", type=int, default=8, help="Val frames x 11 goals for steering eval")
    p_prep.add_argument("--seed", type=int, default=42)

    p_ext = sub.add_parser("extract", help="Extract Clef-flash-NVFP4 hidden states (GPU)")
    p_ext.add_argument("--model", default=str(DEFAULT_MODEL))
    p_ext.add_argument("--cache", default=str(DEFAULT_CACHE))
    p_ext.add_argument("--max-len", type=int, default=8192)
    p_ext.add_argument("--util", type=float, default=0.22)
    p_ext.add_argument("--kv-bytes", type=int, default=2 << 30)
    p_ext.add_argument("--batch-size", type=int, default=8)

    for name in ("train", "sweep"):
        p_tr = sub.add_parser(name, help=f"{name.title()} JointSchemaHead on cached hidden states (GPU)")
        p_tr.add_argument("--model", default=str(DEFAULT_MODEL))
        p_tr.add_argument("--cache", default=str(DEFAULT_CACHE))
        p_tr.add_argument("--extra-hidden", action="append", default=[str(DEFAULT_V1_HIDDEN)])
        p_tr.add_argument("--out-model", default=str(DEFAULT_OUT_MODEL))
        p_tr.add_argument("--epochs", type=int, default=8)
        p_tr.add_argument("--accum", type=int, default=8)
        p_tr.add_argument("--seed", type=int, default=42)
        p_tr.add_argument("--preload", action="store_true", help="Preload .pt files into CPU RAM")
        if name == "train":
            p_tr.add_argument("--lr", type=float, default=1.5e-5)
            p_tr.add_argument("--anchor", type=float, default=1e-3)
            p_tr.add_argument("--w-noop", type=float, default=1.0)
            p_tr.add_argument("--w-steer", type=float, default=3.0)

    args = ap.parse_args()
    {"prepare": cmd_prepare, "extract": cmd_extract, "train": cmd_train, "sweep": cmd_sweep}[args.cmd](args)


if __name__ == "__main__":
    main()
