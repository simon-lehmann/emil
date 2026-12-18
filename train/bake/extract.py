"""Teacher pass of the bake. Runs inside the vLLM container with Clef loaded.

For every logged step the backbone reads the step twice: as the bot was shown it (student),
and with one more line under the goal saying where the thing that serves his purpose is
(teacher; the line is built from the step's logged `sees` and the stage's `purpose`).
BAKE_SKILLS=1 also puts every skill in the teacher's state. Saved per step: the teacher's
choice probabilities, the stock head's probabilities on the student input, and the student
input's hidden states, which is all the head needs to be trained without the backbone.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, "/model")
sys.path.insert(0, "/bake")
from clef_vllm import ClefVLLM  # noqa: E402
from joint_schema_model import collate_records, encode_record  # noqa: E402
import common  # noqa: E402

OUT = Path(os.environ.get("BAKE_OUT", "/out/frames"))
PATTERN = os.environ.get("BAKE_EPISODES", "ep-*.jsonl")
# Only steps where something that serves the purpose is in sight (the teacher has a
# line the student lacks) when set.
FACT_ONLY = os.environ.get("BAKE_FACT_ONLY", "") == "1"
SKILLS = os.environ.get("BAKE_SKILLS", "") == "1"
MAX_LEN = 8192
SINCE = int(os.environ.get("BAKE_SINCE", "1791012235"))
LIMIT = int(os.environ.get("BAKE_LIMIT", "100000"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    skills = common.read_skills(Path("/skills")) if SKILLS else []
    found = common.steps(Path("/episodes"), SINCE, PATTERN, Path("/stages/stages.json"))
    if FACT_ONLY:
        found = [s for s in found if common.fact(s[2])]
    order = common.split(found)[:LIMIT]
    print(f"{len(order)} steps, {len(skills)} skills", flush=True)
    clef = ClefVLLM("/model", max_model_len=MAX_LEN, gpu_memory_utilization=0.35,
                    kv_cache_memory_bytes=4 << 30, max_num_seqs=2, max_images=3)
    t_start, done = time.time(), 0
    for n, (part, (ep, menu, row, frames)) in enumerate(order):
        path = OUT / f"{part}-{ep}-{row['step']:06d}.pt"
        if path.exists():
            continue
        images = [Image.open(f).convert("RGB") for f in frames]
        q = {"pick": {"type": "choice", "instructions": menu["instructions"], "criteria": menu["criteria"]}}
        recs = [{"model": "clef", "state": common.teacher_state(row, skills), "images": images, "questions": q},
                {"model": "clef", "state": common.strip_skill(row["state"]), "images": images, "questions": q}]
        try:
            with torch.inference_mode():
                encs = [encode_record(clef.tokenizer, r, max_length=MAX_LEN, processor=clef.processor) for r in recs]
                outs = clef.llm.encode([clef._prompt(r, e.input_ids) for r, e in zip(recs, encs)],
                                       pooling_task="token_embed", use_tqdm=False)
                probs, hidden_s = [], None
                for i, (enc, out) in enumerate(zip(encs, outs)):
                    hidden = out.outputs.data.to(clef.device, torch.bfloat16)
                    assert hidden.shape[0] == len(enc.input_ids), (hidden.shape, len(enc.input_ids))
                    batch = collate_records([enc], clef.tokenizer.pad_token_id, clef.device)
                    logits = clef.head(hidden.unsqueeze(0), batch["input_ids"], batch["attention_mask"],
                                       batch["records"], clef.lm_head)[0][0]
                    probs.append(logits.float().softmax(-1).cpu())
                    if i == 1:
                        hidden_s = hidden.cpu()
            qs = encs[1].questions[0]
            torch.save({
                "part": part, "episode": ep, "step": row["step"], "ts": row.get("ts"),
                "option_ids": list(qs.option_ids), "question_span": qs.question_span, "option_spans": qs.option_spans,
                "input_ids": torch.tensor(encs[1].input_ids), "hidden": hidden_s,
                "teacher": probs[0], "stock": probs[1],
                "logged_choice": row.get("choice"), "logged_skill": row.get("skill"),
                "good": common.good_controls(row), "bearing": common.bearing(row),
                "fact": common.fact(row), "stage": (row.get("_purpose") or {}).get("goal"),
                "teacher_tokens": len(encs[0].input_ids),
            }, path)
            done += 1
        except Exception as e:  # noqa: BLE001 — one bad step must not end the pass
            print(f"step {ep}/{row['step']}: {e!r}", flush=True)
            continue
        if done % 10 == 1:
            rate = (time.time() - t_start) / done
            print(f"{n + 1}/{len(order)} saved={done} {rate:.1f}s/step teacher_tok={len(encs[0].input_ids)} "
                  f"student_tok={len(encs[1].input_ids)} top_t={qs.option_ids[int(probs[0].argmax())]} "
                  f"top_s={qs.option_ids[int(probs[1].argmax())]}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
