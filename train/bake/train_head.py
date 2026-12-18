"""Head-only skill bake: train Clef's joint head to answer, from the state WITHOUT skill
text, what the stock model answers with every skill in the state. Reads extract.py's files;
the backbone is not needed. Prints train/held-out numbers per epoch and keeps the best head.

Held-out numbers, all against the teacher's probabilities:
  kl      mean KL(teacher || head)            agree   share of steps with the same top choice
  stock   the untouched head on the same no-skill input (the starting point)
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, "/model")
from joint_schema_model import EncodedQuestion, EncodedRecord, JointSchemaHead  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--frames", default="/out/frames", help="one or more extract.py dirs, comma-separated")
ap.add_argument("--init", default="/model/joint_head.safetensors", help="the head to start from")
ap.add_argument("--out", default="/out/head")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="use only this many training steps (data-size check)")
args = ap.parse_args()

dev = torch.device("cuda")
model = Path("/model")
head = JointSchemaHead(**json.loads((model / "joint_head_config.json").read_text()))
head.load_state_dict(load_file(args.init), strict=True)
head = head.to(dev, torch.float32)
wm = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
with safe_open(str(model / wm["lm_head.weight"]), framework="pt", device="cuda") as f:
    lm_head = f.get_tensor("lm_head.weight").to(torch.float32)

files = sorted(f for d in args.frames.split(",") for f in Path(d).glob("*.pt"))
train = [f for f in files if f.name.startswith("train-")]
val = [f for f in files if f.name.startswith("val-")]
if args.limit:
    random.Random(0).shuffle(train)
    train = train[: args.limit]
print(f"train {len(train)} val {len(val)} params {sum(p.numel() for p in head.parameters()) / 1e6:.1f}M", flush=True)


def forward(path):
    d = torch.load(path, map_location=dev, weights_only=False)
    ids = d["input_ids"].to(dev)
    rec = EncodedRecord(input_ids=tuple(ids.tolist()), record_id="x", questions=(EncodedQuestion(
        question_id="pick", question_type=1, question_span=tuple(d["question_span"]),
        option_spans=tuple(tuple(s) for s in d["option_spans"]), option_ids=tuple(d["option_ids"])),))
    logits = head(d["hidden"].to(torch.float32).unsqueeze(0), ids.unsqueeze(0), torch.ones_like(ids).unsqueeze(0),
                  [rec], lm_head)[0][0]
    good = d.get("good")
    return logits, d["teacher"].to(dev), d["stock"].to(dev), ([d["option_ids"].index(g) for g in good if g in d["option_ids"]] if good else None)


def kl(t, logp):
    return (t * (t.clamp_min(1e-9).log() - logp)).sum()


@torch.no_grad()
def evaluate(paths):
    head.eval()
    s = dict(kl=0.0, agree=0, stock_kl=0.0, stock_agree=0, moved=0, moved_agree=0)
    nav = dict(n=0, head=0, teacher=0, stock=0, kl=0.0)   # steps with a target: right by geometry
    rest = dict(n=0, kl=0.0, agree=0)                     # every other step: the skills
    for p in paths:
        logits, t, st, good = forward(p)
        k = kl(t, logits.log_softmax(-1)).item()
        if good is not None:
            nav["n"] += 1
            nav["kl"] += k
            nav["head"] += int(logits.argmax()) in good
            nav["teacher"] += int(t.argmax()) in good
            nav["stock"] += int(st.argmax()) in good
        else:
            rest["n"] += 1
            rest["kl"] += k
            rest["agree"] += int(t.argmax()) == int(logits.argmax())
        s["kl"] += kl(t, logits.log_softmax(-1)).item()
        s["stock_kl"] += kl(t, st.clamp_min(1e-9).log()).item()
        a, b, c = int(t.argmax()), int(logits.argmax()), int(st.argmax())
        s["agree"] += a == b
        s["stock_agree"] += a == c
        if a != c:  # the steps where the skills changed the stock model's top choice
            s["moved"] += 1
            s["moved_agree"] += a == b
    n = max(len(paths), 1)
    out = {"kl": s["kl"] / n, "agree": s["agree"] / n, "stock_kl": s["stock_kl"] / n, "stock_agree": s["stock_agree"] / n,
           "moved": s["moved"], "moved_agree": s["moved_agree"] / max(s["moved"], 1)}
    if nav["n"]:
        m = nav["n"]
        out["nav"] = {"n": m, "kl": nav["kl"] / m, "head_right": nav["head"] / m, "teacher_right": nav["teacher"] / m,
                      "stock_right": nav["stock"] / m}
    if rest["n"]:
        out["skills"] = {"n": rest["n"], "kl": rest["kl"] / rest["n"], "agree": rest["agree"] / rest["n"]}
    return out


opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
total = args.epochs * math.ceil(len(train) / args.accum)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
print("epoch 0 val", json.dumps(evaluate(val)), flush=True)
best = float("inf")
Path(args.out).mkdir(parents=True, exist_ok=True)
for epoch in range(1, args.epochs + 1):
    head.train()
    random.shuffle(train)
    run = 0.0
    for i, p in enumerate(train):
        logits, t, _, _ = forward(p)
        loss = kl(t, logits.log_softmax(-1))
        (loss / args.accum).backward()
        run += loss.item()
        if (i + 1) % args.accum == 0 or i + 1 == len(train):
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
    v = evaluate(val)
    print(f"epoch {epoch} train_kl {run / len(train):.4f} val", json.dumps(v), flush=True)
    if v["kl"] < best:
        best = v["kl"]
        save_file({k: x.to(torch.bfloat16) for k, x in head.state_dict().items()}, f"{args.out}/joint_head.safetensors")
        (Path(args.out) / "result.json").write_text(json.dumps({"epoch": epoch, "train": len(train), **v}) + "\n")
print("BEST", best, flush=True)
