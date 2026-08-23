#!/usr/bin/env python3
"""
curate_qa.py — STAGE 1 (mechanical) curation of the minecraft-qa-700k corpus.

Input:  data/ingest/staged/minecraft-qa-700k/train.json — a single 313 MB JSON array of
        694,814 {"question", "answer", "source"} rows (source = minecraft.wiki URL).
        The file is STREAMED with an incremental stdlib parse (json.JSONDecoder.raw_decode
        over a rolling buffer) — it is never loaded into memory at once.

Output: data/ingest/staged/qa-curated/pool.jsonl — a stratified sample (default 20k) of
        rows {"question", "answer", "source", "bucket", "flags": [...]}, plus a stats
        block on stdout (input rows, per-filter rejects, per-bucket kept counts).

What stage 1 does (all mechanical, no model calls):
  1. FILTERS (each rejection reason is counted):
       - malformed row (missing / non-string question|answer|source)
       - empty/whitespace question or answer
       - answer < 4 words or > 160 words
       - Bedrock Edition / Education Edition / Pocket Edition mentions (emil runs on
         Java; the corpus is known to carry Bedrock-vs-Java noise)
       - command-dominated answers (>= 25% of tokens are /give //summon @p ~ ^ syntax)
       - exact-duplicate questions (normalized: lowercase, punctuation/whitespace
         stripped; first occurrence wins)
  2. FLAG (kept, tagged, never dropped): "source-mismatch" — zero token overlap between
     the source-URL page name and the question+answer text (heuristic for the known
     synthetic question/source mismatch noise).
  3. TOPIC BUCKETING by keyword lists (first match in BUCKET_PATTERNS priority order),
     tagging each kept row with "bucket".
  4. STRATIFIED SAMPLING to --target rows using BUCKET_WEIGHTS: a bucket's share is
     proportional to weight * kept_count (capped at kept_count, leftover redistributed),
     which boosts underrepresented actionable buckets (crafting/smelting/tools/food/
     redstone/nether/end) and damps blocks-trivia. Deterministic given --seed.

STAGE 2 — NOT run here (documented for the next cycle):
  LLM scoring via the Anthropic **Message Batches API** (client.messages.batches.create,
  async processing at 50% of standard token prices). Each pool.jsonl row becomes one
  batch request (custom_id = row index) asking a grader model to score (a) factual
  correctness against the cited wiki page and (b) Java-1.21 version-safety; poll
  batches.retrieve(id).processing_status until "ended", join results by custom_id
  (results arrive unordered), and drop rows below threshold before final SFT selection.
  This script performs NO API calls and costs nothing to run.

Usage:
    python data/ingest/curate_qa.py                          # full run, 20k pool
    python data/ingest/curate_qa.py --target 5000 --seed 7
    python data/ingest/curate_qa.py --limit 20000 --out-dir /tmp/smoke   # quick test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.parse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_INPUT = os.path.join(REPO_ROOT, "data", "ingest", "staged",
                             "minecraft-qa-700k", "train.json")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "data", "ingest", "staged", "qa-curated")

# Stratified-sampling weights: a bucket's target share is proportional to
# weight * kept_count. >1.0 boosts actionable, underrepresented topics; <1.0 damps
# the blocks-trivia skew (36% of the raw corpus) and the residual "other" bucket.
BUCKET_WEIGHTS = {
    "crafting":        3.0,
    "smelting":        3.0,
    "redstone":        3.0,
    "tools":           2.5,
    "food-farming":    2.5,
    "nether":          2.0,
    "end":             2.0,
    "mobs-combat":     1.5,
    "mechanics":       1.5,
    "biomes-world":    1.0,
    "blocks-building": 0.4,
    "other":           0.4,
}

# First matching pattern (priority order) assigns the bucket. Matched against
# lowercased question + answer + source-URL page name.
BUCKET_PATTERNS = [
    ("redstone", r"redstone|piston|repeater|comparator|observer|hopper|dispenser"
                 r"|dropper|daylight sensor|pressure plate|tripwire|note block"
                 r"|circuit|\brail\b|\brails\b|minecart|lever"),
    ("nether", r"\bnether\b|blaze|ghast|piglin|netherite|soul sand|soul soil"
               r"|magma cube|wither|bastion|fortress|glowstone|crimson|warped"),
    ("end", r"\bthe end\b|ender drag|end portal|end city|end stone|end crystal"
            r"|elytra|shulker|chorus|endermite|ender pearl|eye of ender|enderm[ae]n"),
    ("smelting", r"smelt|furnace|smoker|campfire|\bfuel\b|\bore\b|\bores\b|ingot"),
    ("crafting", r"craft|recipe|stonecutter|\bloom\b|cartography"),
    ("tools", r"pickaxe|\baxe\b|\baxes\b|shovel|\bhoe\b|\bhoes\b|shears|fishing rod"
              r"|flint and steel|bucket|durability|\btool\b|\btools\b"),
    ("food-farming", r"\bfood\b|hunger|saturation|\beat\b|eating|edible|\bcrop\b"
                     r"|\bfarm\w*\b|wheat|carrot|potato|beetroot|melon|pumpkin|bread"
                     r"|cake|stew|seeds|harvest|breed|bone meal|compost"),
    ("mobs-combat", r"\bmobs?\b|zombie|skeleton|creeper|spider|villager|pillager"
                    r"|drowned|witch|slime|golem|axolotl|\bsword\b|\bbow\b|arrow"
                    r"|trident|shield|armor|damage|attack|combat|health|hostile|spawn"),
    ("mechanics", r"enchant|potion|brew|status effect|experience|\bxp\b|\blevels?\b"
                  r"|anvil|grindstone|beacon|conduit|trading|\btrades?\b|advancement"
                  r"|achievement|respawn|game ?mode|difficulty|\btick\b|daylight cycle"),
    ("biomes-world", r"biome|ocean|desert|jungle|taiga|savanna|swamp|badlands|\bcave\b"
                     r"|mountain|forest|village|temple|mineshaft|stronghold|dungeon"
                     r"|structure|generat|\bworld\b|dimension|chunk|\bseed\b"),
    ("blocks-building", r"\bblocks?\b|stone|granite|diorite|andesite|deepslate|\bwood\b"
                        r"|\blogs?\b|plank|stairs|slab|\bwall\b|fence|\bdoor\b|glass"
                        r"|concrete|terracotta|wool|brick|build"),
]
_BUCKET_RES = [(name, re.compile(pat)) for name, pat in BUCKET_PATTERNS]

# --- filter helpers ---------------------------------------------------------------

MIN_ANSWER_WORDS = 4
MAX_ANSWER_WORDS = 160
CMD_TOKEN_FRACTION = 0.25

_EDITION_RE = re.compile(
    r"\b(?:bedrock|education|pocket|windows 10|legacy console)\s+edition\b"
    r"|\bmcpe\b|\bminecraft:?\s+education\b", re.IGNORECASE)
_SLASH_CMD_RE = re.compile(
    r"(?:^|[\s`(\[])/(?:give|summon|setblock|fill|tp|teleport|effect|enchant|gamerule"
    r"|execute|scoreboard|data|clone|kill|locate|time|weather|clear|title|tellraw"
    r"|playsound|particle|function|loot|spawnpoint|difficulty|gamemode)\b", re.IGNORECASE)
_NORM_RE = re.compile(r"[^a-z0-9\s]+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_URL_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "are", "was", "were", "has", "have",
    "minecraft", "wiki", "https", "http", "www", "value", "values", "edition", "java",
}


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", _NORM_RE.sub(" ", q.lower())).strip()


def command_fraction(text: str) -> float:
    toks = text.split()
    if not toks:
        return 0.0
    n = sum(1 for t in toks if t[0] in "/@~^" or t.startswith("{"))
    return n / len(toks)


def _singular(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def url_page_tokens(source: str) -> set[str]:
    m = re.search(r"/w/([^?]+)", source)
    page = urllib.parse.unquote(m.group(1)) if m else source
    toks = _WORD_RE.findall(page.lower())
    return {_singular(t) for t in toks if len(t) >= 3 and t not in _URL_STOPWORDS}


def source_mismatch(source: str, question: str, answer: str) -> bool:
    """True iff no source-URL page-name token appears in the question+answer text."""
    utoks = url_page_tokens(source)
    if not utoks:
        return False
    text_toks = {_singular(t) for t in _WORD_RE.findall((question + " " + answer).lower())}
    return not (utoks & text_toks)


def assign_bucket(question: str, answer: str, source: str) -> str:
    m = re.search(r"/w/([^?]+)", source)
    page = urllib.parse.unquote(m.group(1)).replace("_", " ") if m else ""
    text = (question + " " + answer + " " + page).lower()
    for name, rx in _BUCKET_RES:
        if rx.search(text):
            return name
    return "other"


# --- streaming JSON-array reader --------------------------------------------------

_SKIP_RE = re.compile(r"[,\s]*")


def iter_json_array(path: str, chunk_chars: int = 1 << 20):
    """Yield top-level objects from a JSON array file without loading it whole.

    Reads the file in chunks and decodes one element at a time with
    json.JSONDecoder.raw_decode; the buffer never holds more than roughly one
    chunk plus one element.
    """
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf = f.read(chunk_chars)
        start = buf.find("[")
        if start < 0:
            raise ValueError(f"{path}: no top-level JSON array found")
        pos = start + 1
        while True:
            pos = _SKIP_RE.match(buf, pos).end()  # skip whitespace + commas
            if pos >= len(buf):
                buf = f.read(chunk_chars)
                pos = 0
                if not buf:
                    return  # EOF (tolerate a missing closing bracket)
                continue
            if buf[pos] == "]":
                return
            try:
                obj, end = dec.raw_decode(buf, pos)
            except ValueError:
                more = f.read(chunk_chars)
                if not more:
                    raise ValueError(f"{path}: truncated/malformed JSON near EOF") from None
                buf = buf[pos:] + more  # compact once per refill
                pos = 0
                continue
            yield obj
            pos = end


# --- stratified quota computation -------------------------------------------------

def compute_quotas(counts: dict[str, int], target: int,
                   weights: dict[str, float]) -> dict[str, int]:
    """Allocate `target` slots across buckets, share ∝ weight * count, capped at count.

    Buckets whose ideal share exceeds their population are filled entirely and the
    surplus is redistributed among the rest. Deterministic (largest-remainder
    rounding, ties broken by bucket name).
    """
    quotas = {b: 0 for b in counts}
    active = {b for b, c in counts.items() if c > 0}
    left = min(target, sum(counts.values()))
    while left > 0 and active:
        wsum = sum(weights.get(b, 1.0) * counts[b] for b in active)
        ideal = {b: left * weights.get(b, 1.0) * counts[b] / wsum for b in active}
        overfull = {b for b in active if ideal[b] >= counts[b]}
        if overfull:
            for b in overfull:
                quotas[b] = counts[b]
                left -= counts[b]
                active.discard(b)
            continue
        floors = {b: math.floor(ideal[b]) for b in active}
        remainder = left - sum(floors.values())
        by_fraction = sorted(active, key=lambda b: (-(ideal[b] - floors[b]), b))
        for b in active:
            quotas[b] += floors[b]
        for b in by_fraction[:remainder]:
            quotas[b] += 1
        left = 0
    return quotas


# --- main -------------------------------------------------------------------------

REJECT_REASONS = ["malformed", "empty-question", "empty-answer", "answer-too-short",
                  "answer-too-long", "bedrock-edition", "command-only",
                  "duplicate-question"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--target", type=int, default=20000,
                    help="rows in the stratified pool (default 20000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N input rows (0 = all; for smoke tests)")
    ap.add_argument("--keep-full", action="store_true",
                    help="keep the intermediate kept.full.jsonl (all filtered rows)")
    args = ap.parse_args()

    t0 = time.monotonic()
    os.makedirs(args.out_dir, exist_ok=True)
    full_path = os.path.join(args.out_dir, "kept.full.jsonl")
    pool_path = os.path.join(args.out_dir, "pool.jsonl")

    rejects = {r: 0 for r in REJECT_REASONS}
    bucket_kept: dict[str, int] = {b: 0 for b, _ in BUCKET_PATTERNS}
    bucket_kept["other"] = 0
    seen_questions: set[bytes] = set()
    n_in = n_kept = n_flagged = 0

    # ---- pass 1: stream, filter, bucket, spill kept rows to disk ----
    import hashlib
    with open(full_path, "w", encoding="utf-8") as out:
        for row in iter_json_array(args.input):
            n_in += 1
            if args.limit and n_in > args.limit:
                n_in -= 1
                break
            if n_in % 100000 == 0:
                print(f"  pass1: {n_in} rows, kept {n_kept}", file=sys.stderr)

            if not isinstance(row, dict):
                rejects["malformed"] += 1
                continue
            q, a, src = row.get("question"), row.get("answer"), row.get("source")
            if not (isinstance(q, str) and isinstance(a, str) and isinstance(src, str)):
                rejects["malformed"] += 1
                continue
            q, a = q.strip(), a.strip()
            if not q:
                rejects["empty-question"] += 1
                continue
            if not a:
                rejects["empty-answer"] += 1
                continue
            n_words = len(a.split())
            if n_words < MIN_ANSWER_WORDS:
                rejects["answer-too-short"] += 1
                continue
            if n_words > MAX_ANSWER_WORDS:
                rejects["answer-too-long"] += 1
                continue
            if _EDITION_RE.search(q) or _EDITION_RE.search(a):
                rejects["bedrock-edition"] += 1
                continue
            if _SLASH_CMD_RE.search(a) and command_fraction(a) >= CMD_TOKEN_FRACTION:
                rejects["command-only"] += 1
                continue
            key = hashlib.md5(normalize_question(q).encode()).digest()
            if key in seen_questions:
                rejects["duplicate-question"] += 1
                continue
            seen_questions.add(key)

            flags = []
            if source_mismatch(src, q, a):
                flags.append("source-mismatch")
                n_flagged += 1
            bucket = assign_bucket(q, a, src)
            bucket_kept[bucket] += 1
            n_kept += 1
            out.write(json.dumps({"question": q, "answer": a, "source": src,
                                  "bucket": bucket, "flags": flags},
                                 ensure_ascii=False) + "\n")

    # ---- quotas + deterministic per-bucket index sampling ----
    quotas = compute_quotas(bucket_kept, args.target, BUCKET_WEIGHTS)
    picked: dict[str, set[int]] = {}
    for b, quota in quotas.items():
        rng = random.Random(f"{args.seed}:{b}")
        picked[b] = set(rng.sample(range(bucket_kept[b]), quota)) if quota else set()

    # ---- pass 2: stream the kept file, emit sampled pool ----
    bucket_seen = {b: 0 for b in bucket_kept}
    bucket_out = {b: 0 for b in bucket_kept}
    n_pool = 0
    with open(full_path, encoding="utf-8") as fin, \
         open(pool_path, "w", encoding="utf-8") as fout:
        for line in fin:
            b = json.loads(line)["bucket"]
            if bucket_seen[b] in picked[b]:
                fout.write(line)
                bucket_out[b] += 1
                n_pool += 1
            bucket_seen[b] += 1

    if not args.keep_full:
        os.remove(full_path)

    # ---- stats block ----
    elapsed = time.monotonic() - t0
    print("=" * 62)
    print("curate_qa stage-1 stats")
    print("=" * 62)
    print(f"input rows            : {n_in}")
    for r in REJECT_REASONS:
        print(f"  reject {r:<19}: {rejects[r]}")
    print(f"kept after filters    : {n_kept}")
    print(f"flagged source-mismatch (kept, tagged): {n_flagged}")
    print("-" * 62)
    print(f"{'bucket':<17}{'kept':>9}{'quota':>9}{'sampled':>9}   weight")
    for b in sorted(bucket_kept, key=lambda x: -bucket_kept[x]):
        print(f"{b:<17}{bucket_kept[b]:>9}{quotas[b]:>9}{bucket_out[b]:>9}"
              f"   {BUCKET_WEIGHTS.get(b, 1.0):.1f}")
    print("-" * 62)
    print(f"pool rows written     : {n_pool} -> {pool_path}")
    if args.keep_full:
        print(f"full kept set retained: {full_path}")
    print(f"seed / target         : {args.seed} / {args.target}")
    print(f"elapsed               : {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
