# Staged SFT sources (next training cycle)

These datasets are **collected but not yet converted or trained**. Per the cycle-1 decision
(RAG-first, SFT staged), they wait here until the next training cycle. Everything under
`data/ingest/staged/` is gitignored. Re-fetch any of them with
`python data/ingest/fetch_staged.py --only <name>` (see `--list`).
The fetcher verifies the sha256/size recorded in its `SOURCES` table (where present) after
each download, and skips a file that is already present and passes that check.

Licensing posture for this project: **personal/research — CC BY-NC-SA is acceptable** (Emil
is a private research NPC). Do NOT ship a commercially-served model trained on the NC sources
below without revisiting this.

---

## 1. minecraft-qa-700k  — knowledge-QA SFT (PRIMARY next-cycle source)

- **Path:** `staged/minecraft-qa-700k/train.json` (300 MB, downloaded)
- **Source:** https://huggingface.co/datasets/naklecha/minecraft-question-answer-700k
- **License:** CC BY-NC-SA-3.0 (inherited from the Minecraft Wiki it was generated from).
- **Contents:** 694,814 rows, each `{"question", "answer", "source"}` where `source` is the
  minecraft.wiki URL the pair was generated from. Synthetic (glaive.ai-generated) knowledge QA.
- **Intended converter:** a NEW `build_from_knowledge_qa` source in `train/build_dataset.py`
  that emits plain chat examples with NO tool_calls:
      [{"role":"system", <emil system prompt>},
       {"role":"user", <question>},
       {"role":"assistant", <answer>}]
  Verified feasible: `sft_lora.py` renders via `apply_chat_template` and its loss path does
  not require tool_calls (Explore report §3), and `_assistant_msg` already omits `tool_calls`
  when empty. The tool-call validation gate is a no-op for these (no tool calls to check).
- **Cautions before training on it:** (a) it's version-stale wiki knowledge (~1.21 baseline —
  fine, matches the corpus convention); (b) synthetic, so spot-check factual accuracy and
  consider filtering to a curated subset rather than all 695k (the cycle-1 decision was "bake
  only a small curated subset"); (c) heavy — stream it, don't hold 695k rows + tokenization in
  memory naively; (d) it overlaps the RAG knowledge corpus, so weigh RAG-vs-weights duplication.

## 2. voyager  — rationale/skill seeds for synthetic tool-call scenarios

- **Path:** `staged/voyager/skill_library/` (7 MB, downloaded; sparse checkout)
- **Source:** https://github.com/MineDojo/Voyager  (paper arXiv:2305.16291)
- **License:** MIT.
- **Contents:** three trial skill libraries (`trial1..3/skill/`), each with
  `description/<Skill>.txt` (a function signature + NL comment: the goal + high-level steps)
  paired with `code/<Skill>.js` (the mineflayer implementation), plus `skills.json`/`vectordb`.
  e.g. `craftWoodenPickaxe`, `mineFiveCoalOres`, `smeltRawCopper`, `killOneSpider`.
- **Intended converter:** mine the `description/*.txt` NL goals+steps as RATIONALE SEEDS for
  Claude-as-teacher synthesis of new `data/datasets/scenarios/*.jsonl` decision traces —
  map each skill's steps onto Emil's tool vocabulary (`craft`/`mine_block`/`place_block`/
  `goto`/`eat`/...), author a plausible `situation`, and write the `ideal_actions`+`teach`.
  The JS code is reference for the intended action sequence, NOT ingested verbatim (it's
  mineflayer, not our tools).

## 3. craftassist  — text↔build corpus (generic build variety, later)

- **Path:** `staged/craftassist/house_data.tar.gz` — NOT downloaded (562 MB). Fetch with
  `python data/ingest/fetch_staged.py --only craftassist`.
- **Source:** https://github.com/facebookresearch/craftassist (archived; live successor
  `facebookresearch/fairo`). Direct S3:
  `https://craftassist.s3-us-west-2.amazonaws.com/pubr/house_data.tar.gz`
- **License:** MIT (permissive — the cleanest large build corpus).
- **Contents:** 2,586 player-built houses, each a 3-D numpy array of block_ids PLUS the
  recorded sequence of build actions. (Sibling sets: instance-segmentation labels, and a
  dialogue→logical-form set — see the repo.)
- **Intended converter:** `schematic_to_buildplan.py`-style flattening (nonair cells ->
  `place_block` list) + use the recorded action sequence as build order. **Blocker:** it uses
  PRE-FLATTENING numeric block ids (≤1.12), so it needs an id -> `minecraft:<name>` remap
  before names will resolve against `item_names.json`. Lower priority than the headline farms;
  good for generic house/structure variety once the remap table exists.

## 4. arqade  — human Q&A / player-chat voice (community archive.org mirror)

- **Path:** `staged/arqade/gaming.stackexchange.com.7z` (241 MB, downloaded 2026-07-18)
- **sha256:** `3640f07537021e89b5fca8f954416cd65ee424005bdbf4d4caf4753166fa12e2`
  (local sha1 verified against the archive.org metadata value)
- **Source:** https://archive.org/download/stackexchange_20251231/stackexchange_20251231/gaming.stackexchange.com.7z
  (resolved via https://archive.org/metadata/stackexchange_20251231; archive.org item
  sha1 `64a77b2a547261b14768b4597cb4cb385faa910f`, size 252,773,696 bytes).
- **License:** post CONTENT is CC BY-SA (per-post `ContentLicense` attribute in the XML —
  3.0 or 4.0 depending on post date; attribution + ShareAlike required).
- **Mirror rationale:** the official Stack Exchange data-dump portal now sits behind a
  click-wrap that requires affirming the dump will NOT be used for LLM training, so we do
  not fetch from there. The `stackexchange_20251231` community mirror on archive.org is the
  chosen source; it is noted watermark-clean — Stack Exchange began watermark-poisoning its
  official dumps starting with the 2025-06-30 release, and this community dump line is
  documented as free of that. The underlying user content remains CC BY-SA regardless of
  portal terms.
- **Contents:** full Arqade site export (7z of Posts.xml, Comments.xml, Users.xml, ...).
  Filter `Posts.xml` by `Tags` containing `minecraft-` (`minecraft-java-edition`,
  `minecraft-bedrock-edition`, `minecraft-commands`, ...).
- **Intended converter:** filter to minecraft-* tags, pair each question (title+body) with
  its ACCEPTED answer -> chat QA example (same shape as the qa700k converter). Value: HUMAN
  phrasing → better player-facing chat voice than synthetic wiki QA. Carry per-post
  attribution (author + post URL) alongside each example for the CC BY-SA credit.

## 5. andy4  — Mindcraft decision corpus (closest-format SFT source)

- **Path:** `staged/andy4/Dataset-base-1.parquet` (+ `README.md`, `LICENSE`)
  (171,612,045 bytes ≈ 172 MB, downloaded 2026-07-18)
- **sha256:** `db47aa4c63efbf7be82e9f965178651830ff56778a7ed76cede7581cbb49040c`
- **Source:** https://huggingface.co/datasets/Sweaterdog/Andy-4-base — files enumerated via
  the HF API (`/api/datasets/Sweaterdog/Andy-4-base`); single data file
  `Dataset-base-1.parquet` (last modified 2025-04-17).
- **License:** **Andy 1.0** (permissive-with-strings; full text in `staged/andy4/LICENSE`).
  The naming/credit clause, quoted exactly:
  > 1. Model Naming or Credit Link
  >    The redistributed or derivative model's name must include the term "Andy",
  >    OR the repository must credit https://huggingface.co/Sweaterdog in the
  >    README or LICENSE file.
  Plus the Shout-Out Clause: the acknowledgment "This work uses data and models created by
  @Sweaterdog." must appear in the README or equivalent, and the license text must be
  retained. NOTE: the clause is an OR — a credit link satisfies it without renaming — but
  either way this constraint applies BEFORE we ship any checkpoint trained on this data
  (name it `...-andy-...` or add the Sweaterdog credit + shout-out to the model repo).
- **Contents:** 47,437 ShareGPT-format conversations (`conversations` column): Minecraft
  agent observations -> Mindcraft `!command` decisions. Our closest-format decision corpus
  (observation -> tool-ish command), used to train the Andy-4 model line.
- **Intended converter:** map Mindcraft `!commands` onto Emil's tool vocabulary where a
  clean correspondence exists (`!collectBlocks` -> `mine_block`, `!craftRecipe` -> `craft`,
  `!goToPlayer`/`!moveAway` -> `goto`, ...), drop conversations that lean on Mindcraft-only
  commands, and emit tool_calls-bearing chat examples for `train/build_dataset.py`. Spot-
  check quality first — it is agent-generated, not human-curated.
- **STATUS 2026-07-31: DELETED — do not re-fetch.** This is Mindcraft **framework**
  playthrough data, not human player data. The converted `batch-001.jsonl` (498 examples,
  trained into `ds-18fbf5e6898f` → npc-v10) leaked Mindcraft harness text past the scrub:
  `!commands` ×65 + "Code output" ×93 + self-prompting nags ×86 in user turns, Mindcraft
  phrases in 29 tool results, and 8 "Andy*" mentions in assistant content (in-loss). The
  batch was also entirely pre-controls-overhaul tool surface and unstamped (the T5 gate
  would reject it on rebuild regardless). Simon's call 2026-07-31: the converted batch,
  the staged parquet, and `convert_andy4.py` are all deleted (the converter survives in
  git history if ever needed). License note: the Andy 1.0 credit clause binds checkpoints trained on
  this data if redistributed — npc-v10 was; checkpoints from rebuilt datasets are clean.

## 6. craftassist_dialogue  — NL -> action-dictionary corpus (MIT)

- **Path:** `staged/craftassist/dialogue_data.tar.gz` (22,412,856 bytes ≈ 22 MB,
  downloaded 2026-07-18; S3 link verified live via HEAD, Last-Modified 2020-11-04)
- **sha256:** `0e5608d863ca868550607633f20d9fa3687e4d062a4f9cda2284260ffd4295e7`
- **Source:** https://craftassist.s3-us-west-2.amazonaws.com/pubr/dialogue_data.tar.gz
  (facebookresearch/craftassist, archived; live successor `facebookresearch/fairo`).
  Distinct from the `house_data` build corpus in §3.
- **License:** MIT.
- **Contents:** `annotated.txt` (7,486 human-labelled NL -> action-dict pairs, one
  `text|{json}` per line), `templated.txt` (800K generated pairs; 2.5M lines — the JSON
  spans multiple lines per pair), `templated_modify.txt` (100K generated MODIFY pairs),
  `greetings.json`, `short_commands.txt`. Action dicts follow the CraftAssist grammar
  (`BUILD`/`DESTROY`/`DANCE`/... with span-annotated slots). ACL 2020 paper:
  https://www.aclweb.org/anthology/2020.acl-main.427.pdf
- **Intended converter:** use the HUMAN-annotated file as the primary source — map
  CraftAssist action types onto Emil's tools (`BUILD` -> build-plan/`place_block`,
  `DESTROY` -> `mine_block`, `MOVE` -> `goto`, ...) to get human phrasing -> tool-call
  pairs; the templated 800K is generation-grammar output, useful only for cheap volume.
  Span-indexed slot values need resolving against the source text before emission.

---

## Documentation-only (identified, NOT downloaded)

- **Sweaterdog/Mindcraft-CE-cloud-logging-anonomized** (HF dataset) — 13,756 REAL
  anonymized Mindcraft agent sessions. License UNSTATED on the card — contact the author
  (Sweaterdog) and get an explicit license before any use. Do not fetch until then.
- **MineCollab trajectories** — ~16k multi-agent collaboration trajectories
  (building/cooking/crafting; the MindAgent/MineCollab line). Exact hosting (HF vs project
  release) needs one check before a fetcher entry can be written.
- **Plancraft** — MIT; pip-installable crafting eval harness + oracle trajectories
  (`pip install plancraft`). Useful as an EVAL harness and as oracle crafting traces;
  install rather than mirror.
- **Aiwensile2/Minecraft_MCQ_Datasets** (HF dataset) — Minecraft multiple-choice QA.
  Earmarked as a HELD-OUT knowledge eval (do not train on it).
- **declip/Minecraft-Server-Chat** (HF dataset) — CC0, 343 MB of real server chat. Real
  player chat voice, but needs profanity/toxicity filtering before any use; fetch later
  only if chat-voice data is wanted.

## Deliberately NOT staged (see the plan's source catalog)
- VPT / MineRL / BASALT / STEVE-1 / Optimus / GROOT / MP5 — pixel+action policies, not usable
  for a text-tool-call LLM.
- Reddit dumps — no open license.
- YouTube transcripts — derivative-copyright; write original summaries instead if a specific
  tutorial's knowledge is wanted.
