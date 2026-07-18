# inbox — drop new data here

This is a **safe staging drop-zone**. Nothing here is read or written by the
running fix-workflow or by automated ingestion until we deliberately process it.
Drop files in the matching subdir and they'll slot cleanly into the next cycle.

| Put it here | For data like… | Downstream |
| --- | --- | --- |
| `inbox/knowledge/` | Markdown docs — recipes, mob/progression guides, changelogs (MC 26.2) | RAG corpus (`data/datasets/knowledge/`) + optional knowledge-SFT |
| `inbox/qa/` | Question→answer pairs (`.json`/`.jsonl`, `{"question","answer"}`) | `build_from_knowledge_qa` SFT source |
| `inbox/scenarios/` | Decision traces — obs → ideal tool calls (`.jsonl`, one object/line) | Scenario bank (`data/datasets/scenarios/`) → SFT |
| `inbox/raw/` | Anything else / unsorted dumps | Sorted by hand into the above |

Naming: freeform, but a short topic prefix helps (e.g. `nether-brewing.md`,
`crafting-qa.jsonl`). No need to dedupe against the existing corpus — that
happens at ingest time.

**Why a separate dir:** the workflow reads `bot/src/`, `train/build_dataset.py`,
`data/datasets/`, `data/ingest/staged/`, and `data/episodes/` (read-only) and
writes only to an isolated git worktree + scratchpad. It never touches `inbox/`,
so you can add files here at any time without colliding with in-flight work.
