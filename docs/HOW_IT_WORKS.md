# URS Requirement Analysis — How It Works

A technical walkthrough of the pipeline: what each stage does, which model
performs it, and how the system is designed to scale as the requirement
library grows.

Every measurement in this document was taken on this system against real URS
documents. Figures labelled *projected* are calculated, not measured, and say
so.

---

## 1. What the application does

A supplier receives a **User Requirement Specification** (URS) from a customer
— typically 100–400 individual requirements spread across prose and dense
specification tables. Each requirement needs a response, and most of them have
been answered before, in an earlier project, in slightly different words.

The application:

1. **Extracts** individual requirements from the document.
2. **Recovers the comments** already written against them by reviewers.
3. **Matches** each requirement against two sources of prior knowledge.
4. **Splits the results** into what is already answered and what needs new work.

The value is in step 3. A reviewer should only write responses for genuinely
new requirements, not re-answer a paraphrase of something answered last year.

---

## 2. Pipeline at a glance

```
   Document (DOCX / DOC / PDF / XLSX)
              │
   ┌──────────▼──────────┐
   │  STAGE 1  Parsing   │   Docling · python-docx · Unlimited-OCR · Word COM
   └──────────┬──────────┘   → plain text, one line per paragraph / table row
              │
   ┌──────────▼──────────┐
   │  STAGE 2  Structure │   RequirementStructurer  (rules — no model)
   └──────────┬──────────┘   → requirement records + category + priority
              │
   ┌──────────▼──────────┐
   │  STAGE 3  Comments  │   OOXML comment anchors  (structural — no model)
   └──────────┬──────────┘   → comments bound to their own requirement
              │
   ┌──────────▼──────────┐
   │  STAGE 4  Embedding │   intfloat/e5-large-v2  → 1024-dim vectors
   └──────────┬──────────┘
              │
   ┌──────────▼──────────┐
   │  STAGE 5  Matching  │   Master DB (NumPy)  →  Library (pgvector HNSW)
   └──────────┬──────────┘
              │
        Three result tables
```

**Four models are involved, and each does exactly one job.** Two stages that
look like they need a model deliberately use none — see §4 and §5.

---

## 3. Stage 1 — Parsing

The parser is chosen by file type. Getting this stage right matters more than
anything downstream: **a requirement that is never read cannot be matched.**

| Input | Parser | Notes |
|---|---|---|
| `.docx`, `.xlsx` | **Docling** (default) | Structured document model |
| `.docx` | **python-docx** (fallback) | If Docling errors; ~20× faster |
| `.doc` | **Word COM** → `.docx`, then as above | Legacy OLE2 is not a ZIP |
| `.pdf` (scanned) | **Baidu Unlimited-OCR** | Vision-language model, local |

Switchable via `DOC_PARSER` in `config.py` (`docling` | `python-docx`).

### 3.1 Docling — the primary parser

[Docling](https://github.com/docling-project/docling) (v2.122.0) is IBM's
document conversion toolkit. It reads DOCX, PDF, PPTX, XLSX and HTML into a
single structured `DoclingDocument` model.

**Why it replaced python-docx.** `python-docx` exposes `doc.tables`, but that
collection **omits nested tables**, and `cell.text` does not include the
content of a table nested inside that cell. URS documents are built almost
entirely from nested specification tables, so a large fraction of the document
was silently invisible:

| Document | python-docx | Docling | Recovered |
|---|---|---|---|
| Novugen_URS IGL | 268 requirements | **365** | +36% |
| URS Coating Machine Rev 1 | 238 requirements | **331** | +39% |

Roughly **42% of body text** was being dropped before Docling.

**Why the structured model and not `export_to_markdown()`.** This is the
non-obvious part and worth a slide of its own. Docling's markdown export pads
table columns to a fixed width and packs several source rows onto one very
wide line — median ~1,200 characters, up to 10,000. That destroys
per-requirement granularity:

> markdown export → **22 requirements**
> structured model → **365 requirements**

`utils/docling_parser.py` therefore iterates `table.data.table_cells` directly,
ordering by column offset and emitting **one line per source row**, joined with
` | `. Merged cells repeat across the columns they span, so consecutive
duplicates are collapsed.

**Cost:** ~2.8 s per document versus ~0.1 s for python-docx. Worth it for a
39% recall gain on a document processed once.

### 3.2 Baidu Unlimited-OCR — scanned documents

For PDFs with no text layer, `baidu/Unlimited-OCR` (~3.34 GB, BF16) — a
vision-language model derived from DeepSeek-OCR — reads the rendered page
images.

- Pages rasterised at **300 DPI** (`UNLIMITED_OCR_DPI`)
- Prompts: `<image>document parsing.` / `<image>Multi page parsing.`
- Image modes: `base` (1024 px, no crop) or `gundam` (tiled, higher detail)
- Emits HTML tables, converted to the same `cell | cell` row format Docling
  produces, so Stage 2 needs no knowledge of which parser ran

Two engineering notes worth mentioning in a presentation:

- The upstream model file calls `.cuda()` unconditionally in 14 places. A
  shim redirects those to no-ops so it runs CPU-only.
- On CPU it must run **bfloat16**, not float32 — the model casts image tensors
  to bf16 unconditionally, so float32 raises a dtype mismatch.

**Measured throughput:** a 6-page scanned PDF took **925 s (15.4 min)** on CPU
— about **2.6 min/page**. This is the slowest stage in the system by two orders
of magnitude and is the main argument for a GPU if scanned input becomes
routine.

### 3.3 Legacy `.doc`

A `.doc` file is OLE2, not OOXML, so the ZIP-based readers return zero
characters. The file is converted to `.docx` first via **Word COM automation**
driven from PowerShell (`wdFormatDocumentDefault = 16`), then parsed normally.

---

## 4. Stage 2 — Requirement structuring (no model)

`RequirementStructurer` turns parsed text into requirement records using
**explicit rules**, not a language model. This is a deliberate design choice:
the rules are inspectable, deterministic, and free.

**Modal verbs** drive both detection and priority:

| Pattern | Priority | Confidence |
|---|---|---|
| `shall`, `must` | critical | 0.95 |
| `is/are required to` | critical | 0.93 |
| `required`, `mandatory` | high | 0.88 |
| `should` | high | 0.82 |
| `will` | medium | 0.75 |
| `may`, `optional`, `preferred` | low | 0.65 |

Specification tables rarely use "shall", so additional non-modal signals
(`SPEC_PATTERNS`) catch parameter rows — measurement ranges, tolerances,
material grades. Eleven keyword categories classify each requirement.

Length bounds filter noise: 25–1,200 characters for prose, 8 for table rows.
Row numbers and status cells (`Yes`/`No`/`N/A`) are stripped.

---

## 5. Stage 3 — Comment attribution (no model, by design)

A DOCX file records, in `word/document.xml`, the **exact run of text** each
comment covers, via `commentRangeStart` / `commentRangeEnd`. That anchor is
structural fact — the document itself states which words the author selected.

Comments are placed by that anchor **only**. Two cases:

1. **Anchor inside a requirement** — the ordinary case (78 of 97 on the test
   document).
2. **Requirement inside the anchor** — the anchor spans a table or section, so
   every requirement within it is commented (19 of 97).

Anything else is **left unattached and logged**.

### Why there is no similarity fallback

The system previously fell back to attaching an unplaceable comment to
whichever requirement scored highest semantically. On the GLATT coating URS
that fallback fired **twice and was wrong both times**. A dew-point figure
anchored to the nine-character span `"STS in °C"` scored **0.702** against
*"STS Operating temperature required"* — just over the 0.70 threshold — and was
attached there, to text its author never wrote it against.

**A wrong attribution is worse than a missing one.** A reviewer who sees a
comment believes someone wrote it about that requirement.

### Ambiguous anchors

Anchor text alone is not always unique. In the same document the anchor

> `Operating pressure required: STS Operating temperature required: STS`

occurs **twice** — once in the compressed air table, once in the chilled water
table. The comment map is keyed by anchor text, so both tables' comments merged
under one key and were attached to both rows.

The extractor now records each anchor's **position in document order** (counted
in `w:t` elements; the two above sit at tokens 3819 and 3867). An anchor text
appearing at more than one position is **skipped**, because text alone cannot
say which occurrence a comment belongs to.

**Result on the test document:**

| | Before | After |
|---|---|---|
| Anchors found | 110 | 110 |
| Comments in file | 112 | 112 |
| Attached structurally | 99 | **97** |
| Attached by guessing | 2 | **0** |
| Ambiguous, sprayed across rows | 2 | **0** |

The 97 structural attachments are unchanged. The four removed were all wrong.

---

## 6. Stage 4 — Embeddings

**Model: `intfloat/e5-large-v2`** — 335M parameters, **1024-dimensional**
output, via `sentence-transformers` 5.1.1.

E5 is an **asymmetric retrieval model**: it expects a `query:` or `passage:`
prefix, and the two occupy different regions of the vector space.

> **The single most expensive bug this project has had** was storing text with
> `"passage: "` and searching with `"query: "`. Identical text scored **0.72
> instead of 1.00** — a flat 0.28 penalty on every comparison. Both paths now
> use `"query: "`, and all stored rows were re-embedded.
>
> *Presentation point:* with an asymmetric embedding model, a prefix mismatch
> degrades silently. Nothing errors; scores are merely wrong.

**Section-number normalisation.** Leading document section numbers
(`5.4.4.13 - `, `8.2.9 `) identify where a requirement sits in one document,
not what it asks for — the same requirement carries a different prefix in every
document. Stripping them before embedding, measured on a real pair differing
only by section number:

| | Cosine | Calibrated |
|---|---|---|
| With prefixes | 0.9729 | 0.89 |
| Prefixes removed | 0.9960 | **0.98** |

100 of 331 requirements in one URS carry such a prefix. The stored and
displayed text is untouched — only the vector changes.

Embeddings are cached in memory, 20,000 entries (~4 KB each, ~80 MB).

### 6.1 Score calibration — why raw cosine is misleading

E5 packs all English text into a narrow cone. Measured over **1,770 random
requirement pairs** from this database:

| p5 | p25 | median | p75 | p95 | p99 |
|---|---|---|---|---|---|
| 0.712 | 0.739 | **0.757** | 0.777 | 0.810 | 0.846 |

Two **completely unrelated** requirements score ~0.757. Outright nonsense
("banana bread" vs "exhaust blower VFD") scores 0.687. Genuine matches score
0.92–0.99.

So the entire useful signal lives in the **top quarter** of the range, and a
"70% threshold" accepts everything — 0.70 sits *below the noise floor of the
data*. This is why an early build reported hundreds of confident matches that
were not matches at all.

`utils/similarity.py` rescales so the noise floor becomes zero:

```
calibrated = (cosine − 0.75) / (1 − 0.75)     clamped to [0, 1]
```

Validated against `all-mpnet-base-v2` (a symmetric similarity model, which
spreads scores naturally) on the same pairs:

| Pair | E5 raw | Calibrated | mpnet |
|---|---|---|---|
| "antistatic finger bags" / "spare parts" | 0.787 | 0.148 | 0.159 |
| "PQ support" / "archive backup database" | 0.773 | 0.092 | 0.183 |
| "banana bread" / "exhaust blower VFD" | 0.687 | 0.000 | −0.152 |
| archive backup / archive backup | 0.946 | 0.784 | 0.871 |
| "lock users out" / "lock the account" | 0.927 | 0.708 | 0.718 |

Calibrated scores track mpnet within ~0.02. Thresholds now mean what they look
like.

### 6.2 Semantic matching is real, not verbatim

Worth demonstrating live — these match with no shared vocabulary:

| Requirement A | Requirement B | Score |
|---|---|---|
| "easy to reach for servicing and upkeep" | "easily accessible to perform maintenance" | 0.77 |
| "automatically signed out after no activity" | "automatically log out users after a pre-determined period" | 0.60 |

**Known limitation, worth stating honestly:** embeddings do not reason about
numbers. *"6 bars"* vs *"8 bar"* scores **0.68** — high, despite being a
different specification. Numeric tolerance checking would need a separate rule
layer.

---

## 7. Stage 5 — Matching

Two sources are consulted in a fixed order. **Each requirement lands in exactly
one result table** — the layers partition, they do not double-count.

### Layer 1 — Master Database (Excel, curated)

The authoritative workbook of approved requirement/response pairs (233 rows).
Held in memory as a normalised matrix; a NumPy `matmul` shortlists the top 10,
which are then re-scored with full semantic validation.

**Threshold: 0.58** — deliberately lower than Layer 2. The workbook holds
*deviation descriptions*, not requirement text, so it is worded independently
and its scores top out at **0.73**. At 0.70 only two requirements in a
331-requirement URS matched. The 0.58–0.70 band was inspected by hand and is
genuine (inlet AHU filters, lifting device, MOC certificates); false pairs
start around 0.56.

### Layer 2 — Requirement Library (PostgreSQL + pgvector)

Every requirement previously extracted from any document. A match here means
"we answered this before, here is what we said and who said it".

- Retrieval floor: **0.30** (`POSTGRES_SEARCH_THRESHOLD`)
- Display threshold: **0.60** (`HISTORICAL_MATCH_THRESHOLD`)

0.60 rather than 0.70 so genuine paraphrases count. The 0.55–0.69 band was
inspected across a 331-requirement URS: 40 requirements, overwhelmingly the
same requirement reworded. Questionable pairs start below 0.55.

**Self-match exclusion.** `exclude_document` is applied in the SQL `WHERE`
clause — *before* `LIMIT`, not after. Filtering after `top_k` meant a document's
own rows consumed the result slots and crowded out real matches: **6 of 20**
requirements found a valid match, versus **20 of 20** once filtered in SQL.

### Result tables

| Table | Contents | Accent |
|---|---|---|
| 1 · Deviation List | Matched in the Master Database | Red |
| 2 · Historical Matches | Matched in the library ≥ 0.60 | Green |
| 3 · No Match | Needs a response written from scratch | Blue |

Table 3 deliberately shows **no** matched requirement — displaying a rejected
candidate invites it to be read as a match. All tables sort by score descending.

---

## 8. Storage

**PostgreSQL 16.10** with **pgvector 0.8.1**, database `urs_gemini`.

```sql
CREATE TABLE requirements (
    id                     serial PRIMARY KEY,
    requirement            text,
    embedding              vector(1024),
    metadata               jsonb,
    document_name          text,
    comments               text,
    matched_document_name  text,
    extraction_type        text,
    created_at             timestamp
);

CREATE INDEX requirements_embedding_hnsw
    ON requirements USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

Duplicate protection: on insert, existing requirement keys for that document
are loaded and compared on a normalised form (`\W+` stripped, lowercased), so
re-processing a document does not duplicate its rows. **Force Reprocess**
overrides this.

---

## 9. Scaling — the plan as the library grows

This is the section to expand on if the audience is technical. The question is:
**what happens at 50,000 requirements?**

### 9.1 The bottleneck is not where you would guess

Vector search was never the problem. **Master Database matching was**, because
it ran in pure Python, comparing every requirement against every row:

| | Per requirement | Per 365-req document |
|---|---|---|
| Before (Python loop) | 112 ms | 41 s |
| After (NumPy matmul + shortlist) | **7.5 ms** | **2.7 s** |

A **15× speedup**, verified to agree with the full scan on 30 of 30 test
requirements. Without it, a 50k-row master database would have taken a
**projected 2.4 hours per document**.

### 9.2 ANN index — why HNSW, not IVFFlat

Exact nearest-neighbour search is O(N) per query. At 50k rows × 1024 dims that
is 50M float operations per requirement, ×365 requirements per document. An
**approximate nearest neighbour (ANN)** index is required.

pgvector offers two. This system originally used **IVFFlat** and now uses
**HNSW**.

**IVFFlat** partitions vectors into `lists` clusters and probes only `probes`
of them. Cheap to build, small on disk — but **recall depends entirely on
`probes`**, and the default is 1:

> Measured: IVFFlat with `probes = 1` returned **60.8% recall**.
> Nearly two in five genuine matches were never retrieved.

That is invisible in the UI. A missed match looks exactly like a requirement
with no prior answer, so the system silently under-reports.

**HNSW** (Hierarchical Navigable Small World) builds a multi-layer navigable
graph. Search enters at a sparse top layer, greedily descends to the nearest
node, and refines through progressively denser layers — **O(log N)** expected
rather than O(N).

> Measured: HNSW returned **distances identical to exact search on 40 of 40**
> test queries.

**Current parameters**

| Parameter | Value | Meaning |
|---|---|---|
| `m` | 16 | Edges per node per layer. Higher = better recall, more memory |
| `ef_construction` | 64 | Candidate list at build. Higher = better graph, slower build |
| `ef_search` | **200** | Candidate list at query. Set per session before every search |
| operator class | `vector_cosine_ops` | Cosine distance (`<=>`) |

`ef_search` is set explicitly on each connection (`SET hnsw.ef_search`)
rather than left at the default of 40 — the default trades away recall the
system cannot afford, and this is the single knob to turn if recall ever looks
soft.

### 9.3 Projected behaviour at scale

| Library size | Exact search | HNSW (projected) | Index memory (projected) |
|---|---|---|---|
| 1,000 | ~2 ms | ~1 ms | ~4 MB |
| 10,000 | ~20 ms | ~1.5 ms | ~42 MB |
| **50,000** | ~100 ms | **~2 ms** | **~210 MB** |
| 500,000 | ~1 s | ~3 ms | ~2.1 GB |

Memory is dominated by the vectors themselves: 1024 dims × 4 bytes = **4 KB per
vector**. The HNSW graph adds roughly `m × 2 × 4` = 128 bytes per vector, under
4% overhead.

At 50k the whole index is ~210 MB — comfortably resident in RAM on any server.
**Vector search is not the scaling risk.**

### 9.4 What actually needs attention as it grows

In the order it will bite:

1. **Master Database load time.** The Excel workbook is embedded in full on
   startup and disk-cached (cache key includes the embedding scheme, so it
   invalidates correctly when the model or prefix changes). Beyond roughly
   **10,000 rows** this should move into PostgreSQL with its own HNSW index
   rather than a NumPy matrix.

2. **Index build memory.** HNSW build is much faster when the graph fits in
   `maintenance_work_mem`. For 50k rows, raise it to **≥ 512 MB** before
   creating the index, or the build spills and slows dramatically.

3. **Filtered search.** `exclude_document` filters inside the SQL query. With a
   *highly* selective filter, an HNSW scan can fail to find enough candidates
   and degrade. pgvector 0.8 added **iterative index scans**
   (`hnsw.iterative_scan = relaxed_order`) for exactly this — the mitigation to
   enable if filtered queries start returning short.

4. **Embedding throughput, not search.** Embedding is ~15 ms per requirement on
   CPU. At 365 requirements per document that is ~5 s — already larger than the
   search cost, and it grows linearly with intake. GPU inference or batching is
   the lever here.

5. **Storage size.** 50k × 4 KB ≈ 200 MB of vectors plus text and JSONB. If
   this becomes a concern, pgvector's **`halfvec`** (16-bit) halves vector
   storage with negligible recall loss at 1024 dims.

### 9.5 Summary of the scaling position

- **Search:** solved. HNSW is O(log N) and verified lossless at current scale.
- **Master DB:** solved to ~10k rows; migration path to pgvector is clear.
- **Embedding:** linear in intake; GPU is the lever if it matters.
- **Recall:** the parameter to guard is `ef_search`, not the algorithm choice.

---

## 10. Model summary

| Stage | Model / method | Type | Runs |
|---|---|---|---|
| Parse DOCX/XLSX | **Docling** 2.122.0 | Document converter | Local |
| Parse DOCX (fallback) | **python-docx** | XML reader | Local |
| Convert `.doc` | **Word COM** | Office automation | Local |
| Parse scanned PDF | **baidu/Unlimited-OCR** | Vision-language, 3.34 GB BF16 | Local |
| Structure requirements | **RequirementStructurer** | Rules / regex | — |
| Attribute comments | **OOXML comment anchors** | Structural | — |
| Embed text | **intfloat/e5-large-v2** | 335M params, 1024-dim | Local |
| Index & search | **pgvector HNSW** | ANN graph index | PostgreSQL |
| Calibrate scores | **`utils/similarity.py`** | Linear rescale | — |

**No external API is called and no data leaves the machine.** Every model runs
locally.

---

## 11. Configuration reference

All values are environment-overridable via `.env`; defaults live in
`config.py`.

| Setting | Default | Purpose |
|---|---|---|
| `DOC_PARSER` | `docling` | `docling` or `python-docx` |
| `UNLIMITED_OCR_DPI` | `300` | PDF rasterisation resolution |
| `UNLIMITED_OCR_IMAGE_MODE` | `base` | `base` or `gundam` (tiled) |
| `MASTER_DB_THRESHOLD` | `0.58` | Table 1 acceptance |
| `HISTORICAL_MATCH_THRESHOLD` | `0.60` | Table 2 acceptance |
| `POSTGRES_SEARCH_THRESHOLD` | `0.30` | Retrieval floor |
| `SIMILARITY_FLOOR` | `0.75` | Calibration noise floor |
| `HNSW_EF_SEARCH` | `200` | ANN search breadth |
| `EMBEDDING_CACHE_SIZE` | `20000` | In-memory embedding cache |

There is deliberately **no comment-similarity threshold** — comments are placed
by their anchor alone (§5).

---

## 12. Design principles

Three decisions that shaped the system, each worth a sentence in a
presentation:

1. **Structural fact beats inference.** Where the document states something —
   which text a comment covers, which cell a row belongs to — that is used
   directly. Models are reserved for the one question structure cannot answer:
   *do these two differently-worded requirements mean the same thing?*

2. **A wrong answer is worse than no answer.** A missing comment is a gap a
   reviewer can see. A wrongly attached comment is misinformation they will act
   on. The same reasoning removed the rejected candidate from Table 3.

3. **Thresholds must be measured, not assumed.** Every threshold here was set
   by inspecting the band around it on real documents. "70% sounds strict" was
   wrong by a wide margin — 0.70 raw cosine sits *below the noise floor* of the
   embedding model.
