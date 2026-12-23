# Project Hula — Custom Training & Holdout Data Plan

> **Goal:** Build three clean, reproducible datasets from `~/Projects` to pair with the 55B-token **Proof-Pile-2** corpus already on `popos:~/Projects/trainingdata`, then transfer them to `popos` for Project Hula's 1–2 hour looped-transformer training runs on the RTX 5070 Ti.

---

## 1. Dataset Overview (Three Tracks)

| Track | Output Directory (on `popos`) | Purpose | Estimated Scale | Contamination Risk |
|---|---|---|---|---|
| **A. Pre-2025 Native Holdout** | `trainingdata/hula_custom/holdout_native/` | Pure human-written (pre-2025) Sledge code for **zero-contamination** perplexity, FIM, and loop-depth evaluation | ~1.5–2.5M tokens (~1,200+ files) | **None** (never trained on; pre-AI era; private) |
| **B. Code-Heavy Pretraining Corpus** | `trainingdata/hula_custom/code_corpus/` | Strictly source code (+ LaTeX/Lean) for pretraining / mid-training / annealing alongside Proof-Pile-2 (`pico-sdk` capped at ~4M tokens) | **~65–70M tokens** (~10M 2025+ Sledge code + ~55–60M permissive OSS code) | Low (filtered to permissive OSS + 2025+ Sledge projects) |
| **C. Docs & Design Notes Corpus** | `trainingdata/hula_custom/docs_corpus/` | Separate Markdown/README/design-doc dataset from 2025+ Sledge projects & permissive OSS (kept independent of Track B so mixing weight is configurable) | ~10–15M tokens | Low (excludes Track A docs, `abstract-writer` fiction, `HP2/`, secrets) |

> **Deferred for later (outside this plan):** Domain-specific Tool-Calling SFT (`sork-experience/logs` + `sledge-eval` schemas/expansion) will be revisited in a separate follow-up once base/mid-training experiments are running.

---

## 2. Track A: Pre-2025 Native Sledge Code (Holdout Only)

**Rule:** Strictly **never included in any training split**. Only projects written by you prior to 2025, with any accidentally nested third-party clones/tarballs stripped out.

### Included Sources (Verified Native Pre-2025)
- **`workspace/`** (2012–2015) — Java algorithms, data structures, Clue game, simulated annealing (~92K tokens)
- **`clojurePractice/`** (2015–2017) — `clojure-noob`, `euler`, `exorcismio`, `fwpd`, `gold-viewer`, `hello-world`, `luminustest`, `problems99`, `schemescope`, `wonderland-clojure-katas` (**exclude** nested `riemann/` and `mesomatic/`)
- **`rustprojects/`** (2015–2019) — `embed`, `graph-probs`, `grep_sledge`, `guessing_game`, `helloworld`, `matasanocrypto`, `philosopers`, `pingcap`, `shorten-sledgn`, `sorter` (**exclude** nested `rust-by-example/`)
- **`portfolio/`** (2016–2018) — Java/Clojure/JS/Vue/Python ingredients-lister & personal site (~109K tokens)
- **`mason/`** (2016–2018) — Django/JS voting & music apps (~58K tokens)
- **`longestpalindromesubsequence.java`** (2015) & **`second.py`** (2024)
- **Native pre-2025 repos inside `Archive/`:**
  - Confirmed Sledge git repos: `Grafana-demo`, `SmarterTechnology-screen`, `nidhogger`, `orgtool_old`, `quicksortjs`, `gold-viewer`, `linkerd-demo-ll` (user scripts/manifests only — **exclude** vendored Go/K8s/Linkerd deps!)
  - Native folders: `Archive/CSCI474-Cryptography` (C/C++), `Archive/stockfighter` (Java/Haskell/Scala), `Archive/sparkfun` (Java/Scala), `Archive/jstockblaster` (Java), `Archive/sorgs` (Java), `Archive/archiver-project` (Python), `Archive/hunting` (Python), `Archive/test-djangoapps` (Python), `Archive/MailProject`, `Archive/canaryconsultant`, `Archive/bitmaker`, `Archive/examplenode`, `Archive/fruition-demos`, `Archive/ruby_shortener`, `Archive/GuavaLabs`, `Archive/seattledatingpics`, `Archive/elixirfun`, `Archive/websites/{find-looks,printbae,share-mail}`, `Archive/cryptopay/{linkpay,seviisign}` (**exclude** `metamask/`), `Archive/haskellclass/{cis197,my-project,NICTACourse}` (**exclude** `graphql-engine/`), `Archive/scala-proj/crawler` (**exclude** `squbs/`), plus pre-2025 scripts in `python/` and `Archive/c/`

### Explicitly Excluded from Track A (Not Native Sledge Code)
These showed pre-2025 timestamps in `Archive/` but are third-party OSS repos, tarballs, or caches:
- `Archive/drone_pathing/` (`ExpressLRS`, `PX4-Autopilot`, `cartographer`, `edgetx`)
- `Archive/src/` (Go `$GOPATH/src`: `github.com`, `golang.org`, `gopkg.in`)
- `Archive/fldigi-4.2.03/`, `Archive/m17/`, `Archive/krakensdr/`, `Archive/radioconda/` (ham/SDR OSS)
- `Archive/spark-1.6.1-bin-hadoop2.6/`, `Archive/react-15.0.1/` (release tarballs)
- `Archive/twitter-export/` (personal social export, not code)

### Holdout Evaluation Uses
1. **Cross-entropy / Perplexity** per language (Java, Clojure, Rust, Python, JS/TS, C/C++, Scala, Haskell).
2. **Fill-in-the-Middle (FIM)** and **multi-file context recall** to test whether additional transformer loop iterations improve structural code reasoning on unseen human code.

---

## 3. Track B: Code-Heavy Pretraining Corpus (Source Code Only)

Strictly **source code (+ LaTeX/Lean)** — Markdown/READMEs/design docs are routed to **Track C** (`docs_corpus/`). Designed to be mixed with Proof-Pile-2 (or used standalone for fast code-only experiments), split into two cleanly tagged sub-corpora (`meta.source` = `"sledge_2025plus"` vs. `"oss_permissive"`) so Hula's dataloader can adjust mixing weights dynamically.

### B1. Sledge 2025–2026 Projects (~10M code tokens)

| Project | Languages | Approx. Code Tokens | Inclusion Notes |
|---|---|---:|---|
| `abstract-writer/` | Rust, Python, JS/TS, HTML/CSS | ~3.1M | Include code in `online-reader` (code only), `paper-writer`, `online-books`, `online-writer`, `book-rating-system`, `jobserver`, `plot-analyzer`. **Exclude** 30 GB `online-reader/content`, generated fiction corpora, `desktop-writer` bundled env, `.sqlite3`, `secrets.env`. |
| `superconductors-project/` | Python, LaTeX, Lean, Shell | ~2.2M | High synergy with Proof-Pile-2! Include `superconductors/`, `superconductors-calculations/`, `superconductors-drafts/`, and the 6 `.lean` files in `superconductor-lean/`. **Exclude** `.lake/` (6.7 GB), `superconductors_data/`, `.zip` archives. |
| `Websites/` | HTML/CSS, Rust, Shell | ~820K | Include source/templates. **Exclude** `blackforesthandyman/.env` & `secrets.md`, binary images. |
| `ai-detector/` | LaTeX | ~650K | Verify whether `.tex` files are clean math/paper sources (not raw scrape dumps) before including. |
| `Pause/` | Swift, Rust, Kotlin | ~620K | Include `PauseTiles`, `PauseTileComposer`, `PauseLibraryReader` code. **Exclude** videos/images/Archive duplicates (`Archive/Pause Tiles`). |
| `Archive/sledgeworx-migration/`, `Archive/cloudbachelor/` | Python, HTML/CSS, Java, JS | ~1.1M | Deduplicate against `Websites/`. |
| `kardashev3/`, `open-online-writer/`, `fastradiobursts/`, `weather_station/`, `utmostapp/`, `billionaire_game/`, `agenthive/`, `llms/sledge-eval/`, `lewisclark/`, `sork-experience/`, `Trenchlight/`, `voice_mcp/`, `orgtool/`, `starsector_mod/`, `stiffness_review/`, `networktracker/`, `greasemonkey2/`, `wifi-analyzer/`, `notes-exporter/`, `convex_hulls/`, `hackrf/`, `agent-marketplace/` | Python, Rust, Swift, GDScript, Java, Go, C, JS/TS, Shell | ~1.5M | Include clean source code. In `weather_station/`, **exclude** `old_c-pi-weather/arm-toolchain*` and cloned `weather-station/`. In `sledge-eval/`, **exclude** `tests/test_data/*.json` and `reports/` to preserve `sledge-eval` benchmarks for future evals. |

> **Note on `Archive/compile_pi/` (~26.8M tokens):** This looks like a Pi/Linux build tree or SDK rather than hand-written code; inspect or exclude by default so it doesn't swamp the corpus with C boilerplate.

### B2. Permissive Open-Source Code Already on Disk (~55–60M tokens after `pico-sdk` cap)

Only repositories with verified **permissive licenses** (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `ISC`, `Unlicense`).

| Repository | License | Languages | Approx. Tokens |
|---|---|---|---:|
| `pico/pico-sdk` & `pico/pico-examples` | BSD-3-Clause | C/C++, Python | **Capped at 4M** *(raw ~26.2M; drop auto-generated hardware register headers & downsample)* |
| `Archive/kubernetes` | Apache-2.0 | Go, Shell | ~11.5M |
| `Archive/flink` | Apache-2.0 | Java, Scala, JS | ~6.0M |
| `Archive/spark` | Apache-2.0 | Scala, Java, Python | ~5.3M |
| `rea` | MIT | TypeScript, Python | ~4.0M |
| `Reference_Repositories/tinygrad` | MIT | Python, C/C++ | ~3.7M |
| `llms/llama.cpp` | MIT | C/C++, Python, TS | ~3.2M |
| `Archive/kafka` | Apache-2.0 | Java, Scala, Python | ~2.2M |
| `Archive/akka` | Apache-2.0 | Scala, Java | ~1.7M |
| `Archive/docker` | Apache-2.0 | Go, Shell, C | ~1.7M |
| `oaustegard-claude-skills` | MIT | Python, JS | ~1.5M |
| `Reference_Repositories/bruno` | MIT | JS/TS | ~1.4M |
| `security/strix` | Apache-2.0 | Python, Go, TS | ~1.0M |
| `Reference_Repositories/hugo-publish` | MIT | TypeScript, Rust | ~1.0M |
| `plc/autofactory-bench` | Apache-2.0 | Python, Shell, JS | ~1.0M |
| `Archive/grpc-java` | BSD-3-Clause | Java, C/C++ | ~0.9M |
| `Archive/etcd` | Apache-2.0 | Go, Shell | ~0.9M |
| `Archive/bevy` | MIT/Apache-2.0 | Rust | ~0.8M |
| `Archive/druid` | Apache-2.0 | Rust | ~0.6M |
| `Reference_Repositories/textual` | MIT | Python, TS | ~0.6M |
| `Archive/dropwizard`, `Archive/linkerd`, `Archive/xi-mac`, `Reference_Repositories/seastar`, `Archive/great-tables`, `Archive/java-docs-samples`, `Archive/kestrel`, `Archive/getting-started-java`, `Archive/hbc`, `cloud-vision`, `Archive/Auto_Jobs_Applier_AIHawk` | MIT / Apache-2.0 | Java, Scala, Rust, Swift, C++, Python | ~2.4M |

> **Confirmed Language Balance Rule:** `pico-sdk` is **capped at ~4M tokens** (prioritizing `pico-examples` + core C/C++ library code while excluding auto-generated `hardware_regs` / `hardware_structs` headers) so embedded C headers don't overwhelm Python, Rust, Go, and TypeScript.

### Explicitly Excluded from Track B (Copyleft, Unknown License, Copyrighted)
- **Copyleft (GPL / LGPL / EPL):** `Reference_Repositories/crawl` (GPL-2.0), `Reference_Repositories/wsjtx-2.6.1` (GPL-3.0), `Archive/dji-firmware-tools` (GPL-3.0), `Archive/zeromq-4.1.4` (GPL-3.0), `Archive/jeromq` (GPL-3.0), `riemann` (EPL)
- **Unverified / Non-standard License:** `Archive/pkg`, `Archive/cncf`, `Reference_Repositories/openldap-2.6.2`, `Reference_Repositories/PLFM_RADAR`, `Reference_Repositories/claudautonomous`, `Archive/zguide`, `Archive/sidekiq`, `llms/meta-sam`, `llms/sam-audio` (check license before ever adding)
- **Copyrighted / Personal:** `HP2/` (Harry Potter text), `Archive/twitter-export/`, `abstract-writer` generated novels

---

## 4. Track C: Project Docs & Design Notes Corpus (`docs_corpus/`)

Kept completely separate from Track B so you can train pure-code runs or blend technical prose/documentation at any chosen ratio.

### Included Sources
- **C1 (`sledge_docs_2025plus`):** `.md`, `.rst`, and `.txt` READMEs, architecture docs, plans, `CLAUDE.md` files, and technical notes from the **2025–2026 Sledge projects** in Track B1.
- **C2 (`oss_permissive_docs`):** `.md` / `.rst` documentation from the **permissive OSS repos** in Track B2 (`kubernetes`, `flink`, `spark`, `tinygrad`, `llama.cpp`, `bevy`, `textual`, `bruno`, `etcd`, etc.).

### Explicitly Excluded from Track C
- All docs from **Track A (pre-2025 holdout)** repos (preventing any indirect hint leakage about holdout repos).
- Generated fiction / novels / book content (`abstract-writer/online-reader/content`, `abstract-writer/fantasy-writer`, `abstract-writer/online-books`, `billionaire_game` narrative prose).
- `HP2/` (copyrighted book text), `Archive/twitter-export/`, `secrets.md`, and any file containing secrets/credentials.
- Changelogs, auto-generated API dumps, and files `> 250 KB` or `< 100 bytes`.

---

## 5. Data Format, Hygiene & Deduplication

### File Format (Tracks A, B & C)
Match **Proof-Pile-2** exactly so Hula's existing `test_dataloader.py` / SentencePiece `tokenizer.model` can read it without a new loader:
- **Compression:** Zstandard JSON Lines (`.jsonl.zst`), ~50–100 MB uncompressed per shard.
- **Row schema:**
  ```json
  {
    "text": "# repo: sledge-eval\n# file: src/sledge_eval/evaluator.py\n# lang: Python\n\n...",
    "meta": {
      "track": "code_corpus",
      "source": "sledge_2025plus",
      "repo": "sledge-eval",
      "license": "MIT",
      "lang": "Python",
      "files": ["src/sledge_eval/evaluator.py"],
      "bytes": 12480,
      "sha256": "..."
    }
  }
  ```
- **Repo-level packing (optional toggle):** Group files within the same directory/repo together (sorted by path, separated by `# file: ...` headers) up to ~16K–32K chars per document. This specifically benefits **looped transformers**, which shine on cross-file / long-range dependencies.

### Security & Quality Filtering Pipeline
1. **Path/Dir Blocklist:** `.git`, `node_modules`, `target`, `.venv`/`venv`, `__pycache__`, `dist`, `build`, `.next`, `.lake`, `Pods`, `vendor`, `site-packages`, `arm-toolchain*`, lockfiles (`Cargo.lock`, `uv.lock`, `package-lock.json`), minified bundles (`*.min.js`, `*.bundle.js`).
2. **Secret File Blocklist:** Drop all `.env*`, `*secret*`, `*credential*`, `*.pem`, `*.key`, `*.p12`, `*.sqlite3`, `*.db`, `deploy/secrets*.sh` (catches `hula/secrets.env`, `abstract-writer/secrets.env`, `Websites/blackforesthandyman/.env` & `secrets.md`, `clojurePractice/riemann/.../cakey.pem`, etc.).
3. **Regex Secret & PII Scrubbing:** Scan every surviving file for high-entropy tokens and known prefixes (`sk-`, `sk-or-v1-`, `ghp_`, `AIza`, `AKIA`, `BEGIN PRIVATE KEY`, bearer tokens, hardcoded passwords). **Drop or redact** any matching file and log it in a review report.
4. **Quality Filters:**
   - UTF-8 decodable, no null bytes.
   - File size: `100 bytes` to `250 KB`.
   - Max line length `< 1,000 chars` (drops auto-generated single-line dumps / base64 blobs).
   - Alphanumeric ratio & average line length sanity checks.
5. **Deduplication:**
   - **Exact SHA-256** deduplication across all files (eliminates `Archive/` vs. active copies like `Pause` / `sork-experience` / `orgtool`).
   - **Cross-split decontamination:** Compute exact + 13-gram/MinHash overlap between Track A (Holdout) and Track B (Train); remove any matching file from Track B so Track A remains 100% unseen.

---

## 6. Target Layout & Transfer to `popos`

Build and audit all shards locally in a staging directory (e.g., `~/Projects/hula/data_build/out/`), run automated QA + secret audit reports, then copy cleanly to `popos`:

```text
popos:~/Projects/trainingdata/
├── proof-pile-2/                  # Existing 55B tokens (48 GB)
└── hula_custom/                   # New (~80–120 MB compressed total)
    ├── MANIFEST.json              # Exact repo list, licenses, token counts, SHA256s
    ├── audit_report.md            # Filtered files, redacted hits, dedup stats
    ├── holdout_native/            # Track A (pre-2025 native Sledge code)
    │   └── holdout_000.jsonl.zst
    ├── code_corpus/               # Track B (strictly source code + LaTeX/Lean)
    │   ├── sledge_2025plus_000.jsonl.zst
    │   └── oss_permissive_000..NNN.jsonl.zst
    └── docs_corpus/               # Track C (separate Markdown/README/design docs)
        ├── sledge_docs_000.jsonl.zst
        └── oss_docs_000..NNN.jsonl.zst
```

**Transfer command (after local verification):**
```bash
rsync -avh --progress ~/Projects/hula/data_build/out/ popos:~/Projects/trainingdata/hula_custom/
```

---

## 7. Implementation Roadmap

1. **Phase 1 — Finalize Manifest & Config (`hula/data_build/manifest.yaml`)**
   - Lock in exact include/exclude lists for Track A (pre-2025 holdout), Track B (2025+ Sledge + permissive OSS code, `pico-sdk` capped at ~4M tokens), and Track C (docs corpus).
2. **Phase 2 — Build & Run Corpus Exporter (`hula/data_build/build_corpus.py`)**
   - Implement secret scanner, quality filters, `pico-sdk` cap/register-header filter, exact + cross-split dedup (decontaminating Track B & Track C against Track A), repo-level packing, `.jsonl.zst` sharding, and exact token counting.
   - Generate `MANIFEST.json` and `audit_report.md`, and spot-check sampled records from each track.
3. **Phase 3 — Sync to `popos` & Verify with Dataloader**
   - `rsync` to `popos:~/Projects/trainingdata/hula_custom/`, verify checksums, and run a smoke test through Hula's dataloader.

---

## 8. Decisions Status

- [x] **`pico-sdk` capping:** **Confirmed** — cap at ~4M tokens (excluding auto-generated register headers).
- [x] **Docs/Markdown separation:** **Confirmed** — split into dedicated **Track C (`docs_corpus/`)**; Track B stays strictly source code (+ LaTeX/Lean).
- [x] **Tool-Calling SFT:** **Dropped for now** — deferred to a separate later effort.
- [ ] **Final sanity check before Phase 1:** Confirm `popos` SSH alias is ready and whether any 2024 boundary projects (`Archive/cloudbachelor`, `starsector_mod`) should go into Track A (holdout) vs. Track B (train).
