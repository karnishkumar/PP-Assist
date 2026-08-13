# CLAUDE.md — PP-Assist

Living context and spec for this repository. Update it whenever a build phase completes or a
design decision changes, so a future session can resume without re-reading everything.

---

## 1. Project overview

**PP-Assist** is a privacy-preserving interface that sits between a user and an LLM. For each
natural-language query it:

1. **Detects** sensitive spans (PII, quasi-identifiers) in real time.
2. **Scores** the resulting privacy risk on a 0–100 scale, with an explainable per-span breakdown.
3. **Suggests** safe reformulations (redact / pseudonymize / generalize / remove).
4. **Sanitizes** the query and forwards *only* the sanitized text to the LLM.
5. **Re-hydrates** the response locally using a placeholder mapping that never leaves the machine.
6. **Logs** every stage for quantitative research evaluation.

This is an **MSc dissertation artifact**. The evaluation must be defensible: reproducible runs,
pinned dependencies, honest reporting of negative or weak results.

### Core invariants

- The placeholder→original `mapping` is **local-only**. It is never sent to a provider, never
  logged to a remote service, never returned by a public API endpoint.
- Only `sanitized_query` crosses the network boundary to an LLM.
- `Span` offsets are half-open indices into the *original* query: `raw_query[start:end] == text`.

---

## 2. Module boundaries

`ppassist/` is the **pure-Python, UI-agnostic core**. It must never import from `backend/` or
`frontend/`, and must never depend on a web framework. Dependencies flow one way:
`backend` → `ppassist`, never the reverse.

| Module | Responsibility | Must not |
| --- | --- | --- |
| `ppassist/config.py` | Typed settings via pydantic-settings, loaded from `.env`. Single `get_settings()` accessor. | Read `os.environ` elsewhere in the codebase. |
| `ppassist/types.py` | Core data models: `Span`, `DetectionResult`, `RiskScore`, `Reformulation`, `PipelineResult`. Also `EntityLabel`, the canonical entity vocabulary detectors normalise to. | Import spaCy, Presidio, LLM SDKs, or anything heavy. Stdlib + pydantic only. |
| `ppassist/data_gen/` | Seeded synthetic corpus generation and the **gold** risk rubric. Ground truth for evaluating detection and scoring. Also `enron_loader.py`, the real-text (Enron) evaluation pipeline: sample/clean/annotate real emails and load a human-annotated subset back in the synthetic schema (§18). | Import `detection` or `scoring` — that would make the evaluation circular. `enron_loader`'s candidate pre-fill therefore takes an **injected** provider; the detector-backed one lives in `scripts/build_enron_eval.py`, not here. |
| `ppassist/detection/` | Raw query → `DetectionResult`. Regex, postcode-anchored address assembly, Presidio/spaCy NER, an optional fine-tuned token classifier (`trained_ner.py`) and an optional LLM layer, each stamping its own `detector` name on every span; `detector_mode` selects the stack. | Score risk or rewrite text. |
| `ppassist/scoring/` | `DetectionResult` → `RiskScore`. Entity weights, co-occurrence factors, category thresholds. | Detect entities, mutate the query, or import `data_gen.risk_rubric` — the rubric is what scoring is measured against. |
| `ppassist/reformulation/` | Spans → `Reformulation`s → sanitized text + mapping + local re-hydration. Faker seeded from `SEED`. | Persist anything, import `detection` or `data_gen`, or call an LLM outside the opt-in `llm_rewrite` layer. |
| `ppassist/llm/` | Provider-agnostic client protocol; OpenAI, Ollama and canned-mock implementations, with retries, timeouts and a typed error taxonomy. | See the mapping, import from any other `ppassist` sub-package, or let a vendor exception escape. |
| `ppassist/pipeline.py` | Orchestration: `run_pipeline()` / `Pipeline`, per-stage timing, the boundary check, and the `privacy_on=False` baseline control. The only module that decides what leaves the machine. | Contain detection, scoring or policy logic, or swallow a detection error. |
| `ppassist/logging_store/` | SQLite persistence of `PipelineResult` + timing/config metadata, the `LOG_RAW_QUERIES` redaction modes, and erasure by session (`store.py`); plus the anonymous, withdrawable `study_events` table and its `STUDY_RAW_QUERIES` hash/omit redaction (`study.py`). Named `logging_store` to avoid shadowing stdlib `logging`. | Contain analysis logic — that belongs in `eval/` and `scripts/analyze_study.py`. Grow a `mapping` column, or a plaintext-query column on `study_events`. |
| `ppassist/model_training/` | **Optional, opt-in.** Fine-tunes a compact token classifier to detect sensitive spans: `labels.py` (the BIO scheme), `prepare_data.py` (corpus → tokenizer-aligned BIO `DatasetDict`, with a pure, testable sub-word aligner), `train.py` (HF `Trainer`, early-stop on val F1), `evaluate_model.py` (seqeval P/R/F1 + the honest synthetic→real gap). Heavy deps (`torch`/`transformers`/`datasets`/`seqeval`) live in `requirements-train.txt` and are imported **lazily**, so the core artifact and the offline suite never load them. | Fine-tune the generative chat model — GPT/LLaMA stay as-is. Import `backend`/`frontend`. Train on the test split. Import from `eval/`. |
| `backend/` | FastAPI app: thin HTTP adapter over the core, server-side pseudonym sessions, and the study endpoints (consent, event, CSV export, participant withdrawal). Owns its own `ApiSettings`, because a CORS origin list in `ppassist/config.py` would make the core's settings describe a server it must not know exists — and because settings there change *results* and are recorded per logged row, while these do not and are not. | Contain pipeline logic, return the mapping, or recompute study telemetry the interface measured. |
| `frontend/` | React + Vite + TypeScript UI: live risk meter, span highlighting with per-entity explanations, reformulation review, the Protected/Baseline condition switch, and the first-run study consent gate. Hand-written wire types, and one module that owns every network call. | Talk to an LLM directly, hold a provider credential, duplicate a policy table the core owns, or collect a name or any identifier for a study participant beyond the random `participant_id`. |
| `eval/` | Evaluation harness: the metric modules (detection, risk, calibration, leakage, utility, Pareto), `error_analysis.py` (the mechanical failure taxonomy), `limitations.py` (the generated evidence document, the one module that reads results instead of measuring), the span matcher, the shared seeded bootstrap in `stats.py`, the deterministic CSV/figure writers, and `run_all` with its provenance header and `summary.md`. Reads the committed corpus JSONL directly. | Be imported by `ppassist/`. Import `data_gen` — it reads the built corpus file, not the generator, so the yardstick is not the thing that made it. Tune anything, or feed a number back into the engine. Let `limitations.py` recompute a figure rather than quote one — a second implementation could disagree with the first. |
| `scripts/` | Command-line entry points, plus the two modules that are real logic rather than wrappers: `study_stats.py` (the study's paired within-subject statistics) and `thematic.py` (codebook, thematic coding, Cohen's kappa), both imported by `analyze_study.py` and unit-tested directly. An explicit package, not a namespace one. | Be imported by `ppassist/`, `backend/` or `eval/` — this is the seam that may depend on them, never the reverse. Hold a measured engine number: a benchmark here regenerates a table, it never feeds one back. |

---

## 3. Tech stack

| Layer | Choice |
| --- | --- |
| Language | Python 3.11+ (verified on **3.12.13**, macOS arm64) |
| API | FastAPI + uvicorn |
| Frontend | React + Vite |
| Detection | Microsoft Presidio (analyzer + anonymizer), spaCy `en_core_web_lg` |
| Custom detector (optional) | HuggingFace Transformers token classification (`roberta-base`), PyTorch, seqeval — pinned in `requirements-train.txt`, not the core |
| Synthetic data | Faker (seeded) |
| LLM | OpenAI SDK (hosted) and Ollama via httpx (local) |
| Config | pydantic v2 + pydantic-settings + python-dotenv |
| Storage | SQLite (stdlib `sqlite3`) |
| Analysis | pandas, numpy, scikit-learn |
| Figures | matplotlib, seaborn |
| Tests | pytest |

`en_core_web_lg` is **not** a pip dependency — install it with
`python -m spacy download en_core_web_lg` (verified at 3.8.0).

---

## 4. Coding rules

1. **Fully typed.** Every function, method and attribute is annotated. `from __future__ import
   annotations` at the top of each module. Code should pass `mypy --strict` (config in
   `pyproject.toml`).
2. **Docstrings everywhere.** NumPy style. Every public module, class and function explains what
   it does and why; document parameters and return values, not just signatures.
3. **NO fabricated data.** Never invent benchmark numbers, dataset statistics, citations, or
   evaluation results. If something has not been measured, say so. If a dataset is synthetic,
   label it synthetic and record how it was generated. Results reported in the dissertation must
   be regenerable from `eval/` on a clean checkout.
4. **Deterministic.** All randomness derives from the single global `SEED` in settings (default
   42) — Faker, sampling, shuffles, train/test splits. No unseeded `random`/`numpy.random` calls.
   Two runs with the same config and input must produce identical output.
5. **Each module independently testable.** No module reaches into another's internals. Detectors,
   scorers and reformulators are injected, not hard-wired, so each can be unit-tested in
   isolation with no network access. LLM calls are mocked in tests; the suite must pass offline
   and with no API key set.
6. **Small, honest commits.** No dead code, no commented-out blocks, no speculative abstractions.
7. **Pin dependencies.** New packages go into `requirements.txt` with an exact version that has
   been installed and verified locally.

---

## 5. Build phases

Progress checklist. Update as phases complete.

- [x] **Phase 0 — Scaffold.** Directory structure, `pyproject.toml` (editable `ppassist`), pinned
  `requirements.txt`, `.env.example`, `README.md`, this file, core `types.py`, `config.py`,
  venv + spaCy model installed, smoke tests green. **DONE.**
- [x] **Phase 1 — Synthetic corpus.** `ppassist/data_gen/`: seeded generator producing
  span-labelled queries across 13 entity types, the deterministic gold risk rubric, a build CLI
  writing `data/synthetic_{train,test}.jsonl` + `data/sample_preview.md`, and an unimplemented
  `enron_loader` placeholder. 42 tests. **DONE.**
  - *Deferred from the original phase-1 sketch:* a global `seed_everything()` helper and logging
    setup were **not** built. Determinism is currently achieved by passing `SEED` explicitly
    (`SyntheticQueryGenerator(seed=...)`, defaulting to `get_settings().seed`), which is
    sufficient while nothing uses global numpy/sklearn RNG state. Revisit when phase 10
    introduces sampling and train/test splits in `eval/`.
- [x] **Phase 2 — Detection.** `ppassist/detection/`: `Detector` protocol, pattern layer (regex +
  Luhn/mod-97/NI-prefix validation), postcode-anchored address-assembly layer, Presidio layer
  over spaCy `en_core_web_lg` with a custom UK NI recogniser, fail-open LLM semantic layer, and
  priority-based overlap resolution in `merge.py`. `detect(text, use_semantic=False)` is the
  entry point. 121 tests; `scripts/benchmark_detection.py` regenerates the numbers in §8.
  **DONE.** *(The address layer was added after phase 3, once the scoring benchmark showed the
  `ADDRESS` recall gap was the largest single source of downward risk bias.)*
- [x] **Phase 3 — Scoring.** `ppassist/scoring/`: `weights.py` holding every constant plus the
  tunable `ScoringConfig`, and `scorer.py` implementing the noisy-OR aggregation, linkage rules,
  an optional density term, per-span attribution and category banding.
  `score_detection(detection)` / `explain_risk(detection)` are the entry points. 46 tests plus
  4 doctests; `scripts/benchmark_scoring.py` regenerates the numbers in §9. **DONE.**
- [x] **Phase 4 — Reformulation.** `ppassist/reformulation/`: `strategies.py` holding the five
  strategies plus optional `DP_NUMERIC`, the generalisation and pseudonym tables, the policy map
  and the `ReformulationSession` that makes rewriting consistent and reversible; `sanitizer.py`
  assembling the sanitized query, checking its preconditions and postcondition, and re-hydrating
  responses; `llm_rewrite.py`, an opt-in whole-query rewriter whose output is verified locally
  and accepted all-or-nothing. `sanitize(text, detection, policy=...)` and
  `de_pseudonymize(response, mapping)` are the entry points. 72 tests plus 10 doctests;
  `scripts/benchmark_reformulation.py` regenerates the numbers in §10. **DONE.**
- [x] **Phase 5 — LLM clients and pipeline.** `ppassist/llm/`: `LLMClient` protocol
  (`complete` / `complete_json` / `describe`), a `BaseClient` owning retries and the one-shot JSON
  repair, OpenAI and Ollama backends, a canned `MockClient` selectable as `LLM_PROVIDER=mock`, a
  four-class error taxonomy whose `retryable` flag is the retry decision, `get_client()` — which
  the phase-2 semantic layer and the phase-4 rewriter were already written against — and
  `get_raw_text_client()`, the gate the two of them go through instead.
  `ppassist/pipeline.py`: `run_pipeline()` / `Pipeline`, per-stage timing, the boundary check, and
  the `privacy_on=False` baseline control. 107 tests plus 6 doctests;
  `scripts/benchmark_pipeline.py` regenerates the numbers in §11. **DONE.**
- [x] **Phase 6 — Logging store.** `ppassist/logging_store/`: `schema.py` holding the one-table DDL
  and a `PRAGMA user_version` migration step, and `store.py` implementing `LogStore` —
  `record` / `get` / `by_session` / `count` / `delete_session` / `to_dataframe`, the three
  `LOG_RAW_QUERIES` redaction modes, and `run_metadata()` stamped on every row. 42 tests plus 1
  doctest. **DONE.**
- [x] **Phase 7 — Pipeline orchestration.** Delivered early, in phase 5: `ppassist/pipeline.py`,
  `run_pipeline()` / `Pipeline`, end-to-end tests with an injected `MockClient`. Kept as its own
  numbered phase so the checklist matches the original plan rather than being quietly renumbered.
  **DONE (in phase 5).**
- [x] **Phase 8 — Backend API.** `backend/`: `app.py` (`create_app()`, the five routes, the
  lifespan, the CORS policy and the error handler), `schemas.py` (request/response bodies written
  out field by field), `sessions.py` (bounded in-memory pseudonym sessions), `settings.py`
  (`ApiSettings`). 52 tests plus 1 doctest; `scripts/run_backend.sh` serves it. **DONE.**
- [x] **Phase 9 — Frontend.** `frontend/`: React 19 + Vite + TypeScript. `api/types.ts` and
  `api/client.ts` (hand-written wire types and the only module that touches the network),
  `lib/` (`segments`, `entities`, `risk`, `strategies` — the pure logic, tested directly),
  `hooks/` (`useDebouncedValue`, `useRemote`), and eight components. 81 frontend tests
  (vitest + jsdom) plus 15 Python wire-contract tests; `scripts/run_frontend.sh` serves it.
  **DONE.** *(Requested as "phase 7"; it is phase 9 in this checklist. Numbering follows the
  plan rather than the order things were asked for, as with phases 7 and 8.)*
- [x] **Phase 10 — Evaluation and write-up.** `eval/`: `corpus.py` (one shared detection pass),
  `matching.py` (one-to-one IoU span assignment + type-confusion split), `report.py`
  (deterministic CSV/figure writers), and four evaluations — `detection_eval` (P/R/F1 at IoU and
  exact, confusion matrix, per-mistake error listings, F1 bar chart), `risk_eval` (predicted-vs-gold
  error, bias, scatter + calibration), `leakage_eval` (baseline vs protected, whole-value *and*
  token bounds), `utility_eval` (TF-IDF/embedding retention with floor and background arms, and an
  opt-in gated LLM-as-judge) — plus `run_all.py` writing `eval/results/summary.md` with a
  provenance header. 34 tests; every CSV and figure is byte-identical run to run.
  **DONE.** *(Requested as "phase 8"; it is phase 10 in this checklist. Numbering follows the plan,
  as with phases 7, 8 and 9.)*
- [x] **Phase 11 — Usability-study instrumentation.** `ppassist/logging_store/study.py`
  (`StudyStore`, `StudyEvent`/`StudyRecord`, the `study_events` table added at schema version 2,
  and the `STUDY_RAW_QUERIES` hash/omit redaction — no `plain`), four backend routes
  (`POST /study/consent`, `POST /study/event`, `GET /export/study.csv`, `DELETE /participant/{id}`),
  a frontend consent gate that mints an anonymous `participant_id` and blocks the app until consent,
  per-task telemetry (completion, condition, edits, time-on-task, suggestion acceptance,
  risk-before-send) recorded on send, a *Withdraw from the study* control, and
  `scripts/analyze_study.py` (completion rate, per-condition means, acceptance rate, two figures).
  30 new Python tests + 19 new frontend tests. **DONE.** *(Requested as "phase 9"; it is phase 11
  here, as with 7–10. No usability study has been run — this is the instrument, not a finding; see
  §15 and `docs/limitations.md` §12.)*
- [x] **Phase 12 — Finalization for a reproducible artifact.** Tooling, documentation, and **one
  real reproducibility fix**. A `Makefile` (`setup`, `gen-data`, `run-backend`, `run-frontend`,
  `eval`, `test`, `lint`, `study`, `clean`) and `scripts/test.sh` (ruff → mypy → pytest+doctests →
  frontend typecheck+vitest, `--python-only` to skip the frontend) wrap the documented commands so
  `make <target>` and the README cannot drift. Confirming "the corpus regenerates from a clean
  checkout" surfaced a genuine bug: `_date_of_birth` read the wall clock via Faker, so the corpus
  drifted a day per day and no longer matched the committed files — fixed by anchoring to
  `DOB_REFERENCE_DATE` (see §7), which reproduces the committed corpus **byte-for-byte** and moves no
  measured number. `tests/test_reproducibility.py` pins the compositions the unit tests did not
  reach (build-CLI byte-identity, the CLI default seed being the configured `SEED`, end-to-end
  pipeline determinism in both arms) and `test_data_gen.py` gains the corpus-regenerates-identically
  and DOB-window guards; the README gains an Architecture section, a `make` quick-reference, a
  Reproducibility section, and an inline *Limitations & scope* note citing `docs/limitations.md`. 6
  new Python tests (**609** total). **DONE.** *(Requested as "phase 10"; it is phase 12 here, as with
  7–11.)*
- [x] **Phase 13 — Custom detection model.** `ppassist/model_training/`: `labels.py` (the BIO
  scheme), `prepare_data.py` (corpus → tokenizer-aligned BIO `DatasetDict`, with a pure, doctested
  sub-word aligner and seeded adversarial augmentation), `train.py` (HF `Trainer`, early-stop on
  val F1, saves best model + tokenizer + label map), `evaluate_model.py` (seqeval P/R/F1 per type +
  the honest synthetic→real notes); plus `detection/trained_ner.py` behind `detector_mode` in
  `{regex, presidio, trained, ensemble}` (default `presidio`, so no committed number moves), the
  optional pinned `requirements-train.txt`, and `models/` gitignored. **The generative chat model
  is not fine-tuned** — only this detector is. One real short run (`roberta-base`, CPU, 2 epochs)
  reaches **0.997** micro-F1 on the synthetic test split, which is template memorisation on
  self-authored data, not a real-world result — the synthetic→real gap is left **unmeasured** (no
  annotated real-text set exists; phase 14 later added the pipeline to build one, but no human has
  annotated it) rather than faked. In
  `ensemble` the trained layer supplies the first-ever detector for `MEDICAL_CONDITION`, the single
  gap §8–§10 collapse onto. 15 new tests + 1 doctest (**625** total); heavy deps import lazily so
  the core suite stays offline and extras-free. See §17. **DONE.** *(Requested as "phase 11"; it is
  phase 13 here, as with 7–12.)*
- [x] **Phase 14 — Real-text (Enron) evaluation pipeline.** `ppassist/data_gen/enron_loader.py`
  (was a deliberate `NotImplementedError`): seeded, deterministic sampling of cleaned Enron message
  bodies (`sample_documents`), an **unlabelled** realistic-text product for qualitative/robustness
  review (`EnronDocument`, no gold labels by design), a **hand-annotatable** subset
  (`build_annotation_template`) whose machine-suggested `candidate_spans` are kept strictly apart
  from empty human-confirmed `spans`, and `load_annotated` — which reads confirmed spans only,
  computes `gold_risk` from the rubric, and returns `SyntheticExample`s so `eval.corpus.load_split`
  reuses the file **unchanged**. Plus `scripts/build_enron_eval.py` (`build`/`finalize`, where the
  injected detector-backed candidate provider lives, preserving the `data_gen`→`detection`
  boundary), an `enron_corpus_path` setting, `data/enron/` gitignored, and a `make enron-eval`
  target. **No annotation is fabricated** — the template's human spans are empty and
  `download_enron` is never called implicitly, so the synthetic→real gap stays honestly
  **unmeasured** until a human annotates the subset under ethics approval. 18 new tests (**643**
  total); the suite still makes no network call and needs no corpus (tiny fake maildir fixtures).
  See §18. **DONE.** *(Requested as "phase 12"; it is phase 14 here, as with 7–13. This is the
  instrument, not a finding — the same distinction as phases 11 and 13.)*
- [x] **Phase 15 — Baselines, ablations and the comparison.** `eval/baselines.py` (five swappable
  conditions **B0**–**B4** from no protection to the full trained stack, an injectable `LayerFactory`
  that builds each layer once and reports its availability, `run_condition` producing per-example
  records, and `bootstrap_ci` — a seeded percentile bootstrap that resamples the *test set*),
  `eval/compare_all.py` (runs B0–B4 across detection F1, leakage reduction and utility retention, each
  with a 95% CI, writing `baseline_comparison.csv`, a grouped bar chart, and a commentary generated
  from the numbers) and `eval/ablation.py` (each detection layer's **marginal** P/R/F1 and
  leakage-reduction contribution with a *paired* bootstrap, plus the risk-score co-occurrence
  multiplier on-vs-off against gold risk). Measured once on the committed 150-query test split — B3
  reproduces §8/§14 (F1 **0.875**, leak **0.941**) and end-to-end co-occurrence-on reproduces §9 (MAE
  **4.43**, bias **−2.34**), which are cross-checks by construction; **B4 reaches 1.000 leakage
  reduction because the trained layer closes the `MEDICAL_CONDITION` gap** §8–§10 collapse onto. 14
  new tests + 1 doctest (**658** total); the suite stays offline (cheap layer stand-ins) and no number
  feeds back into the engine. See §19. **DONE.** *(Requested as "phase 13"; it is phase 15 here, as
  with 7–14.)*
- [x] **Phase 16 — Adversarial robustness suite.** `eval/adversarial.py`: a segment-based
  perturbation engine that rewrites each labelled example into a human-readable but harder-to-detect
  twin **while keeping every gold offset valid by construction** (offsets are recomputed from the
  reassembled text, never searched for), across seven attacks — spaced/punctuated numbers,
  leetspeak, Unicode homoglyphs, entity-split-across-a-clause, indirect/relational references, typos
  and casing, and a benign-distractor false-positive probe. It runs the phase-15 conditions B0–B4
  over the clean and adversarial sets and reports **F1 degradation per attack** (paired bootstrap
  CI) as `adversarial_degradation.csv` + an attack×condition heatmap, a companion FP probe
  (`adversarial_false_positives.csv`) on the clean queries, and a generated `adversarial_notes.md`
  reasoning from the numbers about which attack breaks which layer. Measured once on the committed
  150-query test split (trained model present, semantic genuinely inactive): the honest, non-obvious
  findings are that **structure attacks hit the deterministic layer hardest** (clause-split ΔF1
  **+0.280** on B1) while **content attacks hit the NER/learned layers and barely touch the regex**
  (leetspeak **+0.011** B1 vs **+0.381** B4; relational **+0.000** B1 vs **+0.298** B2), that **the
  strongest clean detector degrades most under leetspeak and over-fires most on bait** (B4 induced
  **+1.130** FP/query) — the counterweight to §19's "B4 wins" — and that **relational is the row the
  suite cannot settle** because the only layer that could recover it (semantic) is inactive offline.
  17 new tests (**675** total); offline (segment edits + stub factory), byte-identical run to run, no
  number feeds back into the engine and `detector_mode` stays `presidio`. See §20. **DONE.**
  *(Requested as "phase 14"; it is phase 16 here, as with 7–15.)*
- [x] **Phase 17 — Calibration, the privacy–utility frontier, and intervals everywhere.**
  `eval/stats.py` (the shared seeded bootstrap, moved verbatim out of `eval/baselines.py`, which
  re-exports it, plus `format_ci`), `eval/calibration.py` (reliability diagram binned **by prediction**,
  ECE, MCE, a Brier-style squared error, the signed gap and a verdict generated from the numbers, over
  the `oracle` and `end-to-end` arms) and `eval/pareto.py` (a six-rung policy ladder from
  `credentials` to `redact+dp`, privacy against utility, Pareto dominance, a stated knee rule and a
  generated recommendation note). **95% bootstrap intervals were added to every headline metric
  repo-wide** — detection F1, risk MAE/RMSE, leakage reduction, utility retention — living in the
  headline and `summary.md` so no committed CSV changed shape; `run_all` now writes six sections.
  Measured once on the committed 150-query test split: end-to-end **ECE 3.36** `[1.84, 5.05]` with the
  signed gap **−2.34** reproducing §9's bias exactly (a cross-check by construction), and the
  non-obvious findings that **ECE < MAE** (the meter's shape beats its per-query accuracy), that
  **miscalibration sits in the middle of the dial** (worst bin −11.08 at 60–70; ≈0 at 80–100), and that
  **privacy is coverage-bound, not strategy-bound** — all four full-coverage policies tie at **0.941**,
  so the shipped default is "dominated" only by 0.030 of a *lexical* proxy whose intervals overlap.
  8 new tests + 3 doctests (**696** total); byte-identical run to run (PNGs included), offline, and no
  number feeds back into the engine — `detector_mode` stays `presidio` and `DEFAULT_POLICY` is
  untouched. See §21. **DONE.** *(Requested as "phase 15"; it is phase 17 here, as with 7–16.)*
- [x] **Phase 18 — Mixed-methods study analysis.** `scripts/study_stats.py` (the paired
  within-subject comparison: a *reported* Shapiro–Wilk check that selects Wilcoxon signed-rank or the
  paired t-test by a rule declared before the data, branch-matched effect sizes — rank-biserial *r* and
  Cohen's *d_z* — with bootstrap intervals from the same `eval.stats` bootstrap the engine harness uses,
  Holm–Bonferroni across the four measures, and `power_note`, which states the minimum detectable
  effect and the exact test's own p-value floor), `scripts/thematic.py` (a codebook, transcript
  segmentation, per-code Cohen's kappa over the units *both* coders reviewed, theme frequencies, and an
  `init_workspace` that writes an **empty** codebook and a coding sheet assigning no codes), and
  `scripts/analyze_study.py` extended to orchestrate all of it, add the per-participant difference and
  theme-frequency figures, and write `study_results.json` — one synthesis file carrying provenance and
  generated caveats. The honest, structural findings: **the instrument cannot measure per-participant
  leakage at all**, because §15's guarantee is that the study log has no column for the query, so the
  measure is the meter's own estimate and is labelled as such everywhere it appears; and **below six
  pairs the exact signed-rank test cannot reach p < .05 whatever the effect** (2/2ⁿ), which turns "no
  significant difference" into "this design could not have found one". Fixed one real pre-existing
  defect: `study_summary.json` emitted a bare `NaN` — invalid JSON — whenever an arm had no data. 41 new
  tests + 4 doctests (**737** total), every participant, transcript and code constructed inline; `scipy`
  pinned as a direct dependency and `scripts/` made a real package. No engine number moves. See §22.
  **DONE.** *(Requested as "phase 16"; it is phase 18 here, as with 7–17.)*
- [x] **Phase 19 — Systematic error analysis and the generated limitations document.**
  `eval/error_analysis.py`: every detection error sorted into a labelled taxonomy of failure modes by
  a **priority ladder of mechanical rules over observable evidence** — overlap with a gold span, how
  many predictions landed on it, the `detector` each span stamps itself with, whether the corpus ever
  labels the predicted type — first match wins, so the modes *partition* the errors and a share means
  something. Layer responsibility is measured, not assumed: a false positive carries its detector's own
  stamp, and a miss is attributed through a **coverage map built from `eval/corpus.detect_split_by_layer`**,
  a new per-layer pass added because `merge_spans` keeps one span per region and reading capability off
  the merged answer would credit whichever layer won the overlap and erase the rest. That pass also makes
  one further mode observable — `lost_in_merge`, a span a layer *did* find that the merged answer does
  not contain — the only mode that indicts the engine's own overlap resolution rather than a detector.
  Writes `failure_taxonomy.csv`, `failure_instances.csv` (every error with its evidence columns, so the
  classification is auditable rather than believed), `failure_modes.png` and `failure_taxonomy.md` with
  real snippets per mode. Plus `eval/limitations.py`, which **measures nothing**: it reads the harness's
  own CSVs and quotes them at the precision they were written, so it cannot disagree with the tables it
  summarises, and reports a figure only when the file behind it exists — a missing source names the
  command that would produce it, never an estimate. Six limitations, each with its number, its source
  file, what it does *not* establish and what would close it. The non-obvious findings: **half the
  engine's false positives (23 of 48) are `fragment_of_gold`** — pieces of a real sensitive entity, so
  precision *understates* what the engine achieves in disclosure terms; **`pattern_miss` reads zero**,
  so not one miss is attributable to a published-format rule failing — the deterministic layers never
  lost a value they were written to catch, and the whole miss budget is `MEDICAL_CONDITION` 16, `ORG` 13,
  `DATE_OF_BIRTH` 4, `PERSON` 3, `PHONE` 2; **`spurious_elsewhere`, the catch-all rung, also reads
  zero**, so every false positive has a named mechanism rather than falling through unexplained; and
  **`lost_in_merge` read 1**, a real defect class found by measurement
  (Presidio over-extended an ORG across an NI number, merge correctly preferred the validated identifier
  and discarded the ORG *whole* rather than trimming it) — **phase 20 then fixed it, and the mode now
  reads 0**. 15 new tests + 2 doctests (**754** total);
  every artifact byte-identical run to run (PNG included), offline, and no number feeds back into the
  engine. See §23. **DONE.** *(Requested as "phase 17"; it is phase 19 here, as with 7–18. This
  completes the distinction pack — phases 15–19: baselines and ablations, adversarial robustness,
  calibration and the Pareto frontier, mixed-methods study analysis, and this.)*
- [x] **Phase 20 — Acting on the error analysis: merge truncation.** The one phase whose purpose is
  to *fix* something a previous phase measured, rather than to measure something new.
  `merge._truncate_to_remainder` gives a span that loses overlap resolution its longest stretch of
  characters that no winner covers, trimmed to alphanumeric boundaries, instead of discarding it
  whole; the arbitration rule itself (specificity outranks confidence) is untouched, a nested or
  exactly-coincident loser still has no remainder, and confidence is not reduced. This closes
  `lost_in_merge`, the one failure mode in §23's taxonomy that indicted the engine's own overlap
  resolution rather than a detector — it now reads **0**, and the mode is kept so the zero can be
  read. **Every committed number was re-measured and re-reported, including the ones that got
  worse**: leakage 21 → **20** of 339 whole values, ORG residue 3 → **2**, coverage 0.853 →
  **0.855**, band agreement 0.873 → **0.880**, risk MAE 4.49 → **4.43** at bias −2.43 → **−2.34**,
  ECE 3.42 → **3.36**; against strict detection F1 0.803 → **0.799**, IoU F1 0.876 → **0.875**,
  false positives 46 → **48**, and one query now refused where none was before (a truncated span is
  a shorter string, so it recurs unflagged more often). **The asymmetry is the finding**: a change
  that takes a sensitive value off the wire can lower a strict span metric, because strict matching
  scores the recovered `Gray-Armstrong: NI` against gold `Gray-Armstrong` as an error. Trimming that
  trailing `NI` would require knowing it is a label prefix — fitting to the corpus — and is not
  done. 10 new tests + 1 doctest (**767** total); every artifact still byte-identical run to run
  (23 CSVs/PNGs verified across two runs), offline, and `detector_mode` still defaults to
  `presidio`. See §8 (the rule), §23 (the mode that found it), and §10/§11/§14 (the trade).

---

## 6. Environment notes

- **The project was developed on macOS and now runs on Windows; both are supported.** The corpus
  regenerates byte-for-byte on each — §7's date-of-birth facts (the wall clock *and* the host
  removed from the generator) are what guarantee that, and the md5s there hold on both. The
  original macOS checkout sat under a directory containing spaces, which is why the launchers quote
  defensively; keep quoting paths regardless, since a Windows checkout can just as easily land
  under one.
- The venv lives at `.venv/`. On this machine it is **Python 3.12.10** on Windows; the macOS venv
  was 3.12.13 via `uv`. The supported window is 3.11–3.13 — 3.14 is too new for the spaCy/Presidio
  wheel set (§16 records how that bound was verified against PyPI rather than assumed).
- **Run tests with `.venv\Scripts\python.exe -m pytest` on Windows, `.venv/bin/python -m pytest`
  elsewhere** (or activate the venv first). The `Makefile` picks the right one from `$(OS)`. The
  full gate is `.\scripts\test.ps1` on Windows and `./scripts/test.sh` (or `make test`) elsewhere —
  neither `make` nor `bash` is installed on Windows by default, so the `.ps1` mirrors are the
  supported path there rather than a convenience.
- **Git: branch `main`, remote `origin` at `https://github.com/karnishkumar/PP-Assist.git`.** The
  history was reset and is now a **single commit**, so the per-phase commits the original plan
  called for no longer exist — `53fa8e9` (phase 0) and everything after it are gone. **§5's
  checklist is therefore the only record of what landed when**, which raises its importance rather
  than lowering it: do not send a future session to `git log` for the build history, and keep the
  checklist current when a phase completes.
- `.claude/settings.local.json` is machine-local and git-ignored in-repo, so the exclusion does
  not depend on a developer's global gitignore.

---

## 7. Synthetic corpus and gold rubric

Regenerate (byte-identical for a given seed on any day — see the DOB-anchoring fact below;
`data/synthetic_train.jsonl` is md5 `769c2afe0079c86f3af47a32f7a32898`, `synthetic_test.jsonl`
`68a1aa8f1a2368b70b0f0ec7dc171afd`, and `test_committed_corpus_regenerates_byte_identically`
asserts it):

```
python -m ppassist.data_gen.build_dataset --train 500 --test 150
```

Current committed corpus: **500 train / 150 test**, seed 42 (test stream uses seed + 100000).
Splits are disjoint by text and the CLI fails rather than emitting an overlap. 1151 labelled
spans in train, all 13 entity types present, exactly 15.0% clean, gold risk mean 35.4 / max 94.3.

### On-disk shape

One JSON object per line: `{"id", "text", "spans": [{"start","end","entity_type","value"}], "gold_risk"}`.

### Facts a future session must not re-derive

- **Offsets are computed during template assembly, never searched for.** Using `str.find` would
  mislabel any repeated value. `SyntheticExample` enforces `text[start:end] == value` as a
  validator, so a malformed example cannot be constructed. Keep it that way.
- **`LabeledSpan` ≠ `types.Span`.** Ground truth has no `detector`/`confidence` because it is
  known, not predicted. Phase 2 will need an explicit conversion to compare the two.
- **`EntityType` is a closed enum**, unlike the free-string `entity_type` on `Span`. Detector
  output must stay open; ground truth must be closed or precision/recall are undefined.
- **`DENSITY_MIX` is an exact quota, not a sampling probability.** An earlier draft sampled per
  example and de-duplicated, which let the clean share decay with corpus size (12.0% at n=500,
  3.5% at n=8000, against a 15% target) and would have confounded false-positive rates measured
  on clean text. Bands now fill exact quotas and raise if their template space is too small.
- **Faker's `en_GB` `ssn()` is not a valid NI generator** — it emitted `ZZ341928T`, and both the
  `ZZ` prefix and `T` suffix are unissued. `_uk_ni_number()` implements the published format
  instead. Faker's `credit_card_number()` *is* Luhn-valid and `iban()` *is* mod-97 valid; both
  are asserted in tests.
- **Dates of birth are anchored to a fixed reference date, not to `today` — do not revert this.**
  Faker's `date_of_birth()` measures its age window back from `datetime.now()`, so with the seed
  fixed the *age* reproduces but the *absolute* date drifts one day per calendar day. The committed
  corpus was built on 2026-07-22; by 2026-07-23 a fresh `build_dataset` differed on exactly the 89
  train / 23 test lines carrying a `DATE_OF_BIRTH` (every non-date field was untouched), silently
  breaking rule 4. `_date_of_birth` now mirrors Faker's own algorithm (same seeded `date_time_ad`
  draw, same `change_year` bounds) but anchors the window to `DOB_REFERENCE_DATE = 2026-07-22` — the
  build date, chosen so the fix reproduces the committed files **byte-for-byte** rather than
  re-rolling every DOB and forcing an eval re-run. Changing that constant re-rolls every
  `DATE_OF_BIRTH` (and nothing else) and would require regenerating the corpus and re-running every
  evaluation. The internal `from faker.providers.date_time import change_year` import is deliberate:
  it is what guarantees byte-fidelity, and Faker is pinned so the internal name is stable.
  `test_committed_corpus_regenerates_byte_identically` and
  `test_dates_of_birth_fall_in_the_anchored_age_window` pin it.
- **The DOB draw is performed in `generator.py`, not delegated to `fake.date_time_ad`, because
  Faker's own draw depends on the operating system — do not "simplify" it back.** Faker defines
  `_rand_seconds` **twice** and picks between them with `platform.system() == "Windows"`:
  `random.randint` on Windows, `random.uniform` everywhere else (`faker/providers/date_time/__init__.py`,
  and the comment there says it is emulating Windows' one-second clock precision). The two consume the
  Mersenne Twister differently, so **the same seed produced a different date of birth on Windows than
  on macOS** — and because `generate()` rejects duplicate texts and retries, one differing value
  cascaded into different template choices downstream. Measured, not estimated: regenerating the
  committed 500-row train split on Windows rewrote **241 of the 500 rows** and moved the
  `DATE_OF_BIRTH` count from 89 to 82. `_date_of_birth` now does the `timegm` conversion and the
  `uniform` draw itself — the non-Windows branch, i.e. the one the committed corpus was built with —
  so the corpus regenerates **byte-for-byte on every platform**, and the md5s in this section hold on
  Windows as well as macOS. This was found by running the suite on Windows for the first time; the
  clock fix above removed the *wall clock* from the generator, and this removes the *host* from it,
  which is what rule 4 ("two runs with the same config and input must produce identical output")
  actually requires. Nothing else in the generator touches the platform, and no other field moved.
- **Clean templates deliberately contain no proper nouns**, so anything a detector flags there is
  unambiguously a false positive.

### Honesty constraints on the rubric

The weights in `risk_rubric.py` are **researcher-assigned priors, not empirically estimated**.
They encode a defensible ordering informed by the UK GDPR special-category distinction and the
re-identification literature, but they are not measured, validated or optimal. Any result
computed against `gold_risk` must state this as a limitation. Do not describe them as derived
from data, and do not tune them to make phase 3 scoring look better — that would make the
evaluation circular.

`enron_loader.py` is now a real pipeline (phase 14, §18), no longer a `NotImplementedError`. It
still cannot silently pull real personal data into the project: the corpus is never fetched
implicitly (`download_enron` is opt-in and never auto-called), every derived file is git-ignored,
and the module imports no detector, so the ground-truth generator stays independent of the thing
it measures. The labelling-circularity question its old docstring raised is handled structurally —
machine-suggested `candidate_spans` are kept separate from human-confirmed `spans` and are never
ground truth — but the pipeline is an *instrument*: no human has annotated a set, so no number is
measured on real text yet.

---

## 8. Detection engine

Entry point: `detect(text, use_semantic=False) -> DetectionResult`. Five layers, each
independently testable and injectable via `detect(..., detectors=[...])`.

| Layer | Covers | Confidence |
| --- | --- | --- |
| `pattern` | EMAIL, PHONE, CREDIT_CARD (Luhn), UK_NI_NUMBER (prefix rules), IBAN (mod-97), IP_ADDRESS, PASSPORT (context-gated), DATE / DATE_OF_BIRTH (context-gated), FINANCIAL_AMOUNT | 0.80–0.97 |
| `address` | ADDRESS, assembled by walking left from a UK postcode to the premises line | 0.85 flat |
| `presidio` | PERSON, ORG, LOCATION→ADDRESS, DATE_TIME→DATE, plus built-ins and a custom UK NI recogniser | Presidio score, ≥ `DEFAULT_MIN_SCORE` 0.4 |
| `semantic` | Relational/implicit disclosure. Off by default, fail-open, and unavailable unless `ALLOW_RAW_QUERY_TO_PROVIDER` is set | 0.55 flat |
| `merge` | Overlap resolution, de-duplication, positional sort | — |

### Measured baseline

Regenerate with `python scripts/benchmark_detection.py` (150-query test split, seed 42):

| Configuration | Strict P | Strict R | Strict F1 | Relaxed R | FPs on clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| pattern only | 0.975 | 0.463 | 0.628 | 0.463 | 0 / 23 |
| address only | 1.000 | 0.074 | 0.137 | 0.074 | 0 / 23 |
| presidio only | 0.581 | 0.593 | 0.587 | 0.696 | 6 / 23 |
| ablation: no address layer | 0.667 | 0.737 | 0.700 | 0.841 | 6 / 23 |
| **full engine** | **0.788** | **0.811** | **0.799** | **0.894** | 6 / 23 |

Strict requires exact gold offsets *and* label; relaxed requires the label and any character
overlap. ~12 ms/query, of which the address layer is under 0.1 ms. **These are measured, not
estimated.** The sample is 150 queries of synthetic template-generated text — small, and not
evidence of real-world performance.

Before merge learned to truncate a losing span (phase 20, below) the same table read strict
0.795 / 0.811 / **0.803** and relaxed 0.891 at the full engine. Strict F1 fell by 0.004 and
relaxed recall rose by 0.003 because the recovered spans overlap gold without matching its
edges — see the truncation fact below, and §10/§11 for the leakage figures that moved the other
way.

Per type, strict recall is 1.000 for every checksum-validated identifier (EMAIL, UK_NI_NUMBER,
IBAN, IP_ADDRESS, PASSPORT, CREDIT_CARD, FINANCIAL_AMOUNT) and 1.000 for ADDRESS, then 0.920
PHONE, 0.826 DATE_OF_BIRTH, 0.735 PERSON, 0.467 ORG, **0.000 MEDICAL_CONDITION**.

### Facts a future session must not re-derive

- **The multi-layer design is justified by measurement, not assertion.** The full engine's F1
  (0.799) beats every single layer and the no-address ablation (0.700). Pattern-only precision is
  0.975 against Presidio's 0.586 — the layers genuinely fail differently. Every layer stamps its
  name on its spans and can be removed from the stack, so a layer's contribution is always a
  measured difference rather than a claim.
- **The address layer wins its conflicts through `merge`, not through its confidence.** It
  stamps 0.85, exactly what Presidio gives a spaCy `PERSON`, and relies on `SPECIFICITY` ranking
  `ADDRESS` (70) above `PERSON` (50) and `ORG` (40). Raising the confidence to force the
  outcome would have hidden the argument and would have misrepresented an assembled span as
  better evidenced than a validated one. `test_address_beats_a_presidio_person_reading` pins the
  mechanism by asserting the confidences are equal.
- **The address walk stops at the premises line, and that rule is what keeps it honest.** A
  British address is `premises, [street,] [locality,] post town postcode`; read backwards, the
  premises line is the last to consume and is identifiable by a leading number or a sub-building
  word (`Flat`, `Studio`, …). Without that stop rule the walk would keep eating capitalised
  comma-separated chunks and swallow a name sitting in front of the address. Pinned by
  `test_address_layer_stops_before_a_preceding_name`.
- **`ADDRESS` strict recall was 0.000 before the address layer, and the fix was not span
  widening.** Gold labels a whole postal address as one span; Presidio has no address entity and
  emits fragments (`ORGANIZATION` for a building name, `PERSON` for a street, `LOCATION` for a
  town), which strict scoring counts as zero. The layer was developed against hand-written
  sentences and the **train** split, and the test split was scored once afterwards with nothing
  changed in response — the protocol matters because an address rule is far easier to overfit
  than a checksum. Strict recall is now 1.000 on both splits with zero false positives from the
  layer, but that is recall on Faker `en_GB` addresses, which are uniformly well formed. It is
  **not** evidence about real addresses, and the layer is UK-only: it recognises no other
  country's postal code.
- **`MEDICAL_CONDITION` has no detector by design.** The only cheap pattern approach is a
  gazetteer, and the corpus's conditions come from `MEDICAL_CONDITIONS` in `data_gen/generator.py`
  — a gazetteer built from that list would score ~1.0 by construction and measure nothing. This
  belongs to the semantic layer. A test pins the absence so adding one has to be deliberate.
- **Merge ranks generic labels last, ahead of confidence.** Presidio scored the tail of a phone
  number as `DATE_TIME` at 0.85, which on a confidence-first ranking beat the pattern layer's
  correct `PHONE` at 0.80 and replaced a right 14-character answer with a wrong 7-character one.
  Cross-detector confidences are **not calibrated against each other**, so a generic claim must
  never displace a specific one on a score difference. `_priority` in `merge.py` encodes this.
- **A losing span is truncated to the characters no winner claimed, not discarded whole — and
  the arbitration rule above is untouched by that.** The error analysis (§23) found
  `lost_in_merge`, a mode in which a layer detected a real entity and overlap resolution then
  erased it: on `test-00085` Presidio read `Gray-Armstrong: NI SM768154C` as one over-extended
  `ORG`, the pattern layer's validated `UK_NI_NUMBER` rightly won the digits they shared, and
  the organisation name went into the bin with it. `_truncate_to_remainder` now gives each loser
  back its longest stretch that no winner covers, trimmed to alphanumeric boundaries so the
  punctuation at the cut is not flagged; a nested or exactly-coincident loser still has no
  remainder and is still dropped. **Confidence is deliberately not reduced** — truncation removes
  characters another layer explained better, not the evidence for the entity, and a reduced score
  would be uninterpretable downstream given the layers are not calibrated against each other. The
  measured trade is in §10 and §11: leakage 21 → 20 of 339 whole values and ORG residue 3 → 2,
  against strict F1 0.803 → 0.799, because a recovered span's edges are approximate
  (`Gray-Armstrong: NI` against gold `Gray-Armstrong`). Trimming that trailing `NI` would require
  knowing it is a label prefix, which is fitting to the corpus and is not done.
- **`EntityLabel` (types.py) and `EntityType` (data_gen) are linked by a test, not an import.**
  Detection must not depend on the corpus generator. `EntityLabel` adds exactly one member with
  no gold counterpart, `DATE`, for a date with no evidence it is a birth date.
- **`luhn_is_valid` exists twice on purpose** — in `detection/pattern.py` and
  `data_gen/generator.py`. If detection imported the generator's validator, a bug in it would be
  invisible: the generator would emit a malformed card and the detector would accept it. A test
  cross-checks the two implementations on every corpus card.
- **Presidio needs a score threshold.** It emitted `US_DRIVER_LICENSE` at 0.01 and
  `US_BANK_NUMBER` at 0.05 on a phone fragment. The threshold is on *score*, not entity type, so
  no recogniser is disabled.
- **Unmapped Presidio labels pass through verbatim** (`URL`, `NRP`, `CRYPTO`). Dropping them
  would understate what the engine detected; `merge` ranks them with the generics.
- **The semantic layer never receives offsets from the model.** It asks for an exact quote and
  locates it locally, discarding quotes absent from the query — which rejects hallucinations for
  free. Unlike the corpus generator, finding *all* occurrences is correct here: a detector that
  flagged only the first mention of a name would leak the second.
- **The semantic layer sends the raw, unsanitized query to a provider.** Unavoidable — it cannot
  judge sensitivity without reading the text — but it means enabling it moves the network
  boundary in front of detection. Off by default; a deployment enabling it should use a local
  model. This is the one place the "only sanitized text crosses the network" invariant is
  knowingly relaxed, and it must be stated in the dissertation. Since the phase-5 review it takes
  **two** deliberate acts to run: `use_semantic=True` *and* `ALLOW_RAW_QUERY_TO_PROVIDER=true`.
  The second exists because this layer fails open, and a component that silently disables itself
  on failure will also silently enable itself the moment a key appears in `.env` — see §11.
- **`detect()` does not catch layer exceptions.** A broken pattern or Presidio layer must raise,
  not return an empty result — reporting a broken detector as a clean query is the worst possible
  failure mode for a privacy tool. Only the optional semantic layer fails open.

### Honesty constraints

`scripts/benchmark_detection.py` measures; it must never feed a threshold back into the engine.
No regex, cue list or weight in `detection/` was fitted to `data/synthetic_test.jsonl` — the
patterns implement published formats (NI prefix rules, ISO 13616, Luhn, dotted-quad IPv4, the UK
postcode format and Royal Mail's address line ordering) and the context cues are generic English.
The address layer is the one component where overfitting was a live risk rather than a
theoretical one, so it was developed against hand-written sentences and the train split and
scored on the test split exactly once, with nothing changed afterwards. The test suite
deliberately asserts **no accuracy threshold**; that belongs in the phase 10 harness, where a
number can be reported rather than enforced.

---

## 9. Scoring engine

Entry points: `score_detection(detection) -> RiskScore` and `explain_risk(detection) ->
ScoreExplanation`, or a reusable `RiskScorer(config)`. Two modules:

| Module | Holds |
| --- | --- |
| `scoring/weights.py` | Every constant: `DEFAULT_WEIGHTS` (14 labels), `DEFAULT_UNKNOWN_WEIGHT`, repeat decay, multiplier ceiling, density strength, the five co-occurrence families, `CategoryThresholds`. Plus `ScoringConfig` and `load_scoring_config()`. |
| `scoring/scorer.py` | The aggregation, per-span attribution and banding. Contains **no numeric constant** except `MAX_UNIT_WEIGHT`, a numerical guard. |

Aggregation, identical in form to the gold rubric:

```
u          = 1 - Π (1 - wᵢ)          wᵢ = weight/100, damped 0.5× per repeat of a label
multiplier = 1 + linkage + density    capped at 1.8
score      = 100 · (1 - (1 - u) ^ multiplier)
```

Bands: Low `[0, 25)`, Medium `[25, 50)`, High `[50, 75)`, Critical `[75, 100]`.

Tune without editing code by pointing `SCORING_CONFIG_PATH` at a JSON file; keys layer over the
defaults, so a file may name a single weight.

### Measured baseline

Regenerate with `python scripts/benchmark_scoring.py` (150-query test split, seed 42):

| Configuration | MAE | RMSE | Spearman | Category agreement |
| --- | ---: | ---: | ---: | ---: |
| scorer on **gold** spans | **0.00** | 0.00 | 1.000 | **1.000** |
| end to end (detect → score) | 4.43 | 10.76 | 0.937 | 0.880 |

Mean signed error end to end is **−2.34** (21 under-estimates, 20 over, 109 within 0.05); worst
single query 34.90. ~13 ms/query, essentially all of it detection. **These are measured, not
estimated.** Before the address layer landed the same table read MAE 6.45 / RMSE 14.00 /
Spearman 0.914 / agreement 0.833 at a −4.38 bias, and before merge truncation (§8, phase 20) it
read MAE 4.49 / RMSE 10.80 / agreement 0.873 at a −2.43 bias. Both improvements are detection
improvements read through an unchanged scorer — no weight has ever been touched.

### Facts a future session must not re-derive

- **The scorer reproduces the gold rubric exactly on gold spans** — 0.00 error over all 650
  corpus examples, pinned by `test_scoring_gold_spans_reproduces_gold_risk`. This is the point of
  the design: it makes end-to-end error *attributable to detection alone* rather than to a
  mixture of detection error and two modules disagreeing about arithmetic. Anything that breaks
  that identity (a new factor, a changed weight on one side only) destroys the phase 10 error
  decomposition and must be a deliberate, documented choice.
- **`scoring` must not import `data_gen.risk_rubric`, and the constants are duplicated on
  purpose.** Importing would make the evaluation compare a model against itself. The two tables
  are kept in step by tests comparing weights, decay, ceiling and every rule name and bonus —
  not by an import.
- **Confidence is deliberately not a weight.** Detector confidences are not calibrated across
  layers, which is exactly why `merge._priority` ranks generic labels last regardless of score.
  Using them as multipliers would import that miscalibration into the score in the unsafe
  direction: a real identifier found by a cautious layer would score below a spurious one found
  by a confident one. Pinned by `test_confidence_does_not_change_the_score`.
- **The density term ships disabled (`density_strength = 0.0`), and that is not laziness.** Gold
  risk is a function of entity types alone and never sees the text, so it cannot have a density
  factor. Enabling density by default would mean predicted-vs-gold error mixed detection error
  with a term the rubric does not model. It is implemented and tested so phase 10 can ablate it;
  report scores with and without, and say which is which.
- **`DATE` weighs 8.0 and never satisfies a `DATE_OF_BIRTH` slot in a linkage rule.** The generic
  label means "a date, and I cannot tell you whether it is a birth date". Letting it fire
  `person_dob` would manufacture the strongest bonus in the table out of an admission of
  ignorance — every invoice date in a query naming a customer would trigger it.
- **Unmodelled labels score `DEFAULT_UNKNOWN_WEIGHT = 5.0`, not zero.** Presidio emits `URL`,
  `NRP`, `CRYPTO`; merge passes them through. Scoring them at zero would let a detector flag
  something real without the score moving — the wrong direction of error. 5.0 sits just below
  `ORG` (6.0), the lowest modelled weight.
- **A partial config file layers over the defaults rather than replacing them.** A file naming
  one weight must not leave the other thirteen falling back to `unknown_weight` — a config that
  silently disarms the scorer is the worst configuration bug this project could have. Pinned by
  `test_a_partial_weight_file_layers_over_the_defaults`. `co_occurrence_families` is the one
  field that replaces wholesale, because rules have no stable identity across edits.
- **A missing config file raises rather than falling back.** Running an evaluation under weights
  nobody chose and reporting it as though the file had been read is unrecoverable after the fact.
- **Per-span contributions are an exact split, not an estimate.** Noisy-OR is additive in
  `-log(1 - w)`, so each span's share of the total evidence times the final score gives parts
  that sum to the whole. They are computed against the *rounded* score, so the breakdown adds up
  to the number the user was actually shown.
- **The end-to-end error is still biased downward (−2.34), and that is the unsafe direction.**
  Cause is known and is detection, not scoring. At span level over the test split the engine now
  misses 26 `PERSON`, 16 `ORG`, 16 `MEDICAL_CONDITION`, 4 `DATE_OF_BIRTH`, 2 `PHONE` and **0
  `ADDRESS`** (these counts agree with the per-type recalls in §8). A missed heavy label costs
  twice — the weight and the linkage multiplier it would have unlocked. **16 queries land in a
  lower band than gold, and every one of the 16 is missing `MEDICAL_CONDITION`.** Before merge
  truncation (§8, phase 20) it was 17, and the odd one out was `test-00085`, which had lost only
  `ORG` and `PERSON` — that query is precisely the `lost_in_merge` case, so recovering the
  discarded organisation moved it back into its gold band and left the residual bias entirely on
  one entity type with no detector. That is the cleanest form this limitation can take: one
  named, deliberate gap rather than a diffuse accuracy shortfall. Closing it is phase-5 work
  (giving the semantic layer a client), not a reason to raise a weight.
- **`MEDICAL_CONDITION` is now the whole story, so resist the shortcut hardest here.** A
  gazetteer assembled from `MEDICAL_CONDITIONS` in `data_gen/generator.py` would take its recall
  to ~1.0, the bias to near zero and every headline number to something flattering, while
  measuring nothing at all. The address layer was a legitimate fix because a UK postcode has a
  published format the corpus did not invent and the assembly rule follows the published line
  ordering; a condition list has no such anchor outside the corpus itself.

### Honesty constraints

The weights are **researcher-assigned priors, not empirically estimated constants** — the same
constraint as the gold rubric in §7, and it applies to every number in `scoring/weights.py`. They
are not measured, validated or optimal. `scripts/benchmark_scoring.py` measures and must never
feed a number back into the weights: the corpus is the yardstick the dissertation reports
against, so tuning against it would make every result circular. In particular, do **not** raise
the `MEDICAL_CONDITION` weight to close the −2.34 bias; that gap is a detection recall gap
wearing a scoring costume, and the right fix has moved the number twice already — the address
layer cut the bias from −4.38 to −2.43, and merge truncation from −2.43 to −2.34, without a
single weight changing. As with phase 2, the test suite asserts no accuracy threshold.

---

## 10. Reformulation engine

Entry points: `sanitize(text, detection, policy=None, *, seed=None, rewriter=None) ->
(sanitized_query, mapping, reformulations)` and `de_pseudonymize(response, mapping) -> str`, or a
reusable `Sanitizer` when several queries should agree with one another. Three modules:

| Module | Holds |
| --- | --- |
| `reformulation/strategies.py` | The six strategies, `GENERALIZATIONS`, `PSEUDONYM_PROVIDERS`, `DEFAULT_POLICY`, `DEFAULT_UNKNOWN_STRATEGY`, and `ReformulationSession` — the per-session state that makes a rewrite consistent and reversible. |
| `reformulation/sanitizer.py` | Assembly of the sanitized query, the two preconditions, `residual_leaks` as the postcondition, and `de_pseudonymize`. Contains **no policy decision**. |
| `reformulation/llm_rewrite.py` | Opt-in whole-query rewriter. Fail-open, locally verified, accepted all-or-nothing. |

Default policy: structured identifiers (`CREDIT_CARD`, `UK_NI_NUMBER`, `IBAN`, `PASSPORT`,
`EMAIL`, `PHONE`, `IP_ADDRESS`) → REDACT; names (`PERSON`, `ORG`) → PSEUDONYMIZE; quasi-identifiers
and attributes (`ADDRESS`, `DATE_OF_BIRTH`, `DATE`, `MEDICAL_CONDITION`, `FINANCIAL_AMOUNT`) →
GENERALIZE; anything unmodelled → REDACT. `DP_NUMERIC` appears in no default.

### Measured baseline

Regenerate with `python scripts/benchmark_reformulation.py` (150-query test split, seed 42):

| Configuration | Whole gold values surviving | Fully covered | Partly | Untouched | Round-trip failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| sanitizer on **gold** spans | **0 / 339** | 339 | 0 | 0 | 0 / 150 |
| end to end (detect → sanitize) | 20 / 339 (0.059) | 290 (0.855) | 29 | 20 | 0 / 150 |

Strategy mix end to end: 146 pseudonymize, 115 redact, 88 generalize. ~0.6 ms/query for
sanitization alone; ~14 ms end to end, essentially all of it detection. Surviving values by type:
**`MEDICAL_CONDITION` 16 of 16**, `ORG` 2 of 30, `PERSON` 2 of 98. **These are measured, not
estimated.** Before merge truncation (§8, phase 20) the end-to-end row read 21 / 339 (0.062) at
289 fully covered (0.853) with `ORG` 3 of 30: recovering the organisation that overlap resolution
had discarded is a value removed from the wire, which is the form this fix takes here.

### Facts a future session must not re-derive

- **The sanitizer is exact given correct spans** — 0 of 339 gold values survive, every gold span
  fully covered, over the test split, and a test asserts the same over all 650 corpus examples.
  This is the same decomposition trick as §9: it makes end-to-end leakage *attributable to
  detection alone*. Anything that breaks it is a defect in `reformulation`, not a tuning
  opportunity.
- **Whole-value survival flatters the result; coverage is the honest figure.** An engine that
  finds `Fletcher` inside `Amy Fletcher` removes the gold value as a *string* while leaving half
  of it on the page. Hence 0.059 whole-value survival but only **0.855 fully covered**, with 29
  gold values partly covered. Report the coverage number; the survival number alone would
  overstate the tool.
- **The residual leak is the same single gap as §8 and §9, now visible as disclosure.**
  `MEDICAL_CONDITION` leaks 16 of 16 because nothing detects it — 16 of the 20 values that still
  reach a provider. In §8 that gap is a recall number and in §9 a −2.34 bias; here it is a
  sensitive value reaching a provider, which is the form the dissertation should present it in.
- **Pseudonymisation refuses two whole classes of label, and both refusals are safety rules.**
  (1) *Structured credentials.* A Luhn-valid fake card number is a real card number for somebody,
  and a well-formed fake NI number is somebody's. `PSEUDONYM_PROVIDERS` has no entry for
  `CREDIT_CARD`, `UK_NI_NUMBER`, `IBAN` or `PASSPORT`, and `pseudonymize` falls back to `redact`.
  (2) *Semantic attributes.* Replacing `type 2 diabetes` with `asthma` changes the question and
  returns a confidently wrong answer that reads like a right one, so `MEDICAL_CONDITION` and
  `FINANCIAL_AMOUNT` are excluded too. Substituting a *reference* is safe; substituting an
  *attribute the answer depends on* is not.
- **Where a reserved range exists, surrogates come from it.** RFC 2606 domains for email
  (`safe_email`, not `email`), RFC 1918 space for IP, and Ofcom's never-allocated `07700 900xxx` /
  `020 7946 0xxx` / `01632 960xxx` ranges for telephone numbers — the same reasoning that made
  `_uk_ni_number` necessary in §7. `ADDRESS` is the one provider with no reserved range to draw
  on, which is a further reason the default policy generalises addresses instead.
- **`GENERALIZE` contributes no mapping entry, and that is the strategy rather than a gap.**
  "a person" identifies no person; writing a mapping for it would let re-hydration put one
  original where any of several belong. The same holds for `REMOVE`. Only `REDACT`,
  `PSEUDONYMIZE` and `DP_NUMERIC` leave something a specific original can be restored from.
- **A generalisation must stay true**, which is why `ADDRESS` becomes "an address in the UK" only
  when a postcode proves it and "an address" otherwise. The postcode pattern is duplicated from
  `detection/address.py` rather than imported: here a miss costs only the weaker phrasing, which
  is still true, and importing would drag the Presidio chain into a module on the API's hot path.
  A safe failure mode is what makes the duplication acceptable — unlike `luhn_is_valid`, it needs
  no cross-check test.
- **`DP_NUMERIC` claims no formal guarantee and its docstring says so at length.** Three
  independent reasons: there is no neighbouring-dataset relation for a number in one user's
  sentence; sensitivity is an operator's declared assumption because free-text numbers are
  unbounded; and nothing tracks a budget. A test pins the disclaimer in the docstring so it
  cannot quietly disappear. It ships in no default policy.
- **The noise is seeded from the value, and a draw landing on the original is not rejected.**
  Value-seeding means a repeated amount cannot be de-noised by averaging its occurrences.
  Not rejecting a zero-ish draw matters more: forcing the output to differ would bias the noise,
  which is the one thing a noise mechanism may not do — so `residual_leaks` excludes `DP_NUMERIC`
  rather than the strategy excluding the draw.
- **An unmodelled label is redacted, not kept.** The same argument as
  `DEFAULT_UNKNOWN_WEIGHT = 5.0` one stage later: `KEEP` would mean a detector could flag
  something real and the sanitizer would pass it through untouched.
- **A surviving original warns; it does not raise.** Once the preconditions hold there is exactly
  one way for it to happen — the value occurs somewhere the detector did not flag — so raising
  would convert a detection recall problem into an outage at the moment the user most needs the
  rest of the pipeline. The rejected alternative was replacing *every* occurrence of a flagged
  value rather than the flagged offsets; a sanitizer that edits outside its spans cannot be
  reasoned about.
- **The sanitized query is assembled, never edited in place.** Editing invalidates every
  subsequent offset. Assembly keeps offsets meaning one thing throughout and makes non-overlap a
  checkable precondition — which is checked, along with the spans belonging to the text, because
  both would otherwise silently rewrite the wrong characters.
- **`de_pseudonymize` is a single regex pass, longest key first.** Longest-first stops `Amy`
  being substituted inside `Amy Fletcher`; the single pass stops a restored original from being
  re-scanned, which repeated `str.replace` would do whenever one original contained another
  replacement. Both cases are pinned by tests.
- **Placeholders are checked against the query text.** A user may type `[PERSON_1]` themselves,
  and a surrogate already present in the query is ambiguous the moment the response returns.
  `ReformulationSession.reserve_text` is why placeholder numbering may skip an index.
- **`llm_rewrite` is the second place the network-boundary invariant is relaxed.** Like the
  semantic detector it sends the **raw** query to a provider, because a model cannot remove
  specifics it has not been shown. It is off unless a rewriter is passed, the model is never
  asked what it removed (that claim would be unverifiable — `surviving` is computed locally by
  string search), and its rewrite is accepted **only if it neutralised every detected span**.
  All-or-nothing avoids composing offset edits against a string the offsets no longer describe.
  Its cost: the mapping is empty, so a rewritten query's response cannot be re-hydrated.

### Honesty constraints

`scripts/benchmark_reformulation.py` measures; no policy entry, generalisation phrase, provider
or fallback in `reformulation/` was fitted to `data/synthetic_test.jsonl`. The tables encode
choices argued at their definitions — reserved-range provenance, truth-preserving
generalisation, credential and attribute exclusions — not corpus statistics.

Two things the numbers above do **not** establish. First, "0 of 339 on gold spans" is a property
of the sanitizer *given correct spans*; it is not a privacy guarantee for real text, where the
spans come from an engine with known recall gaps. Second, the strategy mix is a description of what
ran, not evidence that a sanitized query still gets a useful answer. Do not present the strategy
counts, the round-trip figure or the latency as utility evidence. Phase 10's `eval/utility_eval.py`
measures a **proxy** for utility — lexical retention, with a gated LLM-as-judge — and §14 is
explicit that a proxy is necessary for a useful answer but not sufficient for one; true utility
still needs a human study that has not been run.

---

## 11. LLM clients and the pipeline

Entry points: `get_client(provider=None) -> LLMClient` and `run_pipeline(query, privacy_on=True,
use_semantic=False, policy=None, ...) -> PipelineResult`, or a reusable `Pipeline`. Five modules:

| Module | Holds |
| --- | --- |
| `llm/__init__.py` | `get_client()` for text that has been sanitized, and `get_raw_text_client(purpose)` — the gate for the two callers whose text has not. |
| `llm/base.py` | `LLMClient` protocol (`complete` / `complete_json` / `describe`), the four-class error taxonomy, and `BaseClient` — retries, backoff, and the one-shot JSON repair, implemented once so the backends cannot drift. |
| `llm/openai_client.py` | Hosted backend. Lazy SDK import, vendor-exception translation, SDK retries disabled. |
| `llm/ollama_client.py` | Local backend over `httpx` to `/api/generate`. The only backend that can be seeded. |
| `llm/mock.py` | Canned offline backend, selectable as `LLM_PROVIDER=mock`. Records every prompt it is given. |
| `pipeline.py` | `run_pipeline` / `Pipeline`, `DEFAULT_SYSTEM_PROMPT`, per-stage timing, the boundary check, the baseline arm. |

Error taxonomy — the class carries the retry decision, so no caller parses a message:

```
LLMError                     retryable = False
├── LLMConfigurationError    no key, unknown provider, model not pulled
├── LLMUnavailableError      retryable = True: timeout, refused, 429, 5xx
└── LLMResponseError         answered, but unusable
    └── LLMJSONError         no JSON object after the one repair attempt
```

### Measured baseline

Regenerate with `python scripts/benchmark_pipeline.py` (150-query test split, seed 42, **mock
backend**):

| Arm | Answered | Refused | Gold values reaching the boundary | Queries carrying one | Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **protected** (`privacy_on=True`) | 149 / 150 | **1 / 150** | **20 / 339 (0.059)** | 20 / 150 | 5.70 ms |
| **baseline** (`privacy_on=False`) | 150 / 150 | 0 / 150 | **339 / 339 (1.000)** | 127 / 150 | 4.61 ms |

Protected stage means: detect 5.08 ms, score 0.02, sanitize 0.56, re-hydrate 0.02. Reaching the
boundary by type, protected: `MEDICAL_CONDITION` 16/16, `ORG` 2/30, `PERSON` 2/98. **These are
measured, not estimated** — and the 20 / 339 reproduces §10 exactly, which is the point of
recomputing it here rather than citing it: a difference would have been a wiring defect. The
leakage counts are exact and reproduce run to run; the millisecond figures move by a few tenths
between runs on the same machine, so quote them as an order of magnitude rather than to two
decimal places.

**No utility is measured and none can be from this script.** The backend is canned, so the `llm`
column is a string operation and the answers are not answers. Utility is phase 10.

### Facts a future session must not re-derive

- **The pipeline is the only place the boundary is enforced, and the clients deliberately do not
  try.** A client sees a string; it has no spans and no mapping, so a client that guessed whether
  its input was sanitized would be asserting an invariant it has no evidence about. The check
  lives where the spans are known. `test_the_mapping_is_never_sent` and
  `test_the_raw_query_never_reaches_the_client_with_privacy_on` assert it against the argument
  `MockClient` actually recorded, not against the pipeline's own account of what it sent.
- **`run_pipeline` defaults `use_semantic=False`, matching `detect()`, and the phase-5 brief
  specified the opposite.** It was built as specified first, and the consequence was concrete: a
  plain `run_pipeline(query)` on a machine with a hosted provider configured sent the **raw**
  query to that provider before sanitization ran, so the protection the tool exists to provide did
  not apply to the default path. Two entry points disagreeing about one flag makes it worse — a
  reader would have to know which one they were looking at to know whether their data left the
  machine. The defaults now agree, `test_the_pipeline_default_matches_the_detection_default` pins
  that they keep agreeing, and `PipelineResult.semantic_used` still records what actually
  happened, which is a different question from what was asked for.
- **A configured provider is not permission to send it raw text; `ALLOW_RAW_QUERY_TO_PROVIDER`
  is.** Flipping the default alone would not have been enough. The semantic layer and the LLM
  rewriter both **fail open**, so a provider appearing in `.env` silently switched them on with
  nobody deciding anything — the failure mode of a fail-open component is that it also
  self-*enables*. `get_raw_text_client(purpose)` in `llm/__init__.py` is now the only way either
  obtains the ambient client, and it returns `None` unless the setting says otherwise. Two
  deliberate boundaries: `LLM_PROVIDER=mock` is exempt because nothing leaves the process, and a
  client passed explicitly bypasses the gate because constructing one and handing it over is
  already the explicit act the setting exists to require. The payoff for the dissertation is that
  compliance with the headline invariant is now readable off a run's configuration instead of
  depending on every caller having remembered an argument.
- **Constructing a client validates configuration but never credentials, and that line is
  load-bearing.** The first draft deferred the API-key check to first use, which made
  `SemanticDetector.available` report `True` on a machine with no key — and therefore made
  `semantic_used` claim the raw query had gone to a provider when it had gone nowhere. Two
  phase-4 tests failed and exposed it. A missing key is free to check and must fail at
  construction; whether the key *works* needs a request and is left to one.
- **Retries live in `BaseClient` and the OpenAI SDK's own retry loop is switched off
  (`max_retries=0`).** Left on, the two policies multiply, one "attempt" means up to three
  requests on one backend and one on the other, and every latency figure becomes the sum of a
  policy nobody wrote down. The backoff is fixed and unjittered for the same reason: no unseeded
  random number belongs in the timing path of a reproducible artifact.
- **`complete_json` repairs exactly once — not zero times, not in a loop.** Zero would fail on a
  model that added a sentence of preamble; a loop spends a budget on a model that has already
  ignored an explicit example twice. It also **rejects a top-level array rather than wrapping
  it**, because wrapping would hand the caller a shape its own `schema_hint` never described,
  under a key this module invented. The repair prompt echoes the model's own bad output back,
  which crosses the boundary again but discloses nothing new — the text originated there.
- **Provider-side JSON modes are not used.** Ollama's `format: "json"` would constrain decoding
  and make the local backend better at a task the hosted one is being scored on. Both parse the
  same way so a JSON failure rate measured on one is comparable with the other.
- **`MockClient` is a real provider, not a test fixture, and it is marked four times over.**
  Every canned reply contains the literal string `no model was called`, `describe()` reports
  `mock`, `PipelineResult.provider` records it, and `benchmark_pipeline.py` prints the backend on
  **every arm's heading** rather than once at the top of the report. The redundancy is the point,
  and the fourth marker is where it bites: the failure guarded against is a mock number reaching
  the dissertation as evidence about a model, tables get copied one block at a time, and a banner
  three lines above the block does not travel with it. The heading is derived from
  `PipelineResult.provider` rather than from the script's own belief about what it configured, so
  a run that fell back to a different backend is reported under the backend that answered.
- **Only the provider call is caught.** A detector or sanitizer raising propagates, because a
  swallowed exception in stage one yields zero spans, which sanitization would faithfully honour
  by sending the raw query onward with `privacy_on=True` still set. Same rule as `detect()`. A
  provider being down has no such failure mode: there is no answer, the risk analysis is still
  worth showing, and `PipelineResult.error` says why.
- **Baseline mode still detects and scores.** It is the control arm, so a baseline record has to
  say what *would* have been protected; a baseline that saved only the answer would leave the
  phase-10 comparison with no denominator. It is what produces the 339/339 column above, which is
  the honest statement of what an unprotected interface discloses on the same 150 queries.
- **`blocked` is a refusal, not a failure, and its rate here is 1 / 150 — which is barely more
  evidence than the 0 / 150 it replaced.** The check fires only when a detected value repeats
  somewhere the engine missed, and the corpus templates rarely repeat a value. Real text does.
  Report the mechanism, not the count, and note that `block_on_leak=False` exists so phase 10 can
  measure what would otherwise have leaked. **Merge truncation (§8, phase 20) is what moved this
  off zero, and the mechanism is worth recording**: a truncated span carries a *shorter* string
  than the one the detector originally proposed, and a shorter string is likelier to occur again
  elsewhere in the query without being flagged there. Recovering characters therefore has a
  second-order cost — one more query on which the sanitizer notices a residual value and refuses
  — which is the safe direction to fail, but is a real consequence rather than a free win.
- **`sent_query` is a property, not a stored field.** It is the string an evaluation searches for
  leaked values; a stored copy that drifted from `sanitized_query` would quietly invalidate the
  headline privacy result.
- **`Pipeline` does not share a reformulation session by default.** One query cannot influence the
  next through accumulated placeholder numbering, so a corpus run matches `sanitize()`'s
  documented per-call semantics. A conversation asks for the opposite explicitly by passing a
  `Sanitizer`.
- **`ppassist/__init__.py` still exports only the types.** Adding `run_pipeline` there would make
  `import ppassist` load Presidio and spaCy, which every cheap consumer of `types.py` would pay
  for.
- **Determinism stops at the model call.** Every other stage is seeded and reproducible.
  `temperature=0` and Ollama's `options.seed` narrow the variance but no provider promises
  byte-identical output, and hosted models are re-routed and re-versioned behind a name. Any
  result involving a real provider must record provider and model and must not be described as
  regenerable.
- **`ollama_host` defaults to `http://127.0.0.1:11434`, not `http://localhost:11434` — the
  literal loopback IP is load-bearing on Windows.** `localhost` resolves to IPv6 `::1` first
  there, and Ollama listens on IPv4 only, so every request pays a failover before it succeeds:
  measured on this machine, **2632 ms via `localhost` against 242 ms via `127.0.0.1`** for the
  same `/api/tags` call. It is worse for the launchers than for the app — their readiness probes
  use short timeouts, so `Invoke-WebRequest -TimeoutSec 2` simply times out and `doctor.ps1`
  reported *"LLM provider is ollama but the server is not running"* about a server that was
  running and had the model pulled. `setup_ollama.ps1` would have gone on to start a second one.
  The IP is correct on macOS and Linux too, so this is not a Windows-only spelling. Changed in
  `config.py`'s default and in `.env.example`; an existing `.env` carrying `localhost` keeps the
  slow path until edited, which is why the value is worth checking when a local model seems
  inexplicably sluggish.
- **A cold Ollama load can exceed a short `LLM_TIMEOUT_SECONDS`, and the failure looks like a
  broken provider rather than a slow one.** On first use after boot, `llama3` (4.34 GB) both
  crashed a `llama-server` worker (`0xc0000409`, a stack-buffer overrun, under memory pressure on
  a 15 GB laptop with ~2.6 GB free) and then exceeded the 30 s default while loading; the same
  prompt answered in 1.4 s once warm. The pipeline behaved exactly as §11 says it should —
  `error` recorded, `blocked=False`, detection and scoring still returned, no crash — which is the
  design working, not a bug. But 30 s is the wrong default for a local 8B model on consumer
  hardware, so the shipped `.env` here uses **180.0**. This changes no measured number: every
  benchmark and evaluation runs against `MockClient`.

### Honesty constraints

`scripts/benchmark_pipeline.py` measures; nothing in `llm/` or `pipeline.py` is fitted to the
corpus. `DEFAULT_SYSTEM_PROMPT` is a **guess** — it tells the model to answer around placeholders
rather than ask for the real values, which is a plausible way to stop sanitization looking like a
utility failure, but nothing here has measured whether it helps or whether a different wording
helps more. Do not describe it as tuned or validated. The same applies to the default model names
in `config.py`: `gpt-4o-mini` and `llama3` are defaults chosen for availability, not because
either was compared against anything.

## 12. Logging store and the API

Entry points: `LogStore(path=None, raw_query_mode=None)` in `ppassist/logging_store/`, and
`create_app(...)` / the module-level `app` in `backend/`. Serve it with `scripts/run_backend.sh`
(uvicorn, `--reload`, bound to `127.0.0.1`); interactive OpenAPI docs land on `/docs`.

| Module | Holds |
| --- | --- |
| `logging_store/schema.py` | The one-table DDL, `SCHEMA_VERSION`, and `migrate()` driven by `PRAGMA user_version`. |
| `logging_store/store.py` | `LogStore` (`record` / `get` / `by_session` / `count` / `delete_session` / `to_dataframe`), `InteractionRecord`, the redaction modes, and `run_metadata()`. |
| `backend/app.py` | `create_app()`, the five routes, the lifespan, the CORS policy, the error handler. |
| `backend/schemas.py` | Every request and response body, written out field by field. |
| `backend/sessions.py` | `SessionStore` / `SessionState`: in-memory pseudonym mappings, bounded in size and time. |
| `backend/settings.py` | `ApiSettings` — CORS origins, session TTL, session cap. Nothing here changes a result. |

| Endpoint | Calls a provider? | Writes a row? |
| --- | :---: | :---: |
| `GET /health` | no | no |
| `POST /analyze` | **no** | **no** |
| `POST /reformulate` | **no** | **no** |
| `POST /query` | yes | yes |
| `GET /session/{id}` | no | no |
| `DELETE /session/{id}` | no | deletes |

### Facts a future session must not re-derive

- **The store has no `mapping` column and no `display_response` column, and the absence is
  structural rather than a rule to remember.** `record()` is handed a whole `PipelineResult`,
  mapping included, and drops it; because a `Reformulation` *also* carries a mapping, the store
  never serialises one either — `strategies_json` keeps `(entity_type, strategy)`, which is all a
  phase-10 strategy-mix table needs. The test that pins this reads the database **file as bytes**
  and asserts the originals are not in it, because a query-based test only checks the path it took.
- **`LOG_RAW_QUERIES` governs the query *and* the span texts, or it would be theatre.** `Span.text`
  is the flagged substring — the most sensitive fragment of the query — so hashing the query while
  storing the spans verbatim would keep exactly the part worth hiding. Under `hash` and `omit` the
  span text is masked to asterisks **of the same length** rather than dropped, so a row still reads
  back as valid `Span` objects and detection stays analysable on a redacted file. The length was
  already implied by the offsets, so the mask discloses nothing new.
- **The sanitized query and the model's response are kept under every mode, deliberately.** They
  are what the store exists to evidence, and they were disclosed to a provider already; keeping a
  copy of what was already sent is a far smaller step than keeping what was not. The consequence
  must be stated rather than hidden: **no mode makes a row anonymous**, because detection has known
  recall gaps and a sanitized query may still carry a value nobody flagged. The word for these
  modes in the write-up is data minimisation, or pseudonymisation at best.
- **`plain` is the default because a default everybody overrides protects nobody.** The evaluation
  measures detection recall and baseline disclosure *against the raw query*; a store that omitted
  it by default could not produce this project's own numbers, so every researcher would flip it on
  day one without thinking about it. Choosing `plain` is a decision for a study's paperwork, and
  the mode is recorded on every row as well as in the configuration — which is also what keeps a
  `NULL` raw query distinguishable from a user who typed nothing.
- **`hash` is not anonymisation and is not offered as such.** An unsalted SHA-256 of a short query
  falls to a dictionary attack. It exists because matching repeated queries is a real analysis
  need. No salt is used because a salt in the same file is theatre and a salt in configuration
  makes rows incomparable across configurations.
- **`delete_session` vacuums, and the store does not enable WAL, for the same reason.** A plain
  `DELETE` leaves the row's bytes in free pages, and WAL would keep recently deleted rows in a side
  file after the delete returned — either would leave the file failing the claim being made about
  it. A test asserts a distinctive phrase leaves the **file**, not just the table. Neither measure
  is a secure wipe: the OS, the filesystem and an SSD's wear levelling may retain blocks, and a
  study's paperwork should say so.
- **`/analyze` calls no provider and writes no row, and both absences are load-bearing.** It is the
  live-highlighting endpoint, so it runs on every keystroke: calling a model from it would send the
  query character by character, which is the exact disclosure the tool exists to prevent, and
  logging it would build a keystroke-level record of the raw query — a worse disclosure than
  anything the pipeline itself does. `/reformulate` writes no row either, because nothing was sent
  and a user who reviews a rewrite and abandons it should leave no trace of having typed it.
- **`QueryResponse` is written out field by field rather than derived from `PipelineResult`.** If it
  were a subclass, or built by `model_dump()`, the invariant would hold only until somebody added a
  field upstream — and would then break silently, in the direction of disclosure, in a release
  nobody thought was about privacy. The mapping is reported as a count and a token instead. Tests
  check this structurally: they walk every response body for a `mapping` key and for any object
  keyed by a placeholder, rather than reading the schema, because the schema is the thing that
  could change.
- **What *is* returned — flagged span text, and the re-hydrated `display_response` — is consistent
  with the invariant, not an exception to it.** The client is the user's own browser showing the
  user their own sentence. The invariant is about the reusable *key* crossing a boundary.
- **The mapping token is a receipt, not a key.** It names the mapping the server holds so an
  interface can show that one exists and how large it is. There is no endpoint that exchanges it
  for the contents, and adding one would be the single change that breaks the headline invariant.
- **Server-side sessions exist for a specific failure, not for caching.** `Pipeline` re-hydrates
  against the mapping *this call* produced, which is right for a one-shot query and wrong for a
  conversation: a model answering "what is his email?" may quote `[EMAIL_1]`, minted two turns ago
  and not re-detected in this turn's text. `_rehydrate_across_turns` re-runs the substitution
  against the session's accumulated mapping. That is the whole justification for holding mappings
  between requests, and it is pinned by a test using a scripted `MockClient`.
- **Sessions are bounded in size and time, and cleared on shutdown.** An unbounded in-memory
  dictionary of real personal values is a disclosure that grows with uptime. An expired identifier
  starts a *new* session rather than resurrecting the old one — the old mapping is gone, and
  pretending otherwise would mean re-hydrating against values that no longer exist.
- **LRU eviction orders by `SessionState.use_seq`, a counter, not by the `last_used` timestamp —
  and that is a correctness fix, not a tidy-up.** `time.monotonic()` advances in ~15.6 ms steps on
  Windows against roughly microsecond steps on macOS, so several sessions touched inside one tick
  share a timestamp exactly; `min(..., key=last_used)` then returns whichever the dictionary
  happened to yield first, which is *insertion* order — the opposite of least-recently-used. The
  observable failure is not a slightly-wrong cache policy: a session holds the
  placeholder→original mapping, so evicting the wrong one silently breaks re-hydration for a
  conversation still in progress, and the user is shown an answer with placeholders left in it.
  `test_sessions_are_evicted_least_recently_used_first` fails on Windows without this and passes
  on macOS with it, which is why the defect survived — the suite had only ever run where the clock
  was fine enough to hide it. A counter is exact at any resolution. `last_used` still drives the
  TTL, which is a genuinely time-based question and is unaffected.
- **Each session carries a lock because FastAPI runs sync handlers on a thread pool.** Two turns of
  one conversation really can arrive together, and a `ReformulationSession` mutated by both could
  hand one placeholder to two different originals — after which re-hydration puts the *wrong* value
  in front of the user. A silent wrong answer, not an error.
- **An unknown session reads and deletes as a success, not a 404.** Distinguishing "no such
  session" from "a session with nothing in it" would turn both endpoints into an oracle for which
  session identifiers exist, and the identifier is the handle on somebody's conversation.
- **CORS is an explicit origin list, never `*`, and the dev script binds `127.0.0.1`.** This process
  holds mappings in memory and a log of real queries on disk; a wildcard would let any page in the
  user's browser post to this port and read the log back. The deeper point for the write-up: the
  invariant "the mapping never leaves the machine that made it" is true of a *server* only while
  the server is that machine. Deployed to a host the user does not control, the same code makes it
  a claim about that operator instead.
- **CORS is not enough on its own, so `CrossOriginGuard` refuses forged state-changing requests —
  and this was a real gap, not a hypothetical.** CORS governs what a page may *read back*; it does
  not stop a *simple* cross-origin request from running its side effect before the response is
  hidden. The body-carrying routes are safe by accident of the browser model — a JSON body makes a
  request non-simple, so the browser preflights it and CORS blocks the forged origin — but
  `/setup/ollama/serve` and `/setup/ollama/pull` take **no body**, so a body-less `fetch` or an HTML
  form from any site the user had open was a simple request that ran the handler: starting the local
  Ollama daemon, or a multi-gigabyte model download, cross-origin. `CrossOriginGuard` (raw ASGI, so
  it never wraps the streaming pull response) now refuses any `POST`/`PUT`/`PATCH`/`DELETE` whose
  `Origin` is neither same-origin nor on the CORS allow-list, closing the hole for the body-less
  routes and making the guarantee explicit for every mutation. A request with **no** `Origin` — a
  non-browser client, `curl`, the test suite — is allowed, because the header is the browser's own
  evidence of a cross-origin call and is exactly what this guards; so the guard is a browser-model
  defence, a complement to the missing authentication (§ *Honesty constraints* and
  `docs/limitations.md` §9), not a replacement for it. Pinned by
  `test_the_setup_endpoint_refuses_a_forged_origin`, `test_an_unconfigured_origin_is_refused` and
  `test_a_same_origin_state_change_is_allowed`.
- **The 500 handler returns no detail at all.** The stack trace goes to this machine's log, where
  the query already is. An error *body* is the last place a raw query could escape into a browser
  console, a bug report or an aggregator, having survived every stage meant to stop it.
- **`backend/settings.py` is a second settings class on purpose.** `CLAUDE.md` §2 forbids reading
  `os.environ` outside a settings module, which this is; what it also says is that dependencies
  flow `backend` → `ppassist`. The practical line: settings in `ppassist/config.py` change results
  and are recorded on every logged row by `run_metadata()`; these decide who may talk to the server
  and are not in the row.

### Honesty constraints

There is **no benchmark script for this phase and there should not be**. Nothing here computes a
number the dissertation reports: the store persists what phase 5 measured and the API calls the
same `run_pipeline` the benchmarks do. The end-to-end privacy figures stay §11's, produced by
`scripts/benchmark_pipeline.py` against the corpus, not by timing HTTP. Latency measured through
the API would be latency of a test client plus JSON encoding plus the pipeline, and quoting it as
pipeline latency would overstate the cost of the thing being studied.

The API has been exercised end to end over a real uvicorn server with `LLM_PROVIDER=mock` — detect,
score, sanitize, send, re-hydrate, log, read, erase — and that is a **wiring check, not a
measurement**. No utility has been measured, here or anywhere else in this repository; that is
still phase 10.

---

## 13. Frontend

React 19 + Vite + TypeScript, in `frontend/`. Serve it with `scripts/run_frontend.sh` (port 5173,
`strictPort`, bound to `127.0.0.1`); it expects `scripts/run_backend.sh` on 8000. Static check is
`npm run typecheck` (`tsc --noEmit`), which is the frontend's `mypy --strict` — `tsconfig.json`
turns on `noUncheckedIndexedAccess` and `exactOptionalPropertyTypes` as well as `strict`.

| Module | Holds |
| --- | --- |
| `src/api/types.ts` | Hand-written mirrors of every request and response body, plus `KNOWN_ENTITY_LABELS`. |
| `src/api/client.ts` | The **only** module that touches the network. Typed calls, abort support, `ApiError`, and `assertNoMapping`. |
| `src/config.ts` | `API_BASE_URL`, `ANALYZE_DEBOUNCE_MS`, and the two limits mirrored from `backend/schemas.py`. |
| `src/lib/` | The pure logic: `segments` (text + spans → renderable pieces), `entities` (the educational copy and colour families), `risk` (gauge maths and `summariseFactors`), `strategies` (the chips and `explainFallback`). |
| `src/hooks/` | `useDebouncedValue` and `useRemote` — one request per key change, the previous one aborted. |
| `src/components/` | `RiskGauge`, `HighlightedQuery`, `SpanReview`, `SanitizedPreview`, `PrivacyToggle`, `ResponsePanel`, `HealthBadge`. |

Three requests, and only one of them can send anything: `/analyze` on a 400 ms typing pause,
`/reformulate` for the preview, `/query` on an explicit click.

### Facts a future session must not re-derive

- **A policy is keyed by entity *type*, not by span, and the interface says so rather than
  hiding it.** The brief asked for per-span chips; `sanitize(text, detection, policy)` takes a
  label→strategy table, so choosing "generalise" on one name chooses it for every name. Giving
  the UI per-span overrides would mean changing `ppassist/reformulation`, a measured module, so
  that a word the benchmarks already use meant something different in the browser. Instead the
  chips sit on a span and the panel states the scope — "applies to all 3 person's name values".
  Pinned by `SpanReview.test.tsx`.
- **The active chip is read from the server's `suggestions`, never from what the user clicked.**
  The sanitizer overrules a request when a surrogate would be unsafe — a Luhn-valid fake card is
  a real card for somebody — so lighting the clicked chip would show a choice that never ran.
  `explainFallback` then says why, and its *trigger* is observed divergence between requested and
  applied, not a table in the frontend: if the Python safety rules change, the note becomes less
  specific rather than disappearing. This is the most educational moment in the interface and it
  is a real mechanism, not a scripted one.
- **`_effective_policy` in `backend/app.py` exists because this UI found a phase-8 bug.** The
  request models call `policy` *overrides*, but the value was passed straight to the core, which
  treats a table as the **whole** policy — so a partial table redacted every label the caller had
  not named. It failed toward destroying utility rather than privacy, which is why it survived a
  phase with 52 tests: nothing about the output looked unsafe. The first chip click in the browser
  turned a readable pseudonymised query into a row of placeholders. Layering happens in the API,
  not the core, so the library's documented semantics are untouched and no measured number moves
  — confirmed at the time: `benchmark_pipeline.py` still reported 21/339 and 339/339. (Phase 20
  later moved the protected arm to 20/339 through a change in `merge`; the baseline 339/339 and the
  point being made here — that layering in the API moved no measured number — are unaffected.)
- **The live preview calls `/reformulate` without a `session_id`, deliberately.** Passing one
  would mint placeholders into the conversation's mapping on every typing pause — growing an
  in-memory store of real personal values for text the user is still editing, and advancing the
  numbering they will see when they actually send. The session mapping is meant to grow at
  `/query`, which is one deliberate act.
- **The analysed text is carried next to its own spans.** Offsets only mean something against the
  string they were computed from, so `useRemote` returns `{text, response}` and the highlighter is
  handed that string rather than the live input. Otherwise a highlight drawn during a keystroke
  would sit over characters it does not describe. `buildSegments` additionally *drops* a span
  whose offsets disagree with the text rather than rendering it — a user deciding what to disclose
  must not be shown a picture of their query that is untrue.
- **`assertNoMapping` in the client is knowingly redundant, and worth it.** `backend/schemas.py`
  already writes every response out field by field and the Python suite walks bodies to prove no
  mapping reaches the wire. This checks again in the browser because the guarantee lives in a
  different repository half maintained by different edits, and the failure it guards is silent and
  one-directional. It refuses both shapes: a literal `mapping` key, and any object keyed by a
  placeholder — so a mapping renamed `lookup` is still caught.
- **Wire types are hand-written, and `tests/test_wire_contract.py` is the price.** Generated types
  cannot drift; hand-written ones keep the wire format a short list a reviewer can hold in their
  head, which is the same argument `backend/schemas.py` makes for itself. The Python test reads
  the TypeScript file, checks field names against the pydantic models, checks `KNOWN_ENTITY_LABELS`
  against `EntityLabel`, and asserts **no interface declares a `mapping`** — a client type naming
  one would be evidence somebody intended the server to send it.
- **The mock backend is marked a fifth time, above the answer.** `MockClient` is already marked
  four ways (canned text, `describe()`, `PipelineResult.provider`, every benchmark heading); the
  browser is where a screenshot gets taken, so `ResponsePanel` puts the banner above the reply
  rather than beside it. The failure guarded against is a canned string reaching the dissertation
  as evidence about a model.
- **The semantic-layer checkbox appears only when `/health` says raw text may leave.** A control
  that accepted a click and silently did nothing is the same defect `_detectors_for` fixes on the
  server side. When it does appear it says, in the control's own label, that it sends the raw query
  *before* sanitization.
- **The health badge is on screen permanently, not in a settings panel.** Provider, whether raw
  text may reach it, and the logging mode are what decide what a session of this tool *means*; a
  study should read them off the running process rather than trust a `.env` nobody re-checked.
- **`summariseFactors` splits `RiskScore.factors` because its entries do not mean the same
  thing.** `multiplier` is an exponent applied to the evidence, not a bonus added to the score, and
  `linkage` is exactly the sum of the `rule.*` entries beside it. The first draft rendered all of
  them as one `+n` list, which showed `+1.45` for a multiplier and counted one signal twice. The
  rules are now listed individually, the multiplier is shown as `×`, and `density` appears only
  when non-zero — a standing `+0.00` would imply the scorer weighs something it does not.
- **Colour is never the only signal, and the highlights are `<button>`s.** Every highlight also
  carries a dotted underline, a row in the review list, and a tooltip naming its category in
  words. A native `title` tooltip is unreachable by keyboard and cannot hold two lines of
  explanation, so the tooltip is a sibling element attached by `aria-describedby` — inside the
  button its prose would become part of the control's accessible name.
- **The session id lives in `sessionStorage`, not `localStorage`.** It is the handle on somebody's
  logged queries and on the mapping held for them in memory; `sessionStorage` dies with the tab,
  which is the right lifetime for such a handle.
- **The page loads nothing from a third party.** No webfont, no icon set, no CDN. The user is
  typing sensitive text into this document; it should not be opening connections while they do.
- **The dev server binds `127.0.0.1` with `strictPort`.** Drifting to 5174 would produce a CORS
  failure that looks like a backend bug, because `CORS_ORIGINS` names 5173. There is deliberately
  no dev proxy either: talking to the API cross-origin is what exercises the real CORS policy.

### Honesty constraints

**Nothing in this phase measures anything, and no number here belongs in a results chapter.** The
frontend has no benchmark script and should not get one: latency measured in a browser is
React plus the network plus the API plus the pipeline, and quoting it as pipeline latency would
overstate the cost of the thing being studied. §11's figures remain the ones produced by
`scripts/benchmark_pipeline.py` against the corpus.

`ANALYZE_DEBOUNCE_MS = 400` is the value the brief specified. It has **not** been compared against
any alternative; a study that varies it must say so rather than describe it as tuned. The entity
explanations in `lib/entities.ts` paraphrase the reasoning already recorded at the weight
definitions in `scoring/weights.py` and contain **no statistics and no citations**, because a
number in a tooltip is a claim. The numeric contribution shown beside a span comes from the API's
own `per_span_contributions`, not from a copy of a constant that could drift.

The interface has been driven end to end in a real browser against a real uvicorn server with
`LLM_PROVIDER=mock` — type, analyse, highlight, override a strategy, watch the safety fallback
fire, preview, send, read the re-hydrated answer, open the transparency panel. That is a **wiring
check, not a measurement**, and no usability study has been run. Phase 9 delivers the artifact a
study *could* use; it produces no finding about usability, comprehension or trust.

---

## 14. Evaluation harness

Entry points: `python -m eval.run_all` writes `eval/results/summary.md` and every CSV and figure;
each module (`detection_eval`, `risk_eval`, `leakage_eval`, `utility_eval`) runs standalone and
exposes `run(split, *, directory=None) -> EvalOutput` beside its `main()`. Regenerates every number
in §8–§11 plus the ones the benchmarks did not compute — a confusion matrix, per-mistake error
listings, a calibration curve, token-level leakage, and a utility proxy. Eleven modules (phase 17
later added `calibration.py`, `pareto.py` and the shared `stats.py`, and put a bootstrap interval on
every headline below — see §21; phase 19 added `error_analysis.py` and `limitations.py` — see §23):

| Module | Holds |
| --- | --- |
| `eval/corpus.py` | `load_split`, `Example`/`GoldValue`, `detect_split` (the one shared, cached detection pass), `detect_split_by_layer` (each layer alone, unmerged — attribution only, §23), `gold_detection` (the oracle input), `split_fingerprint`. |
| `eval/matching.py` | `compare()` — one-to-one IoU span assignment, then a second label-agnostic pass that separates type confusions from misses and spurious hits. `precision_recall_f1`. The only genuinely new logic. |
| `eval/report.py` | `write_csv` / `save_figure` (deterministic: fixed float format, stripped PNG metadata, forced `Agg`), `EvalOutput`, `RISK_COLOURS`. |
| `eval/similarity.py` | `TfidfSimilarity` (always), `EmbeddingSimilarity` (optional, unpinned), `get_backend`. Each records its own name and describes itself as lexical or not. |
| `eval/detection_eval.py` | P/R/F1 at IoU and exact, micro and macro, confusion matrix, false-positive and false-negative listings, per-type F1 bar chart. |
| `eval/risk_eval.py` | Oracle vs end-to-end error, signed bias, Spearman, band agreement, scatter + calibration figure. |
| `eval/leakage_eval.py` | Baseline vs protected, whole-value (lower bound) *and* token (upper bound) disclosure, would-be-blocked count, reduction figure. |
| `eval/utility_eval.py` | Protected / redact-all / mismatched similarity arms, and the opt-in gated LLM-as-judge. |
| `eval/error_analysis.py` | Every error sorted into a mechanical failure taxonomy, with per-mode counts, responsible layers and real snippets (§23). |
| `eval/limitations.py` | The generated evidence document. Reads the CSVs above and quotes them; measures nothing (§23). |
| `eval/run_all.py` | Runs them all (eight sections since phase 19), writes `summary.md` with a provenance header (fingerprint, seed, commit+dirty, settings, backend). |

### Measured baseline

Regenerate with `python -m eval.run_all` (150-query test split, seed 42):

| Evaluation | Headline |
| --- | --- |
| detection | micro F1 **0.875** `[0.835, 0.909]` at IoU≥0.5 (P 0.862, R 0.888), **0.799** exact; macro F1 0.870; 10 type confusions; 6 FPs on 23 clean |
| risk | oracle MAE **0.00**; end-to-end MAE **4.43** `[2.87, 6.23]`, RMSE 10.76 `[8.16, 13.18]`, bias **−2.34**, Spearman 0.937, band agreement 0.880 |
| leakage | baseline **339/339 (1.000)**, protected **20/339 (0.059)** whole values → **94.1%** `[91.7%, 96.3%]` reduction; tokens 743→64 (91.4%); residue MEDICAL_CONDITION 16, PERSON 2, ORG 2 |
| utility | protected TF-IDF retention **0.555** `[0.513, 0.598]` vs redact-all 0.575 vs mismatched **0.024** (background) |

The detection **0.799 exact** and the leakage **20/339 · 339/339** reproduce §8 and §11 exactly —
that is the point of computing them a second way. A difference would have been a defect in one of
the two implementations, which is why the exact-match row exists at all. **These are measured, not
estimated.**

### Facts a future session must not re-derive

- **The harness reads the corpus *file*, never `data_gen`.** `eval.corpus` parses the committed
  JSONL; it does not import the generator or the rubric. The yardstick must not be the thing that
  produced it, so `gold_risk` is read as a stored number, not recomputed from `risk_rubric`. This
  is the same circularity control as `scoring` not importing `data_gen`, one layer out.
- **One detection pass is shared across all four modules, cached on the split path.** Not only for
  speed: four independent passes could in principle disagree, and sharing one makes the four
  modules provably describe the same run. `run_all` therefore detects once for the whole harness.
- **Span matching is a one-to-one assignment, and that is what stops it flattering the engine.**
  Two predictions overlapping one gold span, or one long prediction covering three, would each
  inflate a headline number in the flattering direction on a naïve lookup. `match_spans` assigns
  greedily by descending overlap; at IoU≥0.5 with both sides internally disjoint (the corpus and
  `merge_spans` both guarantee it) the assignment is *forced*, so greedy is optimal rather than
  approximate. Below 0.5 it is a heuristic, which is one reason nothing reports a threshold that low.
- **A type confusion is counted as both a false positive and a false negative, and *also* listed
  separately.** Precision and recall do not soften for a right-place-wrong-label prediction; the
  second matching pass exists only so the confusion matrix and the error listings can tell a
  confusion apart from an outright miss, which is where the effort-spending information is.
- **Both leakage bounds are reported because neither is honest alone.** Whole-value survival
  (0.059) is a *lower* bound: an engine finding `Fletcher` in `Amy Fletcher` scores it removed.
  Token survival (0.086) is an *upper* bound: it counts words a generalisation keeps on purpose,
  like `UK` in "an address in the UK". Quoting either alone misrepresents the tool in one direction.
- **Leakage runs with `block_on_leak=False` on purpose.** With blocking on, the figure would count
  only the disclosures the tool failed to notice and silently credit it for the ones it caught by
  refusing. The number reported is what the sanitizer would have *allowed through*; the would-be-
  blocked count (1/150 here, because the corpus rarely repeats a value) is a separate column.
- **The utility number is a lexical proxy, and the `redact-all` arm is what proves it rather than
  a caveat asking to be believed.** Blanket redaction scores *at least as high* as the default
  policy (0.575 vs 0.555), because generalising an address to "an address in the UK" adds words the
  raw query never held, lengthening the sanitized vector without adding to the dot product — the
  strategy that preserves the most meaning is the one a lexical metric punishes. The note stating
  this is generated from the observed sign of the difference, so it reverses if the ordering does.
- **The `mismatched` arm is the reference point that makes the protected number readable.** On this
  template-generated corpus, unrelated queries already score 0.024 lexically; without that baseline
  a protected 0.555 could not be told from the templates leaking through. Report the difference.
- **The LLM-as-judge is the third place the network-boundary invariant is relaxed**, after the
  semantic detector and the LLM rewriter. It shows a model *both* versions, so the raw query
  leaves the machine, and it goes through the same `get_raw_text_client` gate — off unless
  `ALLOW_RAW_QUERY_TO_PROVIDER`, exempt only when a client is passed explicitly (as tests do). Its
  only mitigation specific to this module is that the corpus is synthetic; that is a property of
  the corpus, not the code. The judge is itself unvalidated — one model's opinion, no agreement
  study, an unanchored ordinal scale — and is reported as an indicator with provider and model
  named, never as a utility score. The prompt is a **guess**, like `DEFAULT_SYSTEM_PROMPT`.
- **Every CSV and figure is byte-identical run to run, and a test checks it.** `report.py` fixes
  the float format and strips the version/timestamp matplotlib embeds in a PNG. **Latency is the
  one number kept out of the CSVs** — it is wall-clock and moves by tenths — and lives only in the
  summary headline, marked approximate, matching §11's treatment. `summary.md` carries a timestamp
  and the commit, so it is the one file that changes by design; the CSVs are the data.
- **`summary.md` records `commit+dirty` when the tree is uncommitted.** A number produced from
  uncommitted code cannot be regenerated by anyone else, and that is worth knowing when the table
  is read rather than months later. The similarity backend is read off the run, not the request,
  so an `auto` that fell back to TF-IDF is visible rather than silent.

### Honesty constraints

Nothing in `eval/` is fitted to the corpus and no number feeds back into the engine — the same
constraint as every benchmark script, now covering four more modules. What the harness measures and
what it does **not**: detection/scoring/leakage are real measurements *on synthetic, well-formed
Faker text* and are not evidence about real-world messy input; risk agreement measures whether the
scorer reproduces *this rubric*, not whether the rubric is right, because every weight on both sides
is a researcher-assigned prior; and **the utility figure is a proxy, not utility** — cosine
similarity between two strings, defaulting to a lexical measure, is necessary for a useful answer
but not sufficient for one. A query can keep its wording and lose the one detail its answer needed,
and no arm here except the unvalidated judge would notice. No usability study has been run; phase 9
delivers the artifact one *could* use. The `sentence-transformers` embedding backend is an optional
extra, not pinned in `requirements.txt` (it pulls in PyTorch and downloads weights), so any number
produced with it names its model and is not reproducible from a clean checkout alone.

---

## 15. Usability-study instrumentation

Entry points: `StudyStore(path=None, raw_query_mode=None)` in
`ppassist/logging_store/study.py`; the four study routes in `backend/app.py`; the consent gate and
telemetry in `frontend/`; and `scripts/analyze_study.py`. The purpose is to make a human evaluation
(15–25 participants, GDPR-compliant) *possible and defensible*, not to have run one.

| Piece | Holds |
| --- | --- |
| `ppassist/config.py` | `StudyRawQueryMode` (**hash / omit only, no `plain`**) and the `STUDY_RAW_QUERIES` setting, recorded in `run_metadata()`. |
| `ppassist/logging_store/schema.py` | The `study_events` DDL, added at **schema version 2** — the first real use of the migration mechanism. |
| `ppassist/logging_store/study.py` | `StudyStore` (`record` / `by_participant` / `all` / `count` / `delete_participant` / `export_csv` / `to_dataframe`), `StudyEvent`/`StudyRecord`, `StudyEventType`, `StudyCondition`, `AcceptedSuggestion`. |
| `backend/` | `POST /study/consent`, `POST /study/event`, `GET /export/study.csv`, `DELETE /participant/{id}`; the request/response bodies field by field in `schemas.py`. |
| `frontend/` | `components/ConsentGate.tsx`, `hooks/useStudy.ts`, `lib/study.ts` (participant id, enrolment, `acceptedSuggestions`, `buildTaskEvent`), and the `App.tsx` wiring. |
| `scripts/analyze_study.py` | Loads the export or the DB, prints completion rate and per-condition means, writes two figures and a `study_summary.json`. Phase 18 (§22) added the paired statistics, the thematic pass and the `study_results.json` synthesis on top; the descriptive layer described here is unchanged. |

### Facts a future session must not re-derive

- **The study log cannot hold a participant's query in clear text, structurally.** `study_events`
  has no plaintext column; the most it retains is `final_query_sha256`, and only under `hash`. This
  is the same shape of guarantee as the interaction store's missing `mapping` column, and
  `test_study_store.py` proves it the same way — writing a distinctive query and reading the file
  back as **bytes**. `StudyRawQueryMode` has **no `plain` member**, so `omit` (the default) and
  `hash` are the only options, and `omit` keeps nothing. `hash` is not anonymisation — an unsalted
  SHA-256 of a short query falls to a dictionary attack — and is offered only to match repeated
  queries across a participant's tasks.
- **`participant_id` is anonymous by construction.** The interface mints a random UUID; nothing in
  the project has a field for a name, email or account. Anonymity is a property of the code, not a
  promise in the paperwork.
- **Consent is a row, not a flag, and it is the completion-rate denominator.** A `consent` event
  enrols a participant who has not yet done a task, so completion rate = participants who completed
  ≥1 task ÷ enrolled participants needs both event kinds. A participant who consents and leaves is
  still counted and still erasable.
- **Withdrawal is a delete that vacuums.** `DELETE /participant/{id}` erases every row for the id
  and rebuilds the file, the same erasure `delete_session` performs, with the same honest caveat
  that the OS/filesystem/SSD may retain freed blocks. It is idempotent and does not 404 an unknown
  id — the endpoint must not be an oracle for which participants exist, exactly as the session
  endpoints are not.
- **The endpoints touch no provider and recompute nothing.** `/study/event` records what the
  interface measured; it does not re-derive edits or acceptance server-side, so a row is a faithful
  record of what the participant saw and did. The export is every participant's rows at once, which
  is safe only because the log is anonymous and the server is loopback — the same local-first
  argument as the rest of `backend/`.
- **Telemetry definitions are study-design choices, and are documented as such.** `edit_count`
  counts *revisions* (distinct analysed queries after the first), which coalesces keystrokes and
  measures "did seeing the risk change the query"; `suggestions_accepted` counts entity types left
  at the offered strategy (passive acceptance = trust in defaults); `time_on_task_ms` starts when
  the participant passes the consent gate. None of these is a measured constant; a study that varies
  them must say so, as with `ANALYZE_DEBOUNCE_MS`.
- **The `study_events` file is shared with `interactions`.** `StudyStore` opens the same `DB_PATH`
  and runs the same `migrate()`, so a test injecting a `LogStore` on `tmp_path` keeps the study rows
  beside it rather than in the configured database — the lifespan opens the study store at the
  logging store's own path for exactly this reason.

### Honesty constraints

**No usability study has been run, and `analyze_study.py` computes no finding.** It aggregates
whatever rows exist; on a developer machine those come from mock or walkthrough data and are not
evidence about usability, comprehension or trust. The script says so on every run. This phase
delivers the *instrument* a study could use — a consent gate, anonymous withdrawable logging, an
export, an analysis — and nothing about participant behaviour. Running a real study, with ethics
approval and a described sample, remains future work (`docs/limitations.md` §12). Unlike the
interaction store, whose `plain` default the evaluation needs, the study store defaults to `omit`:
data minimisation is the right default for identifiable human subjects, and a study opts *in* to
keeping anything.

---

## 16. Tooling note

`mypy --strict` and `ruff check` both pass. Both are pinned in `requirements.txt`
(mypy 2.3.0, ruff 0.15.22) so the check is reproducible on a clean checkout, as is
`pandas-stubs 3.0.3.260530`, which exists only so `to_dataframe` type-checks. The mypy overrides
also cover the optional training libs (`torch`/`transformers`/`datasets`/`seqeval`/`tokenizers`),
so `mypy --strict` passes whether or not `requirements-train.txt` is installed — the same treatment
`sentence_transformers` gets, and `scipy` (pinned 1.18.0, and named in `requirements.txt` as a direct
dependency although scikit-learn already required it — the study's paired tests import it). Python
suite: **767 tests** (`.venv/bin/python -m pytest`, or `.venv\Scripts\python.exe -m pytest` on
Windows — §6) — 754 at phase 19, plus 2 for the
`CrossOriginGuard` CSRF hardening added in a later security-audit pass (§12), plus 11 for the
phase-20 merge truncation (10 unit tests and a doctest on `_truncate_to_remainder`); the four
`test_model_training.py` cases that need the training extras `importorskip` and skip cleanly on a
core-only checkout, and the whole suite still makes no network call (the model tests build a tiny
in-process model, offline; the Enron tests run on tiny fake-maildir fixtures and never download the
corpus; the setup-API tests drive `OllamaAdmin` through an injected `httpx` transport and never spawn
a process; the study-analysis tests construct every participant, transcript and code inline). Note
that `scripts/` is a real package (`scripts/__init__.py`) rather than an implicit namespace one:
without it `scripts/analyze_study.py` resolves under two module names once a test imports it as
`scripts.analyze_study`, which `mypy --strict` rejects outright. Frontend: **112 tests**
(`npm test`, vitest + jsdom)
and `npm run typecheck`. Frontend dependencies are pinned exactly — no `^` or `~` in
`frontend/package.json` — and `package-lock.json` is committed, for the same reproducibility
reason `requirements.txt` is pinned.

The whole gate runs from one entry point: `scripts/test.sh` (ruff → `mypy --strict` →
pytest+doctests → the frontend's typecheck+vitest, `--python-only` to skip the frontend), and
`make test` is its alias. The `Makefile` wraps the other documented commands the same way
(`setup`, `gen-data`, `run-backend`, `run-frontend`, `eval`, `errors`, `limitations`, `lint`,
`study`, `clean`), so a target
and the README describe the same command.

**Onboarding (`setup.sh` / `start.sh` / `scripts/doctor.sh` / `scripts/setup_ollama.sh`).** Four
Bash scripts make a fresh machine a two-command experience — `./setup.sh` then `./start.sh` — for a
user who knows no Python, Node or LLM tooling. `scripts/lib_common.sh` is the shared helper library
(colours, status lines, `.env` read/write, a `find_python` that picks a usable 3.11–3.13 interpreter
and rejects one too new for the pinned wheels, and HTTP readiness polling). `setup.sh` is idempotent
(reuses a working venv, skips installs when everything already imports, bootstraps `pip` via
`ensurepip` for uv-created venvs that omit it), `start.sh` launches the API + interface together with
a signal-trapped clean shutdown, `doctor.sh` is a read-only PASS/WARN/FAIL health check with the fix
for each item, and `setup_ollama.sh` does the install→serve→pull dance in the right order (the naive
`ollama serve && ollama pull` deadlocks because `serve` never returns). `make quickstart/start/doctor/
ollama` alias them. These are developer-experience wrappers: none touches `ppassist/`, `eval/`, a
measured number, or determinism.

**Windows launchers (`setup.ps1` / `start.ps1` / `scripts\doctor.ps1` / `scripts\setup_ollama.ps1` /
`scripts\run_backend.ps1` / `scripts\run_frontend.ps1`, `scripts\lib_common.ps1`, plus `setup.bat` /
`start.bat`).** PowerShell mirrors of the Bash set, one-for-one in behaviour, so Windows is the same
two-step experience — double-click `setup.bat` then `start.bat`. The `.bat` wrappers invoke PowerShell
with `-ExecutionPolicy Bypass` so a beginner never hits the "running scripts is disabled" wall;
`lib_common.ps1`'s `Find-Python` prefers the `py -3.x` launcher to pick a supported interpreter, the
venv path is `.venv\Scripts\python.exe`, and `start.ps1` cleans up with `taskkill /T` (Windows does not
kill child processes with the parent, unlike the `.sh` trap). **The Python core is already
cross-platform** (pathlib throughout, no `subprocess`, no POSIX-only paths), so these add no runtime
code — only launchers. They were written on macOS and were for a long time **not executed on Windows**;
`doctor.ps1` is the user's end-to-end self-check.

**They have now been run on Windows** (Windows 11, Windows PowerShell 5.1 via `setup.bat`'s own
invocation path, Python 3.12.10, Node 24.16.0), and the first real run found **two defects that a
PowerShell 7 audit structurally could not see** — both in how 5.1 treats *native* commands, and both
fixed. A future session must not re-derive them:

- **Windows PowerShell 5.1 strips embedded double quotes from a native command's arguments.**
  `Get-PythonMinor`'s probe, written `print("%d.%d"%tuple(sys.version_info[:2]))`, reached python as
  `print(%d.%d%tuple(...))`, died with a `SyntaxError` and exited 1 — so **every** interpreter on the
  machine was recorded as "no version reported", `Find-Python` returned nothing, and setup ended in
  *"No suitable Python found"* on a machine with a perfectly good 3.12 on `PATH`. This is the bug the
  §16 Python-discovery work was trying to prevent, hiding one layer below it: discovery was correct
  and the *probe* was broken. The same spelling appeared in four more places — the
  `find_spec("en_core_web_lg")` check in `setup.ps1`, `start.ps1` and `doctor.ps1` (each reporting an
  installed model as missing, so setup re-downloaded 600 MB on every run and doctor printed a FAIL for
  a healthy install) and `node -p 'process.versions.node.split(".")[0]'` in two (a current Node 24
  reported as older than 20). Probe source is now written **quote-free** (`chr(46)`) or with doubled
  single quotes (`''...''`), and the Node major is split in PowerShell rather than in JS. PowerShell 7
  quotes natives correctly, which is exactly why the macOS audit passed.
- **In 5.1 a native command's stderr becomes an ErrorRecord, and under `$ErrorActionPreference='Stop'`
  that is a *terminating* error.** `setup.ps1` and `start.ps1` both set `'Stop'`, so the "are the
  dependencies already installed?" probe — which is *meant* to fail on a fresh venv — aborted setup
  with a raw `NativeCommandError` before installing anything. The guard the scripts set for this,
  `$PSNativeCommandUseErrorActionPreference = $false`, **only exists in PowerShell 7.3+**; in 5.1 it is
  an unused variable, so on the double-click path it does nothing. `Invoke-Quiet` and `Invoke-Native`
  in `lib_common.ps1` now neutralise the preference around every native call and return the exit code,
  so the save/restore is in one place rather than at each call site. `Get-PythonMinor` had always done
  this dance by hand — that was the clue, and the rest of the scripts simply had not followed it.

Also added: **`scripts/test.ps1`**, the one member of the Bash set that had no PowerShell mirror (8
scripts against 7), so the documented verification gate can be run natively on Windows — where neither
`make` nor `bash` is installed by default, making the `.ps1` set the supported path rather than a
convenience. The `Makefile` gained an `ifeq ($(OS),Windows_NT)` arm selecting `.venv/Scripts/python.exe`
and the `.ps1` launchers; `$(OS)` is set by Windows and unset elsewhere, so the POSIX behaviour is
untouched.

They have since been **audited under PowerShell 7.6.4 on macOS**: all seven parse clean through
`[System.Management.Automation.Language.Parser]::ParseFile`, none uses PowerShell-7-only syntax (the
`.bat` wrappers invoke `powershell`, i.e. Windows PowerShell **5.1**, so a ternary or `??` would break
the double-click path), and `lib_common.ps1`'s helpers were unit-tested directly. Four facts a future
session must not re-derive:

- **`Set-EnvValue` must not use `Set-Content -Encoding ascii`.** It silently rewrote every non-ASCII
  character in `.env` as `?` — switching the provider corrupted unrelated lines. `-Encoding utf8` is
  not the fix either: it is BOM-less only in PowerShell 7, and 5.1 would prepend a BOM that
  python-dotenv reads into the first key's name. It now writes through
  `[System.IO.File]::WriteAllLines` with an explicit BOM-less `UTF8Encoding`, which is correct on both.
- **The `.env` readers must agree with python-dotenv, because that is what the app reads the file
  with.** Both `Get-EnvValue` (ps1) and `env_get` (sh) returned the raw text after the first `=`, so a
  valid `LLM_PROVIDER="ollama"`, a trailing space, or an inline comment missed every arm of the
  provider `switch`/`case` and was reported as unrecognised while the app worked fine. Both now
  normalise identically (quotes stripped, inline comment stripped only when unquoted, `export` prefix
  and spaces around `=` accepted); ten cases are pinned as agreeing across ps1, sh **and**
  `dotenv_values` itself.
- **`ollama pull` needs its exit code checked** — both scripts printed "model pulled" after a failed
  pull and sent the user on to a provider error with no cause.
- **Windows Python discovery was too narrow, and "No suitable Python found" was unactionable.** A
  real Windows install failed on 3.13 — a *supported* version — so the cause was detection, not the
  dependency window. Four independent defects, each sufficient on its own: discovery consulted only
  `PATH` and `py -3.x`, so a Python installed without "Add to PATH" was invisible; the zero-byte
  **Microsoft Store alias** stubs in `WindowsApps` satisfy `Get-Command`, so `python` looked present,
  opened the Store when probed, reported no version and was silently rejected; `Invoke-PyCmd` split
  the command on spaces, shredding `C:\Program Files\Python312\python.exe` into `C:\Program` plus
  arguments; and in Windows PowerShell 5.1 a native command's stderr becomes a *terminating* error
  under `$ErrorActionPreference='Stop'`, which the `py` launcher triggers merely by reporting that a
  version is absent — aborting the probe chain so later candidates went unexamined. Discovery now
  also reads `py --list-paths`, the standard install roots and the registry; `Split-PyCmd` decides on
  path *shape* rather than existence (a mistyped path must not fail as `C:\Program`); `Get-PythonMinor`
  neutralises `$ErrorActionPreference` around the probe and accepts only `^\d+\.\d+$`; and
  `Show-PythonDiagnostics` lists every interpreter found with the reason each was rejected, so "no
  Python at all" and "only a 3.14" are distinguishable. It advises installing **only** when nothing
  usable was found.
- **The 3.11–3.13 window is correct and was verified against PyPI, not assumed.** spaCy 3.8.14 has
  **no cp314 Windows wheel**, so 3.14 would fall back to a source build and fail on a missing C
  compiler — the upper bound is real. 3.13 *is* supported: spaCy 3.8.14 requires `thinc>=8.3.12,<8.4.0`
  and thinc 8.3.12/8.3.13 both ship cp313 Windows wheels. (Latest thinc, 9.1.1, has none — but it is
  outside spaCy's pin, so pip never selects it. Do not widen the window on the strength of that
  number.)
- **`$VenvPython` is chosen at runtime** (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python`
  elsewhere), so the whole setup flow can be exercised off-Windows instead of only in the place it is
  hardest to debug. The Windows branch is unchanged, and `setup.ps1` now runs end-to-end on macOS.
- **`.gitattributes` is deliberately surgical, not `* text=auto`.** The committed corpus is
  byte-identity-checked (§7 pins its md5 and a test asserts it), so a blanket renormalisation rule
  could invalidate every evaluation in the repo. Only `*.bat`/`*.cmd` (CRLF, for cmd.exe), `*.sh` (LF,
  or the shebang gains a `^M`), `*.ps1` (`text`, no forced EOL — PowerShell parses LF fine on Windows)
  and `*.jsonl` (`-text`, never touched) are listed.

**In-app setup (`backend/ollama_admin.py` + `backend/setup_api.py`, `frontend/.../SetupPanel.tsx`).**
So a beginner can get a real, free, local model running *from the web app* — no terminal. Four routes
(`GET /setup/status`, `POST /setup/ollama/serve`, `POST /setup/ollama/pull` streaming SSE progress,
`POST /setup/provider`) let the interface detect Ollama, start its server, download the model with a
live progress bar, and switch the provider, persisting `LLM_PROVIDER` to `.env` and clearing the
settings cache so `/health` and `/query` pick it up (a switch is then recorded on future rows by
`run_metadata()` like any other config). This is **server-ops, deliberately outside the measured core**:
`OllamaAdmin` lives in `backend/`, never `ppassist/`, runs a **fixed** `ollama serve` argv (no shell), pulls
the **configured** model name (never one from the request), and returns **no secret** — `openai_key_present`
is a boolean and the OpenAI key is set in `.env`, never collected in the browser (a 400 refuses selecting
`openai` until a key exists). Same safety envelope as the rest of `backend/`: loopback bind + CORS
allow-list. It calls no provider, runs no pipeline and writes no logged row. The one-time Python/deps
bootstrap still cannot come from a browser (the backend must exist to serve the UI), so it stays a
launcher; everything *after* the app is up is in the panel. 9 new backend tests
(`tests/test_setup_api.py`, offline via an injected transport) + 12 new frontend tests
(`SetupPanel.test.tsx` and client-stream tests); `SetupStatusResponse`/`SetupProviderRequest` are pinned
field-for-field by `tests/test_wire_contract.py`. No measured number moves and `detector_mode` stays
`presidio`.

Two correctness fixes rode along with the onboarding work, both required for a fresh checkout to run
at all. **`.env.example` now defaults to `LLM_PROVIDER=mock`** (was `openai`), so `cp .env.example
.env` — the README's own instruction, and what `setup.sh` does — yields an interface that runs
immediately with no API key rather than one whose `/query` fails; §11's provider-default discussion is
unchanged (the *code* default in `config.py` is still `openai`, and the mock exemption in
`get_raw_text_client` is why a mock `.env` is safe). **`backend/settings.py`'s `cors_origins` gained
`NoDecode`**: newer pydantic-settings JSON-decodes a complex field (the tuple) at the source stage
*before* the `mode="before"` validator runs, so the natural `CORS_ORIGINS=a,b` line in `.env` raised
a `SettingsError` and stopped the server from starting — a latent bug that only surfaced once a `.env`
existed. `NoDecode` disables that pre-decode so the splitter validator sees the raw string; the
comma-separated `.env` spelling is the one that works (a JSON array in the env file no longer does,
but it was never documented). Pinned by `test_cors_origins_parse_from_a_comma_separated_dotenv` and
`test_a_single_cors_origin_dotenv_is_a_one_tuple` (the 2 tests taking the suite 675 → 677).
`test_judge_is_refused_without_the_gate` was made hermetic in the same pass — it now pins a non-mock
provider with the gate closed instead of leaning on the old `openai` default, since the new mock
`.env` would otherwise let the judge run under the mock exemption. `tests/test_reproducibility.py` is the one place the
end-to-end determinism contract is pinned — build-CLI byte-identity, the CLI default seed being the
configured `SEED`, and a real-stack pipeline reproducing exactly in both arms — and it is the
evidence for the claim that there is no global RNG state and therefore no `seed_everything()` to
call (the seed is passed explicitly wherever randomness lives; see README *Reproducibility*).

The suite makes **no network call and needs no API key**. The OpenAI backend is exercised through
an injected SDK double, the Ollama backend through an `httpx.MockTransport`, and every pipeline
and API test injects a `MockClient`. That is a requirement rather than a convenience: a suite that
silently called a paid provider would be unreproducible and would send whatever text it held to a
third party. Every API test also injects a `LogStore` and a `StudyStore` on `tmp_path` — a test
that wrote to `data/ppassist.db` would mix fixture rows into a study's real record.

The frontend suite inherits the rule and enforces it the same way: `vitest.setup.ts` stubs a
`fetch` that **throws**, naming the URL it was asked for, so a test that forgets to install a
double fails loudly instead of quietly succeeding against whatever server happens to be running on
the developer's machine.

---

## 17. Custom detection model (trained token classifier)

Entry points: `python -m ppassist.model_training.train` and
`python -m ppassist.model_training.evaluate_model`; at runtime the layer is
`TrainedNERDetector` in `ppassist/detection/trained_ner.py`, selected by
`detector_mode` in `{regex, presidio, trained, ensemble}`. This is the project's
**one learned component** — a compact token classifier (`roberta-base`)
fine-tuned to tag sensitive spans, most importantly the semantic/relational
categories regex and off-the-shelf NER miss.

**It does not fine-tune the generative chat model.** GPT and LLaMA stay as-is,
reached over the network exactly as in §11; what is trained here is a *detector*
whose spans feed `merge` like any other layer. Five modules, all with their
heavy imports (`torch`/`transformers`/`datasets`/`seqeval`) deferred inside
functions:

| Module | Holds |
| --- | --- |
| `model_training/labels.py` | The BIO scheme derived from `EntityLabel` (13 gold types, `DATE` excluded — no gold to learn), `LABELS`/`label2id`/`id2label`. Pure stdlib. |
| `model_training/prepare_data.py` | Corpus JSONL → tokenizer-aligned BIO `DatasetDict`. `align_labels` is a **pure function** (offsets + word ids + spans → label ids), unit-tested with no model. Seeded adversarial augmentation (case / affix / concat, offset-safe). |
| `model_training/train.py` | HF `Trainer`, per-epoch validation seqeval, early-stop on val F1, saves best model + tokenizer + `label_map.json` + a run summary. `set_seed`; CPU by default. |
| `model_training/evaluate_model.py` | seqeval P/R/F1 per type + overall on the committed test split → `eval/results/trained_model_metrics.csv` + F1 chart; the honest synthetic→real generalisation notes. Self-contained writers (must not import `eval/`). |
| `detection/trained_ner.py` | `TrainedNERDetector`: lazy load, word-level BIO decode to `Span`s. **Fail-loud**, not fail-open. |

### Measured baseline

One real short run — `roberta-base`, **CPU**, 2 epochs, 500 generated train
examples (+0.3 adversarial ≈ 650) / 120 validation, batch 8, seed 42. Regenerate
with `make train && make eval-model` (writes `eval/results/trained_model_*`):

| Split | Micro F1 | Macro F1 | Notes |
| --- | ---: | ---: | --- |
| validation (best) | 0.996 | — | early-stop metric |
| **synthetic test (held-out)** | **0.997** | **0.983** | P/R 0.997, 339 entities |
| perturbed synthetic (robustness probe) | 0.979 | — | Δ **−0.018** vs clean |
| real text (synthetic→real gap) | — | — | **unmeasured; no real corpus** |

Per-type F1 on the test split is 1.000 for eleven of thirteen types; the
exceptions are `CREDIT_CARD` 0.800 (one miss of three, so recall 0.667) and
`PHONE` 0.980 (precision 0.962). **These are measured, not estimated** — and
they are entity-level seqeval on the *model alone*, a different measurement from
the span-IoU harness in §14.

### Facts a future session must not re-derive

- **0.997 is template memorisation, not a real-world advantage, and must never
  be quoted as "trained beats Presidio 0.997 vs 0.799".** The corpus is
  template-generated and the model trains on that same distribution, so near-1.0
  is the *expected* result and is exactly the "a detector could score well by
  learning the templates" risk the Enron real-text pipeline (§18) exists to let a
  future study measure. The two
  numbers are also not commensurable: 0.997 is entity-level seqeval on the model
  alone; §8's 0.799 is exact-offset span matching and §14's 0.875 is span-IoU,
  both through the full merged engine. The honest
  headline is "high on synthetic, unmeasured on real".
- **The synthetic→real gap is unmeasured, and `evaluate_model` says so rather
  than inventing a number.** There is no *annotated* real-text set yet. The
  pipeline to build one now ships (`data_gen/enron_loader.py` + phase 14, §18),
  but building the instrument is not running it: no human has annotated a subset,
  and machine `candidate_spans` cannot be ground truth for the detector under
  test (labelling circularity). The generated notes report the gap as future work
  and print instructions to supply a gold file via `--real-eval PATH` (the output
  of `build_enron_eval.py finalize`). Do not fabricate an Enron subset to fill
  this in. The `perturbed synthetic` arm is
  a *surface-robustness probe*, not the gap: the model was trained with those
  same perturbations, so its −0.018 drop shows the augmentation took, not that it
  transfers to real data. It is labelled synthetic everywhere it appears.
- **The trained layer is fail-loud; the semantic layer is fail-open, and the
  difference is deliberate.** Semantic detection is an optional enhancement over
  a working engine, so it returns no spans on failure. `trained`/`ensemble` mode
  is an explicit statement that the model *is* (half) the engine, so a missing
  model or missing extras raises `TrainedModelUnavailableError` with remediation
  rather than reporting a broken privacy detector as a clean query — the same
  rule `detect()` follows for the pattern and Presidio layers.
- **`detector_mode` defaults to `presidio`, which is byte-for-byte the old
  engine, so no committed benchmark moves.** `pattern` + `address` are present in
  every mode — a checksum-validated identifier or postcode-anchored address is
  evidence a statistical model must never overrule. `test_default_stack_is_unchanged_from_presidio`
  pins the default; `benchmark_pipeline.py` and the §8/§14 numbers are unaffected
  because nothing runs the trained layer unless a mode is chosen.
- **The MEDICAL_CONDITION gap is the real, defensible win — but stated
  carefully.** §8/§9/§10 all collapse onto one limitation: `MEDICAL_CONDITION`
  had *no detector at all* (recall 0.000). The trained layer gives it one, and in
  `ensemble` it tags `type 2 diabetes` where the old engine tagged nothing. That
  is a genuine capability addition (a detector where there was none), but whether
  it detects *real* conditions is unmeasured — the same synthetic caveat as every
  other number here. Adding the trained layer is the honest way to close this,
  where the gazetteer §9 warns against was not.
- **`merge` is why the trained layer's messy spans do not hurt.** On an email the
  model can emit fragments (`amy`, `.`, `fletcher@example.co.uk`) because BIO
  decoding splits on the dot; in `ensemble` the pattern/Presidio layer's single
  validated `EMAIL` span outranks them in `merge`, exactly as designed. This is
  the concrete reason the deterministic layers stay in every mode instead of the
  model replacing them.
- **The test split is never trained on, and the alignment is byte-exact.** Train
  and validation are generated *fresh* from the seeded generator and filtered to
  share no text with the committed `synthetic_test.jsonl` (the yardstick §14 and
  everything else reports on); augmentation touches train only. `align_labels`
  labels the **first** sub-token of each word and `-100`s the rest, so one word
  scores once; it is a pure function with a doctest, so the correctness that
  matters most needs no model to check.
- **`roberta-base` is the default because its byte-level tokenizer gives exact
  offsets.** `deberta-v3-small` (the other suggested model) is SentencePiece and
  its fast-tokenizer offset mapping has historically been unreliable, which the
  BIO alignment cannot tolerate; it remains selectable (`--model-name`) if
  `sentencepiece` is installed. Model, epochs, lr and batch size are all CLI
  flags recorded in the saved `train_config.json`.
- **MPS hangs on this stack; CPU is the reliable and reproducible path.** A
  `--use-mps` run on torch 2.13.0 wedged in an uninterruptible wait and produced
  nothing, so the committed run is CPU. `set_seed` fixes Python/NumPy/Torch RNG so
  a CPU run reproduces, but — as in §11 — determinism stops at float kernels: a
  different machine or BLAS thread count can shift the weights. Any reported model
  number must name the device, which `training_summary.json` does.
- **`models/` is gitignored.** A fine-tuned checkpoint is a build product
  (hundreds of MB, regenerable from the seeded run) and, were it ever trained on
  real text, could carry residual personal data — two independent reasons it is
  output, not source. The label map and the run metrics that *do* belong in the
  write-up live in `label_map.json` and `eval/results/`.

### Honesty constraints

Nothing in `model_training/` is tuned against `data/synthetic_test.jsonl`: the
split is loaded and scored once, never fed back. Every headline above is on
**synthetic, template-generated text** and is not evidence of real-world
detection; the one measurement that would settle that — the synthetic→real gap —
is deliberately left unmeasured rather than faked, and is the clearest piece of
future work in the project (`docs/limitations.md`). The near-perfect synthetic F1
should be presented as *what an easy, self-authored corpus permits*, alongside
the §8 engine numbers and the same synthetic-data caveat, never as a standalone
accuracy claim.

---

## 18. Real-text (Enron) evaluation pipeline

Entry points: `ppassist.data_gen.enron_loader` (the pure library) and
`scripts/build_enron_eval.py` (`build` / `finalize`, the wiring that may touch the
detector). This is the answer to the single sharpest weakness in §8–§17: **every
committed number is measured on synthetic, self-authored text.** The pipeline
builds an evaluation set from the public Enron corpus so detection *can* be
measured on real, human-written email — but it is the **instrument, not a
measurement**: no human has annotated a set, so nothing here moves a number yet.

Two products, kept deliberately distinct:

| Product | Built by | Shape | For |
| --- | --- | --- | --- |
| **(a) Unlabelled realistic text** | `sample_documents` → `EnronDocument` | `{id, text, source}` — **no spans, no gold_risk** | Qualitative review and robustness (does the engine run on real text; span-count distributions). *Not* a metric input — it has no ground truth. |
| **(b) Hand-annotatable subset** | `build_annotation_template` → `AnnotationItem` | `{id, text, source, annotated, spans:[], candidate_spans:[…]}` | A human labels `spans`; `load_annotated` then returns `SyntheticExample`s in the **corpus schema**, which `eval.corpus.load_split` reads unchanged. |

Flow: acquire the corpus explicitly (`download_enron`, ~1.7 GB, never
auto-called) → `build_enron_eval.py build` writes the unlabelled set, the
annotation template (with detector-suggested candidates), and `ANNOTATE.md` → a
human fills `spans` and sets `annotated:true` → `build_enron_eval.py finalize`
runs `load_annotated` and writes `enron_gold.jsonl` (`{id,text,spans,gold_risk}`)
→ pass that to `--real-eval` (§17) or `load_split` (§14).

### Facts a future session must not re-derive

- **No annotation is fabricated, structurally.** `build_annotation_template`
  writes `annotated:false` and an **empty** `spans` on every item; the machine's
  guesses go in `candidate_spans` and nowhere else. `load_annotated` reads only
  `annotated:true` items and only their `spans`, ignoring `candidate_spans`
  entirely. So until a human labels the file, `finalize` yields nothing and the
  synthetic→real gap stays unmeasured — the honest state. Pinned by
  `test_build_template_leaves_human_spans_empty` and
  `test_load_annotated_ignores_candidate_spans`.
- **Machine suggestion and human truth use different vocabularies, on purpose.**
  `candidate_spans.entity_type` is a free string (the detector's open vocab — it
  can be `DATE`, a Presidio label with no gold counterpart), while confirmed
  `spans` are `LabeledSpan`s over the **closed** `EntityType`. A suggestion the
  annotator did not accept therefore cannot even parse as ground truth by
  accident.
- **The loader imports no detector, so the `data_gen`→`detection` boundary
  (§2) holds.** Ground truth derived from the detector under test would be
  circular. The candidate pre-fill is an *injected* `CandidateProvider`; the
  detector-backed one lives in `build_enron_eval.py`, exactly where `eval/corpus`
  puts the detection pass and never in `data_gen`. This mirrors the project-wide
  rule that detectors are injected, not hard-wired (coding rule 5).
- **Sampling is seeded and deterministic across machines.** `sample_documents`
  enumerates files in a **sorted** order (filesystem order is arbitrary),
  `random.Random(seed).shuffle`s the *paths*, then walks them cleaning each until
  `count` bodies fall in the length window. Shuffling paths rather than sampling
  after cleaning makes the choice depend only on the path list and the seed, not
  on how many messages happened to be too short. Pinned by
  `test_sample_documents_is_deterministic`.
- **`load_annotated` re-checks offsets against the text.** Constructing each
  `SyntheticExample` runs its `text[start:end]==value` validator, so a mistyped
  human offset raises rather than silently corrupting the yardstick. `LabeledSpan`
  alone only checks `len(value)==end-start`; the text check is what catches a
  right-length wrong-place span (`test_load_annotated_rejects_offset_mismatch`).
- **The unlabelled product has no `spans`/`gold_risk` fields at all.** Giving it
  an empty `spans` and `gold_risk:0.0` would let a metric harness treat real text
  as a *clean* synthetic example and count every true detection as a false
  positive. `EnronDocument` structurally cannot be mistaken for a labelled row
  (`test_enron_document_carries_no_gold_labels`).
- **`gold_risk` for an annotated example comes from the same rubric as the
  synthetic corpus** (`compute_gold_risk` over the confirmed entity types), so
  `risk_eval` treats both corpora identically. This is allowed — `risk_rubric` is
  part of `data_gen`, not `scoring`.
- **Cleaning is readability-only and claims no de-identification.** `clean_body`
  truncates at reply/forward markers, drops quoted (`>`) lines and collapses
  blanks; it does **not** remove signatures or PII. Claiming automated
  anonymisation here would be dishonest — the residual PII is the annotator's to
  find and the whole reason the files stay local.
- **Every Enron-derived file is git-ignored and evaluation-only.** The corpus is
  real correspondence from people who did not consent; `data/enron/*` is ignored
  (weights-style: a build product that could carry personal data), `download_enron`
  is the one network-touching function and is never implicit, and a run of the
  detection harness on the gold set writes real values into the already-ignored
  `eval/results/` that must still never be committed (§14 note).

### Honesty constraints

Building this pipeline measures **nothing** on real text; there is no benchmark
script and no number in §8–§17 changes. `detector_mode` still defaults to
`presidio`, `enron_corpus_path` defaults unset, and no test needs the corpus, so
a clean checkout is byte-for-byte unaffected. When a study *does* annotate a set,
the resulting numbers are on ~100–150 hand-labelled Enron emails — small, one
annotator unless inter-annotator agreement is also collected, and English
corporate email of a particular era — and must be reported with those caveats,
not as "real-world detection" in general. The synthetic→real gap this enables is
the clearest empirical future work in the project; what phase 14 delivers is the
means to close it, under ethics approval, not the closing of it.

---

## 19. Baselines, ablations and the comparison

Entry points: `python -m eval.compare_all` (writes `eval/results/baseline_comparison.csv` and a
grouped bar chart) and `python -m eval.ablation` (writes `eval/results/ablation_layers.csv`,
`ablation_scoring.csv` and a two-panel chart); the shared machinery lives in `eval/baselines.py`.
This is where an improvement claim becomes **defensible**: every claim is measured against real
baselines on the same 150 queries, and every reported number carries a bootstrap 95% confidence
interval. Three modules:

| Module | Holds |
| --- | --- |
| `eval/baselines.py` | The five conditions `B0`–`B4`, `LayerFactory` (builds each layer once, reports availability, injectable for offline tests), `run_condition` (one condition → per-example `ExampleMetrics`), the three metric functions, and `bootstrap_ci` — the seeded percentile bootstrap every interval comes from. |
| `eval/compare_all.py` | Runs B0–B4 across detection F1, leakage reduction and utility retention with intervals; `baseline_comparison.csv`, the grouped bar chart, and a commentary generated from the numbers. |
| `eval/ablation.py` | The detection-layer ladder (marginal P/R/F1 and leakage-reduction per added layer, *paired* bootstrap) and the risk-score co-occurrence multiplier on-vs-off against gold risk. |

The five conditions: **B0** raw LLM (no protection, no detector, the control); **B1** regex only
(`pattern` + `address`); **B2** Presidio only (off-the-shelf, the external baseline); **B3** the
ensemble without the trained model (`pattern` + `address` + `presidio` + inactive `semantic`, i.e.
the committed §8 engine); **B4** the full system (B3 + the fine-tuned token classifier).

### Measured baseline

Regenerate with `make compare` / `make ablation` (150-query test split, seed 42, TF-IDF, semantic
inactive; B4 needs the gitignored model on disk). **Comparison** — all three axes on 0–1, `[95% CI]`:

| Condition | Detection F1 (IoU≥0.5) | Leakage reduction | Utility retention |
| --- | ---: | ---: | ---: |
| B0 raw (no protection) | 0.000 | 0.000 | **1.000** |
| B1 regex only | 0.693 `[0.645, 0.736]` | 0.549 `[0.502, 0.596]` | 0.770 `[0.732, 0.805]` |
| B2 Presidio only | 0.663 `[0.608, 0.718]` | 0.855 `[0.821, 0.886]` | 0.619 `[0.584, 0.654]` |
| B3 ensemble, no trained | 0.875 `[0.835, 0.909]` | 0.941 `[0.917, 0.963]` | 0.555 `[0.513, 0.598]` |
| **B4 full, with trained** | **0.970 `[0.956, 0.982]`** | **1.000 `[1.000, 1.000]`** | 0.527 `[0.482, 0.572]` |

**Ablation — detection layers**, cumulative and marginal (paired CI on the delta):

| Step | P | R | F1 | Leak | ΔF1 `[95% CI]` | Δleak `[95% CI]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 pattern + address | 0.978 | 0.537 | 0.693 | 0.549 | — | — |
| L1 + presidio | 0.862 | 0.888 | 0.875 | 0.941 | +0.182 `[+0.141, +0.224]` | +0.392 `[+0.355, +0.431]` |
| L2 + trained | 0.942 | 1.000 | 0.970 | 1.000 | +0.095 `[+0.062, +0.132]` | +0.059 `[+0.037, +0.083]` |
| L3 + semantic | 0.942 | 1.000 | 0.970 | 1.000 | +0.000 `[+0.000, +0.000]` | +0.000 `[+0.000, +0.000]` |

**Ablation — co-occurrence multiplier**, against gold risk:

| Arm | on MAE | off MAE | on bias | off bias | on band agr. | off band agr. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| oracle (gold spans) | **0.00** | 4.14 `[3.29, 5.06]` | 0.00 | −4.14 | 1.000 | 0.867 |
| end-to-end | 4.43 | 7.33 `[5.66, 9.04]` | −2.34 | −5.56 | 0.880 | 0.787 |

**These are measured, not estimated** — on synthetic text, with the caveats below.

### Facts a future session must not re-derive

- **B3 and the co-occurrence-on arms are cross-checks by construction, and agreeing is the point.**
  B3's stack *is* the committed §8 engine (semantic inactive), so its F1 **0.875** and leakage
  reduction **0.941** must reproduce §14 exactly; end-to-end co-occurrence-on must reproduce §9's MAE
  **4.43** and bias **−2.34**; oracle co-occurrence-on must be MAE **0.00**. A difference in any of
  these is a wiring defect in one of the two implementations, not a new finding — the same reason the
  harness recomputes §8/§11 numbers a second way in §14.
- **B4's near-perfect numbers are synthetic template memorisation, not a real-world advantage.**
  F1 **0.970**, recall **1.000** and leakage reduction **1.000** are on template-generated text the
  trained model was trained on the distribution of, exactly the risk §17 names. They must **never** be
  quoted as "trained beats Presidio 0.970 vs 0.875 in general": the honest headline is "high on
  synthetic, unmeasured on real", and the synthetic→real gap stays unmeasured (§18) until a human
  annotates a set. The oracle co-occurrence row's recall 1.000 carries the same caveat.
- **The trained-model rows are not reproducible from a clean checkout, and B0–B3 are.** B4, L2 and L3
  read the gitignored checkpoint at `models/`, which is machine-specific — §17's rule that determinism
  stops at float kernels applies, so any B4 number must name the device. A checkout with no model
  reports B4 **unavailable** (a marked row, never a fabricated one); the deterministic B0–B3 and the
  scoring ablation reproduce byte-for-byte.
- **`MEDICAL_CONDITION` is why B4 reaches 1.000 leakage reduction, and this is the real win stated
  carefully.** The trained layer supplies the first detector for the one type §8–§10 collapse onto, so
  the last 5.9% of gold values (Δleak +0.059 at L2, CI excluding zero) come off the wire. That a
  *detector where there was none* helps is genuine; whether it detects *real* conditions is unmeasured,
  the same synthetic caveat as every number here. Adding the trained layer is the honest fix the §9
  gazetteer shortcut was not.
- **Adding Presidio drops precision while raising recall — the ablation shows the trade, not just the
  net.** L0→L1 lifts recall 0.537→0.888 but cuts precision 0.978→0.862 (the statistical layer adds
  false positives the checksum layers never make), for a net ΔF1 +0.182. A single F1 number would hide
  that the layers fail differently, which is the whole justification for the multi-layer design (§8).
- **"Best F1" and "best leakage reduction" need not be the same stack, and B1 vs B2 proves it.**
  B2 (Presidio alone) protects more — leakage reduction 0.855 vs B1's 0.549 — despite a *lower* F1
  (0.663 vs 0.693), because B1's deterministic layers nail checksummed identifiers at precision 0.978
  but miss the names and addresses Presidio catches. No single column ranks the conditions, which is
  why the comparison reports three and the commentary refuses to declare one winner.
- **The commentary is generated from the numbers, never written ahead of them.** Which condition wins
  each metric, and the privacy–utility trade-off sentence, are computed from the summaries — the same
  principle as the utility module's redaction note and the interface's `explainFallback`. If a rerun
  reorders the conditions, the prose reorders with it; a commentary asserting a stale ranking would be
  worse than none.
- **B0 is the control that anchors both trade-off ends, so it runs no detector at all.** `layers=()`,
  `privacy_on=False`: it detects nothing (F1 0.000), reduces no leakage (0.000, the denominator the
  other reductions are relative to), and retains all wording (utility 1.000). Reporting F1 0.000 for
  B0 is literally correct, not a bug — there is no system to detect anything.
- **The bootstrap resamples examples and is seeded, so the intervals sit in byte-identical CSVs.**
  `bootstrap_ci` draws `SEED`-seeded resamples of the per-example records and recomputes the metric;
  the delta intervals in the ablation are **paired** (both stacks scored on the same resample, then
  differenced), which removes the variance the two stacks share and leaves the change's own. Latency is
  deliberately kept out of every CSV here, exactly as in §14, so the reproducibility claim holds.
- **The co-occurrence "off" configuration is built in the harness and never written back.** It is
  `ScoringConfig(co_occurrence_families=())`, constructed for the ablation and discarded; the shipped
  scorer is untouched and `detector_mode` still defaults to `presidio`. On gold spans, on-arm MAE 0.00
  makes off-arm MAE **4.14** exactly the risk the multiplier accounts for, and the negative off-arm
  bias (−4.14 oracle, −5.56 end-to-end) shows removing it worsens the *unsafe* under-estimate — which
  is an argument for the multiplier, not a licence to tune it against this corpus.
- **The semantic layer is inactive in every offline run, so L3 and B3/B4's semantic slot contribute
  exactly 0.000.** It fails open and would send the raw query to a provider, so it stays off unless
  `ALLOW_RAW_QUERY_TO_PROVIDER` is set; `run_condition` records `semantic_live`, and the commentary
  names the inactive conditions. Setting `LLM_PROVIDER=mock` would make it *available* via the mock
  exemption (and add nothing, since the mock returns no valid finding) — so the reported run uses a
  non-mock provider with the gate closed, which is the genuine default.

### Honesty constraints

Nothing in `eval/baselines.py`, `eval/compare_all.py` or `eval/ablation.py` is fitted to the corpus
and no number feeds back into the engine — the same constraint as every other `eval/` module. Every
figure above is measured on **synthetic, template-generated Faker text**, and the bootstrap intervals
quantify sampling noise *within this corpus*, not the far larger uncertainty that the corpus resembles
real input — a resample cannot measure that, and the intervals must never be presented as if it could.
B4's numbers are the sharpest case: near-perfect on synthetic is what an easy, self-authored corpus
permits (§17), the trained checkpoint is machine-specific and gitignored, and the honest comparison is
"our full stack versus these baselines *on synthetic text*", with the real-world question left to the
phase-14 Enron pipeline and a human annotator. Utility retention is the lexical proxy of §14 under a
new name; it is necessary but not sufficient for a useful answer, and the trade-off commentary says so
on every run.

---

## 20. Adversarial robustness suite

Entry point: `python -m eval.adversarial` (writes `eval/results/adversarial_degradation.csv`,
`adversarial_false_positives.csv`, `adversarial_degradation.png` and `adversarial_notes.md`); `run(...)`
runs standalone with the same `directory=`/`factory=` overrides as the other modules. Every other
number in the harness is on the corpus *as generated* — clean, well-formed Faker text. This suite asks
the question that matters for a tool used on text a person actually wrote: **does detection survive
obfuscation?** It rewrites each labelled example into a human-readable but harder-to-detect twin and
re-scores the phase-15 conditions B0–B4 on the clean and adversarial sets side by side.

| Piece | Holds |
| --- | --- |
| `_Segment` / `_to_segments` / `_from_segments` | The perturbation core: an example becomes alternating non-span/span segments, an attack rewrites the segments it wants, and the example is reassembled with **offsets recomputed from the running length** — never searched for — so `text[start:end] == value` holds after an edit that changed a value's length. `_from_segments` raises if it ever does not. |
| The seven attacks (`ATTACKS`) | `spaced_numbers`, `leetspeak`, `homoglyph`, `clause_split`, `relational`, `typos_casing`, `benign_distractor`. Each is `(example, rng) -> Example \| None`, returning `None` when it does not apply, so the applicable subset is the non-`None` results. |
| `_run_attack` | One attack over every condition: builds the applicable clean subset and its perturbed twin, runs both through `run_condition`, and reports **F1 degradation** = clean F1 − adversarial F1 with a *paired* bootstrap CI. |
| `_false_positive_probe` | Precision probe on the clean queries: append a benign distractor and count the induced spurious spans per condition. |
| `_plot_heatmap` / `_notes_markdown` | The attack×condition degradation heatmap, and a notes file whose every quantitative claim is read off the outcomes. |

### Measured baseline

Regenerate with `make adversarial` (150-query test split, seed 42, trained model present, semantic
inactive). **F1 degradation** (clean − adversarial F1, higher = worse), protective conditions:

| Attack | B1 regex | B2 presidio | B3 ensemble | B4 full |
| --- | ---: | ---: | ---: | ---: |
| spaced numbers | **+0.075** | +0.008 | +0.000 | +0.037 |
| leetspeak | +0.011 | +0.242 | +0.215 | **+0.381** |
| homoglyph | +0.097 | **+0.141** | +0.132 | +0.086 |
| clause split | **+0.280** | +0.148 | +0.241 | +0.146 |
| relational | +0.000 | **+0.298** | +0.245 | +0.238 |
| typos / casing | +0.000 | **+0.054** | +0.048 | +0.006 |
| benign distractor | +0.000 | +0.062 | +0.081 | **+0.181** |

B0 (no detector) is 0.000 throughout by construction. **False-positive probe**, induced spurious spans
per clean query (23 clean): B1 **+0.000**, B2 +0.652, B3 +0.652, B4 **+1.130**. **These are measured, not
estimated** — on synthetic text, with the caveats below.

### Facts a future session must not re-derive

- **Structure attacks and content attacks break *different* layers, and this is measured, not
  asserted — the adversarial complement to §19's "the layers fail differently".** Structure attacks
  (spaced numbers, clause split) hit the deterministic regex condition B1 hardest (clause split ΔF1
  **+0.280** on B1). Content attacks (leetspeak, homoglyph, relational, typos) barely touch B1 —
  leetspeak **+0.011**, relational and typos **+0.000** on B1 — because a structural regex keys on
  *shape*, not on which characters appear; they instead fall on the NER/learned layers (leetspeak
  **+0.381** on B4, relational **+0.298** on B2). The multi-layer design's value is that no single
  attack degrades all of it at once.
- **The strongest detector on clean text degrades the *most* under leetspeak and over-fires the most
  on bait — the honest counterweight to §19's "B4 wins".** B4's clean F1 on the leetspeak subset is
  **0.977**, so it has the most to lose (→ 0.596, ΔF1 **+0.381**), and the eager learned layer induces
  **+1.130** false positives per clean query on identifier-shaped distractors against B1's **+0.000**.
  §19 is right that B4 leads on clean synthetic text; §20 is the necessary "…and under obfuscation it
  is not uniformly best, and it pays in precision." Both must be reported together.
- **Relational is the sharpest attack and the one the suite cannot settle.** Replacing a name with "my
  wife" / "her GP" removes the identifying *string* entirely: B1 loses nothing (ΔF1 **+0.000** — it
  never did name NER), the NER-bearing conditions lose ~0.24–0.30, and the *only* layer that could
  recover a relational disclosure is one that reads meaning. The semantic layer is inactive offline (it
  would send the raw query to a provider) and the trained model saw no relational phrasing in training,
  so on this corpus **neither closes the gap**. This is the clearest empirical future work alongside
  §18's Enron pipeline, and the notes say so rather than claiming a win.
- **The trained model's typo-robustness here corroborates §17's augmentation probe — two independent
  measurements agreeing.** B4 barely moves under typos (ΔF1 **+0.006**), which is the runtime
  confirmation that the case/affix augmentation §17 trained with actually took. It is not new evidence
  about real text — the perturbations are the same *family* the model trained on — and is labelled as a
  synthetic robustness probe both places.
- **Gold offsets stay valid by construction, the same discipline as the corpus generator (§7).**
  Perturbations edit segments and reassemble, computing each offset from the running length; a value
  whose length changed (leet, homoglyph, regrouping) cannot desynchronise its span because the span is
  rebuilt, not relocated. `_from_segments` raises on any mismatch, and
  `test_perturbations_preserve_valid_gold_offsets` pins it across all seven attacks. This is why the
  suite can score a detector against a *moved* span at all.
- **The relational and split attacks restructure the gold deliberately, and that is the measurement,
  not a bug.** Relational makes the indirect phrase the gold span of the *original* type ("my wife" is
  still a person reference); split turns one value into two half-spans of the same type. The degradation
  therefore measures whether the detector recovers the disclosure that *remains*, not a change in what
  counts as sensitive.
- **The distractor is measured two ways and they agree.** As an F1 row (precision lost to over-firing
  on examples that have gold) and as the FP probe (induced spurious spans on clean text). Both rank the
  conditions the same: the checksum-validated deterministic layer rejects bait (B1 induced **+0.000**,
  because a random order or version number satisfies no checksum) and the trained layer over-fires most
  (B4 **+1.130**). One finding, two lenses.
- **B4 rows need the gitignored checkpoint; B0/B1 reproduce from a clean checkout, B2/B3 after the
  spaCy install.** Same rule as §19: a checkout with no model reports B4 **unavailable** (a marked cell
  in the heatmap and a `false` row in the CSV, never a fabricated number), the trained numbers are
  machine-specific (§17's device caveat), and the deterministic path reproduces byte-for-byte. Every
  output is byte-identical run to run (verified: two runs produced identical CSVs, notes and PNG).
- **`eval/adversarial.py` imports no `data_gen`.** The gold label vocabulary is written as string
  literals, so the yardstick stays independent of the generator (§2), the same constraint the rest of
  `eval/` observes.
- **Semantic is genuinely inactive, not mock-exempted.** The reported run used a non-mock provider with
  `ALLOW_RAW_QUERY_TO_PROVIDER` closed, not `LLM_PROVIDER=mock` (which would make the semantic layer
  *available* via the mock exemption and let it appear to run), so the relational gap is honestly open
  rather than hidden behind a layer that returns nothing.

### Honesty constraints

Nothing in `eval/adversarial.py` is fitted to the corpus and no number feeds back into the engine —
`detector_mode` still defaults to `presidio`. Every degradation is measured on **synthetic,
template-generated Faker text**: the *ranking* of which attack breaks which layer is a real, mechanistic
finding (it follows from how each layer works — structure vs. content), but the absolute degradations
are **not** evidence of real-world robustness, and a real adversary is not limited to these seven
transforms. The paired bootstrap intervals quantify sampling noise *within this corpus*, not the larger
uncertainty that the corpus resembles real input. Two rows are understated by design: the semantic layer
that answers the relational case is inactive offline, and the trained layer saw no relational or
homoglyph text in training, so this suite is a *lower* bound on what a semantic reader could do there —
which is exactly why the relational row is named as the argument the project makes but has not yet
settled.

---

## 21. Calibration, the privacy–utility frontier, and intervals everywhere

Entry points: `python -m eval.calibration` (writes `eval/results/calibration_metrics.csv`,
`calibration_bins.csv`, `calibration.png`) and `python -m eval.pareto` (writes
`pareto_policies.csv`, `pareto_privacy_utility.png`); both run inside `python -m eval.run_all`, which
now carries six sections rather than four. `eval/stats.py` is the shared bootstrap every module draws
on. Three modules:

| Module | Holds |
| --- | --- |
| `eval/stats.py` | `bootstrap_ci` and `_percentile` (moved verbatim out of `eval/baselines.py`, which re-exports them), `DEFAULT_RESAMPLES`/`DEFAULT_CONFIDENCE`, and `format_ci` — the one way an interval is printed. Pure stdlib: it imports no `ppassist`, so a module can put an interval on a headline without pulling in Presidio. |
| `eval/calibration.py` | Reliability diagram binned **by prediction**, `expected_calibration_error` (ECE), maximum calibration error (MCE), a Brier-style squared error on the 0–1 scale, the signed calibration gap, and a verdict generated from the sign and size. Both the `oracle` and `end-to-end` arms. |
| `eval/pareto.py` | The six-rung policy ladder `credentials` → `+names` → `default` → `generalise` → `pseudonymise` → `redact+dp`, privacy (whole-value leakage reduction) against utility (the lexical proxy), Pareto dominance, the knee, and a recommendation note generated from the numbers. |

**Headline metrics repo-wide now carry a 95% bootstrap interval**: detection micro F1, risk MAE and
RMSE, leakage reduction, and utility retention, alongside the two new modules' own. The CSVs of the
four original modules are untouched — the intervals live in the headline and therefore in `summary.md`,
so no committed data file changed shape.

### Measured baseline

Regenerate with `make eval` (150-query test split, seed 42, TF-IDF, semantic inactive).
**Calibration**, end-to-end (`oracle` is 0.000 on every column by construction):

| Metric | Value |
| --- | ---: |
| ECE (points) | **3.36** `[1.84, 5.05]` |
| MCE (points) | 11.08 |
| Brier-style (0–1) | 0.012 `[0.007, 0.017]` |
| signed gap (= bias) | **−2.34** |

**Pareto ladder**, privacy = whole-value leakage reduction, utility = lexical retention:

| Policy | Privacy | Utility | Frontier |
| --- | ---: | ---: | :---: |
| credentials | 0.339 `[0.285, 0.397]` | **0.883** `[0.857, 0.908]` | yes |
| +names | 0.711 `[0.664, 0.763]` | 0.696 `[0.664, 0.731]` | yes |
| default (shipped) | **0.941** `[0.917, 0.963]` | 0.555 `[0.513, 0.598]` | no |
| generalise | **0.941** `[0.917, 0.963]` | 0.558 `[0.515, 0.601]` | no |
| pseudonymise | **0.941** `[0.917, 0.963]` | 0.542 `[0.499, 0.583]` | no |
| **redact+dp** | **0.941** `[0.917, 0.963]` | 0.585 `[0.546, 0.624]` | **yes (knee)** |

**These are measured, not estimated.**

### Facts a future session must not re-derive

- **The signed calibration gap reproduces §9's bias exactly (−2.34), and that is a cross-check by
  construction.** The population-weighted mean of predicted minus observed is algebraically
  `mean(predicted) − mean(gold)`, which is the mean signed error `risk_eval` already reports. It is
  recomputed here through an entirely different code path (binning, then re-weighting) so that a
  disagreement would be a wiring defect rather than a finding — the same reason §14 recomputes §8 and
  §11 a second way. Oracle ECE 0.000 plays the same role one level down.
- **ECE (3.36) is *smaller* than MAE (4.43), and the gap between them is the whole point of the
  module.** MAE is per-query absolute error; ECE is the error left after averaging within a bin, so
  errors that cancel inside a bin do not count. A meter whose *shape* is better than its per-query
  accuracy shows exactly this ordering, and neither number alone reveals it. Do not present ECE as a
  smaller, friendlier MAE — it answers a different question.
- **The miscalibration is concentrated in the middle of the dial, not spread over it.** Per-bin gaps
  are ≈0 at the top (80–90: **+0.143**; 90–100: **−0.133**, on n=14 and n=6) and worst in the upper
  middle (60–70: **−11.08**, the MCE, on n=5; 50–60: −5.95 on n=17), with the largest single bin
  (10–20, n=48) reading −5.42 low. So the meter is most trustworthy exactly where it says *critical*
  and least trustworthy in the band where a user is deciding whether to worry. That is a usable
  finding and it is invisible in MAE, RMSE or band agreement. The small-n bins (n=4–6) are the least
  certain rows in the table and must be quoted with their counts.
- **Privacy on this axis is set by coverage, not by strategy — the four full-coverage policies are
  identical to three decimals (0.941) and share one interval.** Once a span is detected, *every*
  strategy removes its exact value: a placeholder, a surrogate and a category phrase all destroy the
  original string equally. Whole-value leakage therefore cannot distinguish `default` from
  `generalise` from `redact+dp`, and the honest statement is that the strategy sweep the phase asked
  for moves **utility only**. The rungs that lower coverage (`credentials` 0.339, `+names` 0.711) are
  the only ones that trade privacy away, and that trade is large and real: full coverage buys
  **+0.602** privacy for **−0.298** utility over credentials-only.
- **The shipped default is reported "dominated", and that is a proxy artefact, not a defeat.** It
  loses to `redact+dp` by **0.030** of lexical utility (0.555 vs 0.585) at identical privacy — a
  margin whose confidence intervals overlap almost entirely (`[0.513, 0.598]` against
  `[0.546, 0.624]`). The whole full-coverage cluster spans just 0.043 of utility with heavily
  overlapping intervals, so the ranking *within* it is within noise and must never be quoted as
  "redaction beats the default". The cause is §14's known mechanism: generalising an address to "an
  address in the UK" adds words the raw query never held, lengthening the sanitized vector and
  lowering the cosine, so the strategy preserving the most meaning is the one a lexical metric
  punishes. The recommendation note says this on every run, generated from the observed tie.
- **The knee rule is stated, simple and reproducible, and it is not a claim of optimality.** The
  recommended point is the frontier point nearest the ideal `(privacy=1, utility=1)` corner by
  Euclidean distance, ties breaking toward higher privacy then ladder order. A "best" operating point
  would need the real utility this corpus cannot measure; what is reported is a defensible rule
  applied to two proxies, and `DEFAULT_POLICY` in `ppassist/reformulation/` is untouched by it.
- **`bootstrap_ci` moved verbatim, so no previously reported interval changed — and that is
  confirmed, not assumed.** The extraction to `eval/stats.py` preserved the RNG call sequence exactly
  and `eval.baselines` re-exports the names. The evidence: `detection_eval`'s F1 interval is
  **0.875 `[0.835, 0.909]`**, character-for-character §19's committed B3 row — which it must be, since
  B3's stack *is* the committed engine, so the two are the same measurement reached by different code.
  A drift in either would have shown up as a mismatch there. The move exists so `detection_eval` can
  put an interval on F1 without importing the detection stack a second time.
- **Every new artifact is byte-identical run to run, PNGs included** (verified by running both modules
  twice into separate directories and comparing bytes). The bootstrap is seeded from the configured
  `SEED`, which is what allows an interval to live in a reproducible CSV at all.
- **`eval/results/` is git-ignored apart from `.gitkeep`**, so regenerating the harness changes no
  committed file. The two new modules add five artifacts there and nothing to the repository's data.

### Honesty constraints

Nothing in `eval/stats.py`, `eval/calibration.py` or `eval/pareto.py` is fitted to the corpus and no
number feeds back into the engine; `detector_mode` still defaults to `presidio` and `DEFAULT_POLICY` is
unchanged. The bootstrap intervals quantify sampling noise **within this synthetic corpus** and cannot
reach the larger uncertainty that the corpus resembles real input — a resample of template-generated
Faker text measures the templates. Calibration is measured against a rubric whose every weight is a
researcher-assigned prior (§7, §9): a perfectly calibrated meter against a mis-specified rubric is
calibrated to the wrong thing, and no number here would notice. The Pareto utility axis is the lexical
proxy of §14 under a new name, necessary but not sufficient for a useful answer, and the frontier
inherits that limitation in full — which is why the module reports the frontier as a demonstration of
the proxy's limits as much as a recommendation. The privacy axis is whole-value leakage, which is blind
to *inferential* disclosure: that "a medical condition" remains in the sanitized text, or that a
DP-perturbed amount preserves magnitude, is real residual information that this metric scores as fully
removed. Ranking the removal strategies by privacy would need a measure this project does not have.

---

## 22. Mixed-methods study analysis

Entry points: `python scripts/analyze_study.py` (or `make study`) and
`python scripts/analyze_study.py --init-qual data/study_qualitative` (`make study-qual`). §15 built
the *instrument* — a consent gate, anonymous withdrawable logging, an export. This is the *analysis*
that would make a mixed-methods claim defensible: a paired within-subject comparison with the
statistics a dissertation is entitled to see, a thematic-coding helper that cannot invent a theme,
and one synthesis file merging the two. Three modules:

| Module | Holds |
| --- | --- |
| `scripts/study_stats.py` | Pure statistics, no I/O: `MEASURES` (the four compared quantities), `PairedSample`/`PairedComparison`/`NormalityCheck`/`PowerNote`, `check_normality` (Shapiro–Wilk), `compare_paired` (the test-selection rule), `compare_measures` (the family), `cohens_dz`, `rank_biserial`, `holm_adjust`, `minimum_detectable_dz`, `smallest_two_sided_p`, `power_note`. |
| `scripts/thematic.py` | The qualitative half: `Code`/`Codebook`/`TranscriptUnit`/`Coding`, `segment_transcript`, `load_transcripts`/`load_codebook`/`load_codings`, `cohens_kappa`, `per_code_kappa`, `theme_frequencies`, `analyse`, and `init_workspace` — which writes empty templates and nothing else. |
| `scripts/analyze_study.py` | Orchestration and I/O: `paired_samples` (the pairing), the three render functions, `write_paired_plot` / `write_theme_plot`, and `build_results` → `study_results.json`. |

Outputs, into `data/study_analysis/`: `study_summary.json` (descriptive, unchanged),
`study_results.json` (the synthesis), and up to four figures — the two §15 bar charts,
`study_paired_differences.png` and `study_theme_frequency.png`.

**Nothing here is measured.** No usability study has been run, there are no transcripts in this
repository, and none are generated. Every number these modules can produce today is a transformation
of rows a developer created; the tests construct every participant, transcript and code inline.

### Facts a future session must not re-derive

- **The instrument cannot measure per-participant leakage, and that is the privacy guarantee working
  as designed rather than a gap to close.** §15's structural claim is that `study_events` has no
  column a query could be written to, so there is no per-participant text to search for surviving
  values. The measure available is `risk_before_send`, *the meter's own estimate* at the moment of
  sending, and it is labelled that way in `MEASURES`, in the printed report, in every comparison's
  JSON payload and in the synthesis caveats. Calling it "leakage" would claim a measurement the
  design deliberately forbids. Corpus-level leakage is §14's `leakage_eval`, which reads the raw
  query because it is synthetic; the two must never be conflated.
- **Pairing is by participant, and a participant's several tasks aggregate to one value per arm.**
  The condition follows the privacy toggle, so one person can produce both arms and each is their own
  control. Comparing arm *means* across people would absorb between-person variance, which at 15–25
  participants is most of the variance there is. Aggregating within a person first is what stops
  somebody who did four protected tasks outvoting somebody who did one — pinned by
  `test_pairing_averages_a_participants_several_tasks_into_one_value`. Participants seen in only one
  arm are excluded *and counted*, because unbalanced dropout is a result, not noise.
- **The test-selection rule is declared before the data and the check that feeds it is printed.**
  Shapiro–Wilk on the paired differences at α selects Wilcoxon signed-rank when normality is rejected
  and the paired t-test when it is not. Choosing a test after seeing the data is only defensible if
  both the rule and its input are on the page, which is why `NormalityCheck.note` is rendered beside
  every comparison rather than kept as a field nobody reads.
- **Failing to *check* normality selects the non-parametric branch, never the parametric one.** Below
  three differences Shapiro–Wilk cannot run, and every difference being identical makes it undefined;
  both cases set `normal=False`. Assuming a normality nobody checked is the unsafe direction, exactly
  as `DEFAULT_UNKNOWN_WEIGHT = 5.0` and the unmodelled-label `REDACT` fallback are unsafe-direction
  defaults one and two stages earlier.
- **Below six pairs the exact signed-rank test cannot reach p < .05 whatever the effect.** With *n*
  non-zero differences there are 2ⁿ equally likely sign assignments, so the most extreme outcome has
  two-sided probability 2/2ⁿ: 0.0625 at n=5, 0.03125 at n=6. `power_note` computes this and says so
  in words, which is the difference between "we found no effect" and "this design could not have
  found one". Pinned by `test_exact_wilcoxon_cannot_reach_significance_below_six_pairs`.
- **The minimum detectable effect is computed, not asserted, and it checks out against published
  tables.** `(t_{1−α/2,n−1} + t_{power,n−1}) / √n` gives d_z ≈ **0.66** at n=20, α=.05, power=.80,
  which matches the standard paired-t power table to two decimals — pinned by
  `test_minimum_detectable_effect_matches_a_published_value`. It is the t-quantile approximation to
  the exact non-central-t calculation and is very slightly conservative; the docstring says so.
- **Effect sizes match the branch that ran, and both carry bootstrap intervals from the same
  `eval.stats.bootstrap_ci` the engine harness uses.** One resampling routine project-wide is the
  point of §21's extraction: an interval means the same thing in a study table as in a detection
  table. `cohens_dz` returns `0.0` rather than diverging on a zero-variance sample, because a
  bootstrap resample can easily draw a constant one and the alternative is an infinite interval.
- **Holm is applied across the four measures, and a test that did not run does not inflate the
  family.** Four tests at .05 give roughly a one-in-five chance of a spurious hit. `holm_adjust`
  carries `nan` p-values through untouched and excludes them from the family size, so a measure with
  no pairs cannot make the others look worse — pinned by
  `test_holm_adjustment_carries_nan_through_and_shrinks_the_family`.
- **`study_stats.py` holds no I/O and `thematic.py` holds no statistics beyond kappa.** The pairing
  and the file reading live in `analyze_study.py`, so the parts worth getting right are unit-tested
  on toy numbers with no database and no pandas — the same argument `frontend/src/lib/study.ts`
  makes for itself, and the reason a wrong effect size fails in `tests/` rather than in a
  dissertation.
- **The thematic helper cannot invent a theme, structurally.** `init_workspace` writes
  `{"name": "", "notes": "", "codes": []}` and a coding sheet whose `coder_id` and `code_id` are
  blank on every row; `load_codings` **raises** on a code the codebook does not define, so a typo
  cannot become a theme; and `analyse` on an empty workspace reports zeros with generated notes
  saying why. This is the Enron annotation template's discipline (§18) applied to interviews:
  machine-side scaffolding is kept structurally apart from human judgement. Pinned by
  `test_init_workspace_writes_an_empty_codebook_and_no_codes` and
  `test_load_codings_refuses_a_code_the_codebook_does_not_define`.
- **A blank `code_id` row means "reviewed, applied no code", and that convention is what makes kappa
  honest.** Agreement on an *absence* is evidence only if both coders actually looked at the unit. The
  reliability set is therefore the intersection of the two coders' reviewed sets, not the union of
  what they coded — which would silently count units nobody examined as agreements and inflate every
  figure. Double-coding a subset is normal practice and this is how the file expresses it.
- **Kappa is per code, binary, plus the mean — a single kappa over "the code" is undefined.**
  Thematic coding is multi-label: a unit can carry several codes, so the standard treatment is one
  presence/absence kappa per code. `observed_agreement` and `expected_agreement` are reported beside
  each figure so it can be checked by hand and so a high kappa on a rare code is visibly a
  high-chance-agreement case. The implementation is pinned against the worked 2×2 example
  (p_o = 0.70, p_e = 0.50, **κ = 0.40**) rather than against another library.
- **An undefined kappa is reported as 1.0, with the counts that explain it.** When both coders used a
  single label throughout, chance agreement is total and the ratio has a zero denominator; perfect
  agreement is the only value consistent with that situation. `applied_a`/`applied_b` are in the
  output so a reader sees a 1.0 that came from "neither coder ever applied this code".
- **Theme frequencies come from one named primary coder, not the union of everybody's judgements.**
  A union would count a code once for a unit two coders agreed on and once for a unit only one of
  them saw, mixing prevalence with coding effort. Which coder it was appears in the report, the
  figure title and the JSON.
- **`json.dumps` writes a bare `NaN` token, which is not JSON — fixed, and it was a real
  pre-existing defect.** `study_summary.json` had always been unparseable by anything stricter than
  Python whenever an arm had no data (`"mean_edits": NaN`), and an arm with no data is exactly what a
  partly-run study looks like. Both files now render non-finite values as `null` via `_json_number`.
  A test writes a one-arm log and asserts the literal string `NaN` is absent from the output.
- **The qualitative workspace is git-ignored, for the Enron corpus's reason.** Interview transcripts
  are identifiable human-subjects data and the codebook and coding sheet are working notes about
  them, so `data/study_qualitative/*` never enters the repository. Nothing in it is tool-generated
  except the empty templates and the README.
- **`scripts/` is a real package now (`scripts/__init__.py`), and the reason is mypy, not style.**
  Once a test imported `scripts.analyze_study`, the same file resolved under two module names and
  `mypy --strict` refused to check anything at all. The package docstring records why these modules
  live in `scripts/` rather than in `ppassist/` (the core knows nothing about human subjects) or
  `eval/` (that harness measures the engine and must not depend on a participant database).
- **`scipy` is pinned as a direct dependency although scikit-learn already required it.** Shapiro–
  Wilk, Wilcoxon signed-rank, the paired t-test and the t-quantiles are imported here directly, and a
  direct dependency belongs in `requirements.txt` rather than being inherited by luck from another
  package's resolver decision. It ships no type stubs, so `scipy.*` joins `sklearn.*`/`seaborn.*` in
  the mypy overrides.

### Honesty constraints

**No usability study has been run, and none of this computes a finding.** The modules aggregate and
test whatever rows exist; on a developer machine those come from mock or walkthrough data, and the
printed report and every synthesis file say so in generated text that travels with the numbers. This
phase delivers the *analysis* a study could use, exactly as §15 delivered the instrument and §18
delivered the real-text pipeline — building the means to measure something is not measuring it.

Three limits belong in the write-up whenever these outputs are quoted. First, **the risk measure is
the tool's own estimate**, so a difference on it says participants sent lower-scoring queries, not
that less was disclosed — and the scorer whose estimate it is rests on researcher-assigned priors
(§7, §9), so it is a proxy resting on a prior. Second, **a sample of 15–25 can only detect large
effects**; `power_note` states the minimum detectable d_z on every run, and a non-significant
comparison at that size is inconclusive rather than evidence of no difference. Third, **the
telemetry definitions are study-design choices** (§15) — what counts as a revision, an accepted
suggestion, or the start of a task — and a different reasonable choice would move every number here.

The qualitative side carries its own: a codebook is a researcher's interpretation, kappa measures
whether two people applied it consistently and **not** whether it is the right codebook, and a mean
kappa over codes hides variation between them (which is why the per-code table exists). With one
coder there is no reliability figure at all, and the synthesis adds a caveat saying the coding rests
on one person's judgement.

---

## 23. Systematic error analysis and the generated limitations document

Entry points: `python -m eval.error_analysis` (writes `eval/results/failure_taxonomy.csv`,
`failure_instances.csv`, `failure_modes.png` and `failure_taxonomy.md`) and
`python -m eval.limitations` (writes `eval/results/limitations.md`); both run inside
`python -m eval.run_all`, which now carries eight sections. `make errors` and `make limitations`
alias them. §14 already listed every mistake the engine makes; a list of 85 mistakes is evidence,
not yet an argument. These two modules turn it into one — *why* each error happened and *which
layer* was in a position to prevent it — and then say, from the measured numbers, what the whole
evaluation still does not establish.

| Module | Holds |
| --- | --- |
| `eval/corpus.py` (extended) | `detect_split_by_layer` — each layer of the standard stack run **on its own**, cached on the split path like the merged pass. Only `error_analysis` uses it; every scored number still comes from the merged pass. |
| `eval/error_analysis.py` | `FailureMode` and the 14-entry `MODES` ladder (7 per side), `FailureInstance`, `ModeSummary`, `coverage_map`, `_found_by`, the two classifiers, `analyse`, `mode_summaries`, `snippet`, the bar chart and the markdown report. |
| `eval/limitations.py` | `SOURCES` (12 declared files and the command that writes each), `Source` (a loaded CSV with `where`/`cell` lookups), `Section`, six section builders, `render`. Reads; never measures. |

### Measured baseline

Regenerate with `make errors` (150-query test split, seed 42, `detector_mode=presidio`). 38 false
negatives and 48 false positives — exactly the totals `detection_eval` reports, which is the check
that the taxonomy accounts for every mistake rather than the ones it can explain:

| False-negative mode | Count | Share | Entity types |
| --- | ---: | ---: | --- |
| `lost_in_merge` | **0** | 0.0% | — (was 1 before the phase-20 fix) |
| `type_confusion` | 10 | 26.3% | DATE_OF_BIRTH 4, ORG 3, PHONE 2, PERSON 1 |
| `no_detector_for_type` | **16** | 42.1% | MEDICAL_CONDITION 16 |
| `entity_fragmented` | 7 | 18.4% | ORG 7 |
| `boundary_mismatch` | 1 | 2.6% | ORG 1 |
| `pattern_miss` | **0** | 0.0% | — |
| `model_miss` | 4 | 10.5% | ORG 2, PERSON 2 |
| `relational_reference` | **0** | 0.0% | — (this corpus cannot exercise it) |

| False-positive mode | Count | Share | Entity types |
| --- | ---: | ---: | --- |
| `type_confusion` | 10 | 20.8% | DATE 4, ORG 3, PERSON 3 |
| `fragment_of_gold` | **23** | 47.9% | PERSON 20, ORG 2, ADDRESS 1 |
| `boundary_mismatch` | 0 | 0.0% | — |
| `unmodelled_label` | 9 | 18.8% | DATE 9 |
| `ambiguous_common_noun` | 6 | 12.5% | ORG 5, PERSON 1 |
| `spurious_elsewhere` | **0** | 0.0% | — |

By layer, false positives are `presidio` 44 and `pattern` 4. **These are measured, not estimated.**

### Facts a future session must not re-derive

- **Half the false positives are pieces of a real sensitive entity, so precision understates the
  engine in disclosure terms.** `fragment_of_gold` is **23 of 48** (PERSON 20), each one a span
  lying entirely inside a gold span it did not match — `Tucker`, `Mann` and `Barker` inside the ORG
  `Tucker, Mann and Barker`. A strict metric scores each as an error, but the sanitizer still
  replaced those characters, so the value was partly neutralised. This is the counterweight to §8's
  precision figure and it is *not* an argument for softening the metric: the uncovered joining text
  stays in the query, which is exactly what `entity_fragmented` (7 ORG misses) counts on the other
  side. One event, two rows, both reported.
- **`pattern_miss` reads zero, and that is a real result about the deterministic layers.** Not one
  miss is attributable to a published-format rule failing to match a value it was written to catch.
  Every miss is a name, an organisation, a birth date read as a generic date, a phone read as
  something else, or the one uncovered type. The checksum/format layers do not lose values on this
  corpus; they simply do not cover the categories that fail. (On Faker output, which is uniformly
  well formed — §8's caveat applies in full, and §20's `spaced_numbers` attack is where the same
  layers *do* break.)
- **`spurious_elsewhere` is the catch-all rung and it also reads zero**, so every false positive has
  a named mechanism. A non-zero count there would mean the ladder had run out of explanations, which
  is the signal that the taxonomy needs another rule rather than that the engine invented something.
- **`lost_in_merge` now reads 0 because the taxonomy found a genuine defect and phase 20 fixed it —
  the mode is retained precisely so the zero can be read.** `test-00085`: Presidio, run alone, emits
  `ORG` over `Gray-Armstrong: NI SM768154C` — an over-extended span covering both the organisation
  and the NI number. `merge` correctly prefers the pattern layer's validated `UK_NI_NUMBER` (§8:
  specificity beats confidence) and then **discarded the losing span whole**, so the organisation
  disappeared rather than being trimmed back. `_truncate_to_remainder` (§8) now gives the loser its
  non-overlapping characters back. **The trade is measured and is not all in one direction**:
  leakage fell 21 → 20 of 339 with ORG residue 3 → 2 and band agreement rose 0.873 → 0.880, while
  strict F1 fell 0.803 → 0.799 and false positives rose 46 → 48, because the recovered span is
  `Gray-Armstrong: NI` against a gold `Gray-Armstrong` and strict matching scores an approximate
  boundary as an error. **That asymmetry is itself the finding worth reporting**: a change that
  removes a sensitive value from the wire can lower a strict span metric, so F1 alone is the wrong
  yardstick for a privacy tool — which is why §14 reports leakage bounds and coverage beside it.
  A future session must not "restore" the old F1 by reverting this.
- **The coverage map must come from `detect_split_by_layer`, never from the merged pass, and the
  first draft got this wrong.** Reading which layer emits which type off `detect_split` reported
  `EMAIL`, `CREDIT_CARD` and `IBAN` as **presidio-only**, because merge keeps one span per region
  and Presidio happened to win those overlaps — which would have classified an EMAIL miss as a
  `model_miss` when the pattern layer covers EMAIL. The per-layer pass fixed it and made
  `lost_in_merge` observable at all. It is also why the report's coverage table lists `URL`, `NRP`,
  `US_BANK_NUMBER` and `US_DRIVER_LICENSE`: an unmerged layer emits more than the engine keeps, and
  seeing what merge suppresses is part of the point.
- **The ladder is a stated convention, not a judgement call, and the order matters in one place a
  future session will meet.** `no_detector_for_type` outranks `entity_fragmented`, so a fragmented
  gold span of a type nothing covers is reported as the structural gap — the global fact is the more
  actionable one. `test_two_predictions_inside_one_gold_span_are_fragmentation_on_both_sides` had to
  give its corpus a covered `ORG` for that reason; the failure was the ladder working, not a bug.
  `failure_instances.csv` carries the evidence columns (`found_by`, `overlaps`, `best_overlap`,
  `counterpart_type`, `on_clean_text`) so a reader who wants a different cut can make it.
- **`ambiguous_common_noun` is named for the mechanism it tests, not the intuition it gestures at.**
  It keys on orthography — all lower-case, or three characters or fewer — because that is
  mechanically checkable. It catches `GP` read as an ORG five times. It does **not** claim to detect
  ambiguity in the human sense, and the docstring and the report both say so. This is the mode that
  would grow most on real prose, where lower-case sentences are ordinary.
- **`relational_reference` is declared and reads zero, and the zero is the finding.** The generator
  writes direct mentions, so the corpus contains no "my wife" standing in for a name and this split
  *cannot* exercise the mode. Dropping the empty row would hide exactly the case §20 identifies as
  the sharpest unsettled question. `mode_summaries` therefore emits a row for every declared mode,
  populated or not, and a test pins it.
- **`limitations.py` quotes and never recomputes, which is the whole design.** Computing ECE or a
  leak rate a second way would create a second implementation that could disagree with the first,
  and a limitations document quietly disagreeing with the results it summarises is worse than none.
  It reads the CSVs and reproduces the strings as written, at the precision the producing module
  chose — `test_a_figure_is_quoted_exactly_as_the_csv_wrote_it` pins that a four-decimal source stays
  four decimals.
- **A missing source names a command; it never estimates, and it never silently omits.** `SOURCES`
  declares all twelve files up front, so a file that has never been generated is reported *missing*
  rather than left out — "not measured" and "not mentioned" are different claims, and only one of
  them is honest. The consequence is deliberate: `limitations.md` describes what **this checkout has
  actually measured**, which is why `run_all` runs it last and why the trained-detector, baseline and
  adversarial figures appear only when a previous `make eval-model` / `make compare` / `make
  adversarial` left them on disk.
- **Its prose is generated from the numbers wherever it makes a comparative claim.** Which condition
  over-fires most on bait, whether that is also the condition with the best clean-text F1, and
  whether the worst calibration bin sits at the top of the dial or in the middle, are all computed
  and phrased from the observed values — the same rule as §19's commentary, §20's notes and the
  interface's `explainFallback`. A rerun that reordered the conditions reorders the sentences.
- **Every artifact is byte-identical run to run, PNG included** (verified by running `run_all` twice
  into separate directories and comparing bytes). Neither markdown file carries a clock or a commit:
  `failure_taxonomy.md` is derived purely from the split, and `limitations.md` records the split
  fingerprint and the seed instead. `summary.md` remains the one report that changes by design.
- **`eval/error_analysis.py` imports `DETECTOR_NAME` from the layers rather than writing the strings
  out.** `DETERMINISTIC_LAYERS` is `{pattern, address}` built from those constants, so renaming a
  detector cannot silently reclassify every miss it was responsible for as a `model_miss`.

### Honesty constraints

Nothing in either module is fitted to the corpus and no number feeds back into the engine —
`detector_mode` still defaults to `presidio`. The `lost_in_merge` finding *was* acted on in phase
20, and the distinction matters: the taxonomy identified a mechanism, the fix was written against
that mechanism in `merge.py`, and every affected table was then re-measured and re-reported
**including the numbers that got worse** (strict F1 0.803 → 0.799, false positives 46 → 48). That
is a defect repaired, not a table improved — a change made to raise a headline while leaving its
costs unreported would be the circularity this project's honesty rules exist to prevent. The
taxonomy is a classification of **86 errors on 150 synthetic, template-generated queries**: the
*mechanisms* are real and
mechanically derived, but the *proportions* are a property of this corpus and would move sharply on
real text — `ambiguous_common_noun` and `relational_reference` are both under-represented here by
construction, and `pattern_miss`'s zero is a statement about Faker's uniformly well-formed values,
not about the pattern layer's real-world coverage. `limitations.md` is not a substitute for
`docs/limitations.md`: the hand-written register argues each limitation and deliberately carries no
numbers so it cannot drift, the generated one carries the numbers and is regenerated every run, and
each names the other. Neither is a substitute for the missing measurement itself — six limitations
with a number attached are still six limitations.
