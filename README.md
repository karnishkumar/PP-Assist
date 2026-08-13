# PP-Assist

PP-Assist is a privacy-preserving interface that sits between a user and a large language
model. It inspects a natural-language query in real time, detects sensitive data (names,
emails, identifiers, locations and other quasi-identifiers), scores the resulting privacy
risk on a 0–100 scale, suggests safe reformulations, sanitizes the query, forwards only the
sanitized text to an LLM, and logs every stage for research evaluation. Placeholder-to-
original mappings never leave the local machine, so responses can be re-hydrated on the
user's side without the provider ever seeing the original values. This repository is the
artifact for an MSc dissertation, so reproducibility is a first-class requirement: all
randomness derives from a single configured `SEED`, dependencies are pinned, and no result,
dataset or citation is ever fabricated.

## Quick start

Two commands. You do not need to know Python, Node or anything about LLMs — the scripts find a
suitable Python, install everything, write your configuration, and start the app for you.

**macOS / Linux:**

```bash
./setup.sh      # install everything (one-off): environment, dependencies, language model, config
```

```bash
./start.sh      # start the API + web interface together and open your browser
```

**Windows:** double-click **`setup.bat`**, then double-click **`start.bat`**. (They run the
matching `setup.ps1` / `start.ps1` with the execution policy bypassed, so you never hit the
"running scripts is disabled" wall. From a PowerShell prompt you can run `.\setup.ps1` and
`.\start.ps1` directly.)

That's it. The first run uses a built-in **mock** model — canned replies, no API key, nothing
leaves your machine — so the whole interface works immediately with zero further setup. Press
Ctrl-C (or close the window on Windows) to stop everything.

**Want real AI answers?** The easiest way is **right in the web app**: open the **“AI model”**
panel in the running interface and it walks you through installing Ollama, downloading a model
(with a live progress bar), and switching over — no terminal needed. Prefer the command line, or
want to script it?

```bash
./scripts/setup_ollama.sh      # free, local, private: installs/starts Ollama and pulls a model
```

(Windows: `.\scripts\setup_ollama.ps1`.) For a hosted model, put your key in `.env` as
`OPENAI_API_KEY` and set `LLM_PROVIDER=openai` — keys are set in the file, never typed into the
web app.

**Something not working?** One command tells you exactly what's missing and how to fix it:

```bash
./scripts/doctor.sh
```

(Windows: `.\scripts\doctor.ps1`.) The same steps are available as `make quickstart`, `make start`,
`make ollama` and `make doctor` on macOS/Linux. Everything below is the detailed, do-it-by-hand
version for when you want the moving parts.

## Architecture

The core is a linear pipeline. A raw query is **detected** (sensitive spans), **scored** (a
0–100 risk with a per-span breakdown), **reformulated** (redact / pseudonymize / generalize),
and only the **sanitized** text is sent to the model. The response is **re-hydrated** locally
against a placeholder→original mapping that never leaves the machine, and every stage is
**logged** for evaluation.

```
 raw query
    │
    ▼
 detection ─▶ scoring ─▶ reformulation ─┬─▶ sanitized query ─▶ LLM provider
  (spans)     (0–100)   (rewrite + local │   (the ONLY thing        │
                         mapping)        │    crossing the network) │
                                         │                          ▼
                                         │                   provider response
    ┌────────────────────────────────────┘                          │
    ▼                                                                │
 re-hydration ◀── local mapping ◀───────────────────────────────────┘
    │
    ▼
 answer shown to the user        (logging store records every stage on disk)
```

The code is layered so the privacy boundary lives in exactly one place:

| Layer | What it is | Rule |
| --- | --- | --- |
| `ppassist/` | Pure-Python, UI-agnostic core: detection, scoring, reformulation, LLM clients, the pipeline (which enforces the boundary), and the logging store. | Never imports `backend/` or `frontend/`; no web framework. |
| `backend/` | FastAPI HTTP adapter over the core, plus server-side pseudonym sessions and the study endpoints. | Depends on `ppassist`, never the reverse; never returns the mapping. |
| `frontend/` | React + Vite + TypeScript UI: live risk meter, span highlighting, reformulation review, the Protected/Baseline switch, the study consent gate. | Talks only to the local API; holds no provider credential. |
| `eval/` | The evaluation harness that regenerates every reported number from the committed corpus. | Reads the corpus **file**; is never imported by `ppassist/`. |

Two invariants hold throughout: the placeholder→original **mapping is local-only** (never sent to
a provider, logged remotely, or returned by any endpoint), and **only `sanitized_query` crosses
the network** to an LLM. The two documented exceptions — semantic detection and LLM rewriting,
which must read the raw query — are off unless `ALLOW_RAW_QUERY_TO_PROVIDER=true`; see
[docs/limitations.md](docs/limitations.md) §4. Module responsibilities are spelled out in full in
[CHANGELOG.md](CHANGELOG.md) §2.

### Common tasks (`make`)

A `Makefile` wraps the commands below so `make <target>` and this README stay in step:

```bash
make quickstart     # newcomers start here: install everything (alias of ./setup.sh)
make start          # start API + web interface together, open the browser (./start.sh)
make doctor         # check what's ready and how to fix what isn't (./scripts/doctor.sh)
make ollama         # set up a free local LLM (./scripts/setup_ollama.sh)
make setup          # venv + pinned deps + editable install + spaCy model (auto-picks Python)
make gen-data       # regenerate data/synthetic_{train,test}.jsonl (deterministic)
make run-backend    # FastAPI on 127.0.0.1:8000 (just the API)
make run-frontend   # React UI on 127.0.0.1:5173 (just the interface; needs the backend)
make eval           # all eight evaluations -> eval/results/
make compare        # baselines B0-B4 across F1/leakage/utility, with bootstrap CIs
make ablation       # per-layer marginal contribution + co-occurrence multiplier on/off
make adversarial    # detection F1 degradation under obfuscation attacks -> eval/results/
make errors         # sort every detection error into a labelled failure taxonomy
make limitations    # eval/results/limitations.md: what the numbers do NOT establish
make test           # ruff + mypy + pytest + frontend typecheck/vitest
make study          # analyse the usability-study log: stats, themes, synthesis JSON
make study-qual     # create an EMPTY thematic-coding workspace for the interviews
make setup-train    # OPTIONAL: install the training extras (torch/transformers/...)
make train          # OPTIONAL: fine-tune the custom sensitive-span detector
make eval-model     # OPTIONAL: evaluate it -> eval/results/trained_model_*
make enron-eval     # OPTIONAL: build a real-text (Enron) eval set for hand annotation
make help           # list every target
```

Each target is a thin wrapper; the equivalent raw commands are in the sections that follow.

## Status

All twenty-one build phases (0–20) complete: scaffold, seeded synthetic corpus with a gold risk
rubric, the multi-layer detection engine, privacy-risk scoring, reformulation with local
re-hydration, provider-agnostic LLM clients, end-to-end pipeline orchestration, the SQLite logging
store, the FastAPI backend, the React interface, the evaluation harness, usability-study
instrumentation (an anonymous, GDPR-minded consent gate, per-participant logging, CSV export,
withdrawal, and an analysis script), a finalization pass (a `Makefile`, a one-command test gate, and
a pinned end-to-end reproducibility contract), an optional **custom detection model** — a fine-tuned
token classifier for the sensitive-span categories rules and off-the-shelf NER miss — and an
optional **real-text (Enron) evaluation pipeline** that builds a hand-annotatable set so detection
can be measured beyond synthetic text.

Phases 15–19 are the evaluation work that turns an improvement claim into a defensible one:
**baselines and ablations** (five swappable conditions from no protection to the full stack, each
layer's marginal contribution, every figure with a bootstrap 95% confidence interval),
**adversarial robustness** (F1 degradation under seven obfuscation attacks, per layer),
**calibration and the privacy–utility frontier**, **mixed-methods study analysis** (paired
within-subject statistics and a thematic-coding helper), and a **systematic error analysis** that
sorts every detection mistake into a mechanical failure taxonomy. Phase 20 is the one phase whose
purpose was to *fix* something a previous phase measured: the taxonomy surfaced a real defect in
the engine's overlap resolution, the fix was written against that mechanism, and **every affected
number was re-measured and re-reported including the two that got worse**.

See the build-phase checklist in [CHANGELOG.md](CHANGELOG.md) for what lands when, §8–§11 there for the
measured baselines, §12 for the store and the API, §13 for the interface, §14 for the evaluation
harness, §15 for the study instrumentation, §17 for the trained detector, §18 for the real-text
pipeline, §19–§21 for the baselines, adversarial suite and calibration, §22 for the study analysis,
and §23 for the error taxonomy. **No usability study has been run and no real-text evaluation set
has been annotated** — both are instruments for future work, not results.

### Custom detection model (optional)

`ppassist/model_training/` fine-tunes a compact token classifier (`roberta-base`) to detect
sensitive spans, and `detection/trained_ner.py` serves it as a detection layer behind
`detector_mode` in `{regex, presidio, trained, ensemble}` (default `presidio`, so nothing changes
unless you opt in). **This does not fine-tune the chat model** — GPT/LLaMA stay as-is; only the
detector is trained. It is opt-in: the heavy dependencies live in `requirements-train.txt`, import
lazily, and the core artifact and offline test suite never touch them.

```bash
make setup-train   # install torch/transformers/datasets/seqeval (large)
make train         # fine-tune -> models/ppassist-detector/ (gitignored; downloads roberta-base)
make eval-model    # seqeval metrics -> eval/results/trained_model_{metrics.csv,f1_by_type.png,generalization_notes.md}
```

One real short run (`roberta-base`, CPU, 2 epochs) reaches **0.997 micro-F1** on the held-out
synthetic test split — but that is **template memorisation on self-authored synthetic data, not a
real-world result**. Its one demonstrable capability gain is a detector for `MEDICAL_CONDITION`,
the category the off-the-shelf engine could not detect at all (§8 recall 0.000); in `ensemble` mode
the trained spans are merged with the deterministic and Presidio layers, which still overrule the
model where they hold validated evidence. The **synthetic→real generalisation gap is left
unmeasured** — the real-text (Enron) pipeline that would close it now exists (see below) but no
human has annotated a set, so `evaluate_model` reports the gap as future work rather than inventing
a number. See [CHANGELOG.md](CHANGELOG.md) §17 and [docs/limitations.md](docs/limitations.md).

### Real-text evaluation pipeline (optional)

Every reported number is measured on the synthetic corpus. To evaluate on real, human-written
email, `ppassist/data_gen/enron_loader.py` and `scripts/build_enron_eval.py` build an evaluation
set from the public Enron corpus:

```bash
# 1. Acquire the corpus explicitly (never fetched implicitly; ~1.7 GB), then:
python scripts/build_enron_eval.py build --corpus-path /path/to/maildir
#    -> data/enron/enron_unlabelled.jsonl          (realistic text, no labels)
#    -> data/enron/enron_annotation_template.jsonl (subset with EMPTY human spans +
#                                                    machine-suggested candidate_spans)
# 2. A human fills in the confirmed `spans` and sets "annotated": true, then:
python scripts/build_enron_eval.py finalize data/enron/enron_annotation_template.jsonl
#    -> data/enron/enron_gold.jsonl  ({"id","text","spans","gold_risk"}, the corpus schema)
```

The gold file loads through `eval.corpus.load_split` unchanged. **No annotation is fabricated:** the
template's human `spans` are empty and candidate suggestions are kept separate and never trusted, so
until a human annotates the subset the gap stays honestly unmeasured. Every Enron-derived file is
real personal correspondence — git-ignored, evaluation-only and local. See
[CHANGELOG.md](CHANGELOG.md) §18.

The whole harness regenerates every reported number from a clean checkout:

```bash
python -m eval.run_all                       # all eight evaluations + eval/results/summary.md
```

It writes CSVs and figures under `eval/results/` and a summary table with a provenance header
(corpus fingerprint, seed, commit, settings). Each evaluation also runs on its own:

```bash
python -m eval.detection_eval                # precision / recall / F1, confusion, error listings
python -m eval.error_analysis                # every error sorted into a labelled failure taxonomy
python -m eval.risk_eval                     # predicted-vs-gold risk error, scatter + calibration
python -m eval.leakage_eval                  # baseline vs protected disclosure, value and token
python -m eval.utility_eval                  # wording retained (a proxy for utility, not utility)
python -m eval.limitations                   # what the measurements do NOT establish, with numbers
```

`error_analysis` answers the question a list of mistakes cannot: *why* each one happened and which
layer was in a position to prevent it. Every mode is a mechanical rule over observable evidence, so
the classification is auditable — `failure_instances.csv` carries the evidence beside each verdict.

`limitations` is the only module here that measures nothing. It reads the CSVs the others wrote and
quotes them, so it cannot disagree with them, and it reports a figure only where the source file
exists — a missing source names the command that would produce it rather than estimating. Run
`make compare`, `make adversarial` and `make eval-model` first if their figures are wanted.

Two further modules make the improvement claims defensible by measuring against real baselines on
the same test set, every number carrying a bootstrap 95% confidence interval:

```bash
python -m eval.compare_all                   # baselines B0-B4 across detection F1, leakage, utility
python -m eval.ablation                      # each layer's marginal gain + the co-occurrence term
python -m eval.adversarial                   # F1 degradation under obfuscation, per attack
```

`compare_all` runs five conditions — B0 raw (no protection), B1 regex only, B2 off-the-shelf
Presidio, B3 the ensemble without the trained model, B4 the full system — and `ablation` reports
what each detection layer *adds* (paired intervals) and what the risk-score co-occurrence multiplier
is worth. B4 needs the (git-ignored) trained model on disk; without one it is reported unavailable
rather than skipped or invented. B3 reproduces the committed engine's numbers by construction, which
is the cross-check. Every figure is on synthetic text — see [CHANGELOG.md](CHANGELOG.md) §19.

`adversarial` stress-tests detection: it rewrites each labelled query into a human-readable but
harder-to-detect twin — spaced/punctuated numbers, leetspeak, Unicode homoglyphs, entities split
across a clause, indirect references ("my wife", "her GP"), typos, and benign distractors — keeping
every gold offset valid, then reports the F1 degradation of each condition per attack as a table +
heatmap, with a generated notes file. The finding is that different attacks break different layers
(structure attacks hit the regex, content attacks hit the NER/learned layers), and that the one attack
no offline layer survives — relational references — is exactly the case only a semantic reader could
handle. Every figure is on synthetic text — see [CHANGELOG.md](CHANGELOG.md) §20.

The older per-phase benchmark scripts print the same detection/scoring/leakage figures to a
terminal and are kept as an independent cross-check — the harness reproduces §8's and §11's numbers
a second way on purpose:

```bash
python scripts/benchmark_detection.py        # detection precision / recall / F1
python scripts/benchmark_scoring.py          # predicted-vs-gold risk error
python scripts/benchmark_reformulation.py    # what survives into the sanitized query
python scripts/benchmark_pipeline.py         # protected vs baseline, end to end
```

The whole pipeline runs with no API key and no local model — set `LLM_PROVIDER=mock` for a canned
backend that marks every reply as canned. **Utility itself has not been measured**; `utility_eval`
reports a similarity *proxy* and an opt-in, unvalidated LLM-as-judge, and no usability study has
been run.

Everything only measures; nothing in the engine is tuned against the corpus, and every CSV and
figure is byte-identical run to run. What the numbers do **not** establish is kept in
[docs/limitations.md](docs/limitations.md).

### Usability-study instrumentation

The interface can run a small human evaluation, and does so anonymously. On first load it shows a
consent screen, mints a random `participant_id` that maps to no name, and records per-task
telemetry — completion, condition (protected/baseline), edits, time-on-task, which suggestions were
accepted, and the risk score shown before sending. Participants can withdraw, which erases every
record held under their code. The participant's **query text is never stored in readable form**:
`STUDY_RAW_QUERIES` chooses between an irreversible `hash` and `omit` (the default), and there is no
`plain` option.

```bash
python scripts/analyze_study.py                              # descriptives + paired statistics
python scripts/analyze_study.py --init-qual data/study_qualitative   # empty coding workspace
python scripts/analyze_study.py --qual data/study_qualitative        # ... and the thematic pass
```

It reads the configured database (or a `--csv` export from `GET /export/study.csv`) and writes to
`data/study_analysis/`. Four passes: descriptive per-arm means; a **paired within-subject
comparison** of the two arms (the normality check that selected each test, effect sizes and bootstrap
intervals rather than bare p-values, a Holm adjustment across the four measures, and an explicit
statement of what a sample that size could and could not detect); an optional **thematic-coding**
pass over interview transcripts, with Cohen's kappa when two coders' labels are supplied; and a
`study_results.json` merging all three. The coding templates are **empty** — the tool never proposes
a theme — and the workspace is git-ignored, because transcripts are identifiable data.

**No usability study has been run**: this is the instrument and the analysis, and any numbers
they print on a developer machine are from mock data, not a finding. See
[docs/limitations.md](docs/limitations.md) §12.

## Running it

The easy way is `./start.sh` (see [Quick start](#quick-start)): it starts the API and the web
interface together, waits for each to be ready, and opens your browser. This section is the manual
version — two terminals, started by hand — for when you want to run the pieces separately.

**1. Choose a provider.** `./setup.sh` already wrote a `.env` that uses `mock` (canned replies, no
model, nothing leaves the process — everything works and the answers are fixed strings that say
so). To use something else, edit `LLM_PROVIDER` in `.env`:

- **`mock`** — the default. Good for a walkthrough or a wiring check.
- **`ollama`** — a real model, running locally and free. The one-command way is
  `./scripts/setup_ollama.sh`, which installs Ollama if needed, starts the server, and pulls the
  model. By hand it is two *separate* steps — `ollama serve` runs a server and does not return, so
  it needs its own terminal:

  ```bash
  ollama serve
  ```

  then, in another terminal, pull the model once and point `.env` at it:

  ```bash
  ollama pull llama3
  ```

  Set `LLM_PROVIDER=ollama` in `.env`. This is the right choice if you intend to enable either
  component that reads the raw query, because the raw text then reaches a model on the same machine
  as the data and goes no further.
- **`openai`** — a hosted model. Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`.
  Sanitized queries still cross the network to OpenAI; that is the arrangement the tool is designed
  for.

**2. Start the API.**

```bash
./scripts/run_backend.sh
```

**3. Start the interface.**

```bash
./scripts/run_frontend.sh
```

It opens on <http://127.0.0.1:5173> and installs its dependencies on first run. Type a query with
real-looking details in it and the interface will highlight what it found, score the risk, show
you the exact sentence that would be sent, and let you change how each category of value is
handled before you send anything.

### The API on its own

```bash
./scripts/run_backend.sh
```

Interactive OpenAPI docs on <http://127.0.0.1:8000/docs>. `POST /analyze` detects and scores
without calling a model or writing a log row — it is meant to run as you type. `POST /reformulate`
sanitizes and returns the rewrites for review, still without sending anything. `POST /query` is the
only endpoint that reaches a provider or logs an interaction. `GET` and `DELETE /session/{id}` read
and withdraw one conversation's record.

The bind address is `127.0.0.1` and is not configurable in that script. The server holds
placeholder mappings in memory and a log of real queries on disk, so the project's claim that the
mapping never leaves the machine that made it holds only while the server *is* that machine.
Allowed browser origins are an explicit list rather than `*`, for the same reason.

Interactions are written to a git-ignored SQLite file under `data/`. `LOG_RAW_QUERIES` chooses how
much of your own text goes into it — `plain` (the default), `hash` or `omit` — and no setting makes
a row anonymous, because the sanitized query is kept under all three. `DELETE /session/{id}` erases
a conversation from the database and drops its mapping from memory. See
[docs/limitations.md](docs/limitations.md) §9 for what that does and does not guarantee.

The study endpoints are anonymous by construction: `POST /study/consent` and `POST /study/event`
record telemetry keyed only by a random `participant_id`, `DELETE /participant/{id}` erases every
row for a participant on withdrawal, and `GET /export/study.csv` returns one flat CSV across all
participants for quantitative analysis:

```bash
curl -s http://127.0.0.1:8000/export/study.csv -o data/study_export.csv
```

`scripts/analyze_study.py` (or `make study`) reads that export — or the database directly — and
writes the descriptive means, the paired comparison, up to four figures and a `study_results.json`
synthesis to `data/study_analysis/`. Note what it *cannot* do: because the study log has no column a
query could be written to, per-participant **leakage is not measurable** from it. The compared
measure is `risk_before_send`, the meter's own estimate at the moment of sending, and it is labelled
that way everywhere it appears.

### The interface on its own

```bash
cd frontend && npm install && npm run dev
```

Point it somewhere other than the default with `VITE_API_BASE_URL` in `frontend/.env.local` — and
note what that means before you do: the page sends your **raw**, unsanitized query to whatever it
names, on every typing pause, so aiming it at a machine you do not control moves exactly the data
this project exists to protect. Its own checks are `npm test` (vitest) and `npm run typecheck`,
which is the frontend's counterpart to `mypy --strict`.

The interface deliberately holds no provider credential and has no way to obtain one. Every call
it makes goes to the local API, and the two endpoints it calls while you type — `/analyze` and
`/reformulate` — reach no model at all.

**If time runs short, `ppassist` can be driven from a single-file Streamlit app instead.** The core
is UI-agnostic by design: `run_pipeline(query)` returns everything a screen needs, so a usable
demo is a few dozen lines with no build step, no Node and no second process. The React app is the
primary interface and the one to evaluate — it is what supports live highlighting, per-entity
review and the Protected/Baseline switch a study needs — but the fallback exists and costs nothing
to keep in reserve. Nothing in `ppassist/` or `backend/` would change.

## Requirements

- **OS:** macOS, Linux or Windows. The Python core and the web interface are cross-platform; each
  platform has its own one-command launchers — `setup.sh`/`start.sh` on macOS/Linux, `setup.bat`/
  `start.bat` (PowerShell `setup.ps1`/`start.ps1`) on Windows.
- Python **3.11–3.13** (verified on 3.12.13, macOS arm64). Note the upper bound: **3.14 will not
  work** — spaCy publishes no 3.14 wheel, so the install fails with a C compiler error rather than a
  clear message. 3.13 is fine (spaCy and its compiled dependency `thinc` both ship cp313 wheels).
  Setup finds a usable interpreter itself and, if it cannot, lists every Python it found with the
  reason each was rejected.
- ~1 GB of disk for the spaCy `en_core_web_lg` model
- Node 20+ for the web interface (verified on 26.4.0, npm 11.17.0). Optional — the API and the
  Python evaluations run without it.

> **Windows note.** The app and the launchers are cross-platform, and the Windows path has now been
> run end-to-end on Windows 11 (Windows PowerShell 5.1 — the interpreter `setup.bat` itself invokes —
> with Python 3.12.10 and Node 24.16.0): setup, the full gate (ruff, `mypy --strict`, 767 Python
> tests, 112 frontend tests), `doctor.ps1`, `start.ps1`, and a real query answered by a local Ollama
> model. Run `.\scripts\doctor.ps1` after setup — it checks every piece and prints the fix for
> anything missing. The verification gate on Windows is `.\scripts\test.ps1`.
>
> If you are moving a checkout from macOS, **delete `.venv`, `frontend/node_modules` and any
> `__pycache__` directories first**. They contain platform-specific binaries (a macOS interpreter, a
> `lightningcss-darwin-arm64` build) and bytecode compiled against macOS paths, and reusing them
> produces errors that look like your Python install is broken when it is not.

### "No suitable Python found" on Windows

Setup looks well beyond `PATH`: the `py` launcher (including `py --list-paths`), version-suffixed
names, the standard install folders under `%LOCALAPPDATA%\Programs\Python` and `Program Files`, and
the registry. It also ignores the zero-byte **Microsoft Store alias** stubs in `WindowsApps`, which
masquerade as `python.exe` and open the Store instead of reporting a version. If it still finds
nothing usable it prints every interpreter it saw and why each was rejected, so the message
distinguishes "no Python at all" from "only a 3.14, which is too new".

Two things to check first:

1. **Install 3.12 from [python.org](https://www.python.org/downloads/windows/)** — pick a *Windows
   installer (64-bit)* under a 3.12.x release, tick **"Add python.exe to PATH"**, and leave **"py
   launcher"** ticked. Installing 3.12 does not remove a 3.13 or 3.14 you already have.
2. **Open a new terminal afterwards.** A window opened before the install still has the old `PATH`,
   so `python` appears missing however many times you re-run setup.

If Python is somewhere unusual, point setup straight at it (quotes matter if the path has a space):

```powershell
$env:SETUP_PYTHON = 'C:\Program Files\Python312\python.exe'; .\setup.ps1
```

## Local setup

The recommended path is `./setup.sh` (or `make setup`): it finds a usable Python (3.11–3.13,
skipping one too new for the pinned dependencies), creates the venv, installs everything, downloads
the spaCy model, and writes a ready-to-run `.env`. It is safe to re-run and prints exactly what to
do next. The rest of this section is the by-hand equivalent, for when you want to see every step.

The whole thing as one line:

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e . && python -m spacy download en_core_web_lg
```

(Use whichever `python3.x` you have in the 3.11–3.13 range; `./setup.sh` picks one for you.)

Step by step:

1. **Create and activate a virtual environment**

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

2. **Install dependencies and the `ppassist` package in editable mode**

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

3. **Download the spaCy model** (required by the detection module; not a pip dependency)

```bash
python -m spacy download en_core_web_lg
```

4. **Configure the environment** (`./setup.sh` already does this for you)

```bash
cp .env.example .env
```

The template defaults to `LLM_PROVIDER=mock`, so a fresh copy runs immediately with no API key and
no model. Switch to a real model when you want one: run `./scripts/setup_ollama.sh` and set
`LLM_PROVIDER=ollama` to run entirely locally, or fill in `OPENAI_API_KEY` and set
`LLM_PROVIDER=openai` for a hosted model. `.env` is git-ignored and must never be committed.

Two optional components — semantic detection and LLM rewriting — have to read a query *before* it
is sanitized, so they are the documented exceptions to the invariant above. Both are off unless
`ALLOW_RAW_QUERY_TO_PROVIDER=true`, and when you do enable them, Ollama is the right provider
rather than merely the cheaper one: raw text reaching a model on the same machine as the data is a
far smaller trade-off than raw text reaching a hosted one. See
[docs/limitations.md](docs/limitations.md) §4.

5. **Run the tests**

```bash
pytest
```

A clean checkout should report all tests passing and `import ppassist` should succeed:

```bash
python -c "import ppassist; print(ppassist.__version__)"
```

The full gate (ruff, `mypy --strict`, pytest with doctests, and the frontend's typecheck + vitest)
is `./scripts/test.sh` or `make test`; add `--python-only` to skip the frontend when Node is not
installed. On Windows the same gate is `.\scripts\test.ps1`, with `-PythonOnly` for the same
purpose — `make` and `bash` are not installed by default there, so the PowerShell mirrors are the
supported path rather than a convenience.

6. **Regenerate the corpus** (optional — it is committed under `data/`)

```bash
make gen-data          # or: python -m ppassist.data_gen.build_dataset --train 500 --test 150
```

## Reproducibility

Every reported number regenerates from a clean checkout, because every stage except a real
provider call is deterministic. All randomness derives from the single `SEED` in `.env` (default
42): the synthetic generator is seeded from it (the test split uses `SEED + 100000` to decorrelate
the streams), Faker pseudonyms are seeded from the value they replace, and the optional `DP_NUMERIC`
noise is seeded from its input. Generated dates of birth are anchored to a fixed reference date
rather than the wall clock, so the corpus does not drift from one day to the next (a bug that the
finalization pass caught and fixed). Nothing uses global `random`/`numpy` RNG state, so there is no
hidden state and no `seed_everything()` helper to call — the seed is passed explicitly wherever it
is needed. The evaluation harness reads the **committed corpus file** and does no sampling of its
own, so `python -m eval.run_all` writes byte-identical CSVs and figures run to run (the summary's
timestamp and commit hash are the only things that change). This contract is pinned by
`tests/test_reproducibility.py` (CLI byte-identity, the CLI default seed being the configured
`SEED`, and end-to-end pipeline determinism) alongside the per-module determinism tests.

The one thing that is **not** reproducible is a real model's output: `temperature=0` and Ollama's
seed narrow the variance, but no hosted provider promises byte-identical replies, so any result
involving a real provider records the provider and model and is not described as regenerable. Use
`LLM_PROVIDER=mock` for a fully deterministic run.

## Limitations & scope

The measured results are honest but narrow, and the write-up should cite these caveats.
[docs/limitations.md](docs/limitations.md) is the full register, argued and deliberately
number-free so it cannot drift; `eval/results/limitations.md` is its generated companion, carrying
each limitation's measured figure and the results file it was quoted from (`make limitations`). The
headline points:

- **The corpus is synthetic.** Detection, scoring and leakage are measured on 150 Faker-generated,
  template-based queries — uniformly well-formed text, not evidence about messy real-world input,
  and the address layer is UK-only (§1, §5).
- **The risk weights are researcher-assigned priors, not estimates.** Risk "agreement" measures
  whether the scorer reproduces *this rubric*, not whether the rubric is correct; both sides use the
  same priors, so the weights are never tuned against the corpus (§2, §3).
- **Utility is a proxy, not utility.** `utility_eval` reports lexical retention (and an opt-in,
  unvalidated LLM-as-judge); a query can keep its wording and still lose the one detail its answer
  needed. True utility needs a human study (§11).
- **`DP_NUMERIC` carries no formal differential-privacy guarantee** on free-text numbers — no
  neighbouring-dataset relation, operator-declared sensitivity, no budget accounting. It is opt-in
  and in no default policy, and its docstring says so at length (§7).
- **No usability study has been run.** The consent gate, anonymous withdrawable logging, CSV export
  and analysis script are the *instrument* for a 15–25-participant evaluation, not a finding; any
  numbers `analyze_study.py` prints on a dev machine come from mock data (§12).
- **The trained detector's accuracy is synthetic, and its real-world gap is unmeasured.** The
  ~0.997 synthetic F1 is template memorisation on self-authored data, not evidence of real-world
  detection. The real-text (Enron) pipeline that would measure the gap now exists (§18), but no
  human has annotated a set, so `evaluate_model` reports the synthetic→real gap as future work
  rather than fabricating it. The generative chat model is never fine-tuned — only the detector
  is (§17).
- **"Local-only" is a property of the machine, not the code.** Deployed to a host the user does not
  control, the same server makes the mapping that operator's to defend; the dev scripts bind
  `127.0.0.1` for this reason (§9).

## Repository layout

| Path | Purpose |
| --- | --- |
| `ppassist/` | Pure-Python, UI-agnostic core (detection, scoring, reformulation, LLM, logging) |
| `backend/` | FastAPI application exposing the pipeline over HTTP, plus server-side sessions |
| `frontend/` | React + Vite + TypeScript user interface |
| `data/` | Datasets and the SQLite log store (contents git-ignored) |
| `docs/` | Limitations register and other write-up material |
| `eval/` | Evaluation harness, metrics and figure generation |
| `tests/` | pytest suite |
| `scripts/` | One-off developer and experiment scripts |

## Notes

- Version-controlled with git on branch `main`, with `origin` pointing at the project's GitHub
  repository. The published history is a **single commit**, not one commit per build phase, so the
  phase-by-phase account of what landed when is the checklist in [CHANGELOG.md](CHANGELOG.md) §5 rather
  than `git log`.
- Quote paths in shell commands. The checkout no longer lives under a directory with a space in its
  name, but the launchers still quote defensively and a checkout placed somewhere that does (a user
  folder with a space, for instance) will otherwise break.
