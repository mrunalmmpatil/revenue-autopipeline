# revenue-autopipeline

**From raw revenue data to a management-ready dashboard and plain-English
insights in one command — no analyst pipeline-building required.**

Feed it a tabular revenue dataset (CSV/Parquet) and it profiles, cleans,
explores, trains and selects the best regression model, and renders a single
self-contained two-tab `report.html` — **Business Insights** (LLM executive
brief, adaptive KPI tiles, recommendations) and **Pipeline Report** (cleaning
log, EDA, model leaderboard) — with a full audit trail, in minutes. The report
is responsive, ships light **and** dark mode (auto-detected, toggleable), and
its color theme adapts to the business: the LLM picks from a set of
CVD-validated palettes (`classic` / `forest` / `ember`), keyword rules pick
offline, and `--theme` overrides both.

```bash
autopipeline run sales.csv --target total_revenue
```

## How it works

```
 CSV/Parquet ─▶ INGEST ─▶ PROFILE ─▶ PLANNER ─▶ CLEAN ─▶ EDA ─▶ MODEL ─▶ INSIGHTS ─▶ BUSINESS ─▶ REPORT
                                    LLM ⇄ rules            FactSheet      cites facts  exec brief  report.html
```

- **Hybrid intelligence.** An LLM proposes the cleaning/modeling strategy and
  writes the narrative; a deterministic rule engine produces the identical
  artifact types whenever the LLM is unavailable or misbehaves. The pipeline
  **never hard-fails because of the LLM**.
- **Plans, not code.** The LLM returns JSON plans constrained to enums and
  bounded numbers, validated by Pydantic plus semantic cross-checks, with one
  corrective retry. Execution happens only through a whitelisted operation
  registry — no eval/exec, ever.
- **FactSheet grounding.** All numbers are computed by pandas/scikit-learn and
  given stable fact ids. The insights LLM sees only the FactSheet and must cite
  fact ids; hallucinated citations are rejected. The LLM narrates, it never
  calculates. The business brief goes one step further: the LLM even *chooses
  which KPI tiles to show* — but only by fact id, so the values on the tiles
  are always pipeline-computed. Same principle for the report theme: the LLM
  picks a theme *name* from a pre-validated set (every palette passes
  colorblind-safety and contrast checks for both light and dark surfaces),
  never raw colors.
- **Provenance everywhere.** Every plan records whether it came from the LLM,
  the rule fallback (and why), or a replay — displayed in the report header and
  saved in the run manifest with stage timings and raw LLM responses.

Full details: [`docs/PRD.md`](docs/PRD.md) ·
[`docs/architecture.md`](docs/architecture.md)

## Quickstart

Requires Python 3.11+.

```bash
make venv install        # or: python3 -m venv .venv && .venv/bin/pip install -e ".[dev,llm]"
make test                # 160 offline tests
make demo                # synthetic data -> full offline run -> artifacts/<run_id>/report.html
```

`make demo` needs **no API key and no network** — the rule-based planners and
the template insight writer produce the complete report.

## LLM mode (optional)

The planner talks to any OpenAI-compatible provider; OpenRouter and Groq are
preconfigured. The default is **free-tier**: `openrouter/free` (an auto-router
across available free models), falling back to `meta-llama/llama-3.3-70b-instruct:free`
— it needs a key but no credits. Free tier is rate-limited (~50 requests/day on a
no-credit account; a 429 just falls back to the rule-based planner), so add a few
dollars of OpenRouter credits for reliable LLM runs. Open the `.env` file at the
repo root (gitignored; created from `.env.example` if missing), paste your key,
and (optionally) override the model:

```bash
OPENROUTER_API_KEY=sk-or-...                                          # your key
# Optional — the default is already free-tier. Use any openrouter.ai/models id
# for a paid, higher-throughput model:
AUTOPIPELINE_LLM__MODEL=openrouter/free
AUTOPIPELINE_LLM__FALLBACK_MODEL=meta-llama/llama-3.3-70b-instruct:free

# or Groq instead:
AUTOPIPELINE_LLM__PROVIDER=groq
AUTOPIPELINE_LLM__MODEL=llama-3.3-70b-versatile
GROQ_API_KEY=gsk_...
```

Verify the connection before a full run:

```bash
.venv/bin/autopipeline llm-check
# provider : openrouter
# model    : openrouter/free
# fallback : meta-llama/llama-3.3-70b-instruct:free
# reply    : ready
# LLM connection OK — runs will use the LLM planners.
```

Then run without `--no-llm` (or `make demo-llm`). Cost is bounded: at most 4
LLM calls per run (cleaning plan, modeling plan, insights, business report)
plus at most one corrective retry each — doubled when `FALLBACK_MODEL` is set —
temperature 0, bounded `max_tokens`.

Privacy: the LLM sees **aggregate statistics only** (the data profile / the
FactSheet), never raw rows. `AUTOPIPELINE_LLM__SEND_SAMPLE_ROWS=true` opts in
to at most 5 truncated sample values per column. `AUTOPIPELINE_LLM__ENABLED=false`
(or `--no-llm`) is the kill switch.

## CLI

```bash
autopipeline synth -o data/demo.csv -n 1000 --seed 42   # synthetic demo dataset
autopipeline run data/demo.csv --target total_spa_revenue --no-llm
autopipeline run sales.csv --context "cruise ship spa revenue, one row per voyage"
autopipeline run sales.csv --theme forest               # pin the report theme (classic|forest|ember)
autopipeline report artifacts/<run_id>                  # re-render report.html from a saved run
```

### Replay a run exactly

Every run saves its plans as JSON. Replaying them bypasses the planner and
reproduces the cleaned data and model metrics exactly (LLM nondeterminism
neutralized):

```bash
autopipeline run data/demo.csv \
  --cleaning-plan artifacts/<run_id>/cleaning_plan.json \
  --modeling-plan artifacts/<run_id>/modeling_plan.json
```

Determinism: one config seed drives numpy/scikit-learn/xgboost — same seed +
same plans ⇒ identical metrics.

## Artifacts (per run, under `artifacts/<run_id>/`)

| File | What it is |
|---|---|
| `report.html` | Self-contained two-tab dashboard: Business Insights + Pipeline Report; themed, responsive, light/dark toggle (share by email/Slack) |
| `insights.json` | Executive summary + fact-cited insights |
| `business_report.json` | LLM executive brief: headline, LLM-chosen KPI tiles, findings, recommendations. Absent when the ladder fails — the business tab then shows insights + rule-selected KPIs |
| `business_provenance.json` | Which model wrote the brief, or why the fallback kicked in |
| `clean.parquet`, `cleaning_log.json` | Cleaned data + every action taken and why |
| `cleaning_plan.json`, `modeling_plan.json` | The replayable plans |
| `fact_sheet.json`, `eda.json`, `profile.json` | The computed ground truth |
| `best_model.joblib`, `model_results.json` | Winning sklearn pipeline + CV leaderboard |
| `manifest.json` | Provenance, timings, redacted config |

## Notebooks

`notebooks/00–05` drive the pipeline stage by stage with the same functions the
CLI uses; the context is persisted after every stage, so each notebook reloads
it from disk (`PipelineContext.load`) — inspect or hand-edit a plan JSON and
re-run from that point. Execute all of them headlessly with `make notebooks`.

## Project layout

```
src/autopipeline/
  schemas.py            # every cross-stage contract (Pydantic) + semantic validators
  config.py             # pydantic-settings: .env + configs/default.yaml
  synth.py              # seeded synthetic dataset with injected pathologies
  ingestion.py          # CSV/Parquet loading
  profiling.py          # DataProfile (aggregates only)
  agent/                # LLM client, prompts, decision ladder, rule fallback
  cleaning/             # whitelisted operation registry + fixed-order executor
  eda.py                # stats, correlations, group revenue, FactSheet builder
  modeling/             # model registry + leakage-safe trainer (CV leaderboard)
  insights.py           # fact-grounded narrative (LLM or template)
  business.py           # LLM executive brief + adaptive rule-based KPI picker
  reporting/            # Plotly charts + Jinja2 -> self-contained two-tab report.html
  context.py            # PipelineContext: persisted artifact bus
  pipeline.py           # stage functions + orchestrator
  cli.py                # Typer CLI (synth / run / report)
```

## Notes

- **xgboost on macOS** needs the OpenMP runtime: `brew install libomp`. Without
  it, xgboost is skipped with a warning and the remaining candidates are
  compared — the run still completes.
- All LLM free text is HTML-escaped in the report; chart fragments are the only
  markup inserted raw, and they are generated locally by Plotly.
- `pytest` runs fully offline; the test suite guards the whole fallback ladder
  (no key / timeout / invalid JSON / semantic failure / hallucinated citations).

## Future scope

- **Optional parallel modeling (`--fast` mode).** RandomForest runs
  single-threaded (`n_jobs=1`) so that a fixed seed reproduces `model_results.json`
  byte-for-byte (AC-5). Larger, high-cardinality datasets therefore spend a
  couple of minutes in cross-validation. A future opt-in mode could set
  `n_jobs=-1` (all cores), cutting RF CV to well under a minute, and relax the
  reproducibility guarantee from byte-identical to a small numeric tolerance
  (~1e-6). Speed comes today from bounded trees (capped depth + leaf floor) and
  the model-cardinality guard, which keep runs deterministic.
