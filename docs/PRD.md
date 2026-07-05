# Product Requirements Document — AutoPipeline

| | |
|---|---|
| **Product** | AutoPipeline — Automated Revenue Analytics Pipeline |
| **Version** | 0.1 (Phase 0 draft) |
| **Date** | 2026-07-02 |
| **Owner** | Mrunal Patil |
| **Status** | Approved plan → in development |

---

## 1. Problem statement & background

Business revenue analysis today is a chain of manual, skilled steps. A representative real case (the motivating internship project — cruise-ship spa revenue analytics):

1. Hand-written Snowflake SQL with `LEFT JOIN`s across five table families (spa services, nationality, ship details, region, age groups) to assemble a ~1,000 × 80 dataset.
2. Hand-written Python cleaning: dropping null columns, one-hot encoding categoricals (fiscal quarter, season), fixing inconsistent date formats, IQR-based outlier removal.
3. Manual EDA: summary statistics, Pearson correlation matrix, box plots.
4. Manual model comparison: Linear Regression vs. Random Forest vs. XGBoost, 80/20 split, 5-fold CV, R²/MSE/RMSE.
5. Manual dashboard construction in Power BI for senior management.

Every step requires an analyst or data scientist to write code, make judgment calls, and assemble outputs. The process takes days, is error-prone (e.g., unsorted extraction causing date mismatches), and is not reproducible or auditable.

**AutoPipeline automates steps 2–5**: feed it a revenue/business dataset and it profiles, cleans, explores, trains and selects the best model, and produces an interactive dashboard with plain-English, fact-grounded insights — automatically, in minutes, with a full audit trail.

**One-line pitch**: *From raw revenue data to a management-ready dashboard and plain-English insights in one command — no analyst pipeline-building required.*

## 2. Goals

- **G1** — Zero-code path: raw CSV → shareable interactive dashboard + insights with a single command (or single upload in Phase 2).
- **G2** — Hybrid intelligence: an LLM agent proposes the cleaning/modeling strategy and writes the narrative; a deterministic rule engine produces the identical artifact types when the LLM is unavailable or misbehaves. The pipeline **never** hard-fails because of the LLM.
- **G3** — Trustworthiness: every automated decision is logged with provenance (LLM vs. rules), every number in the narrative is computed by the pipeline (never by the LLM), and any run is exactly replayable.
- **G4** — Production quality: installable package, typed contracts, test suite, config management — a foundation a startup could build on.

### Non-goals (scope fences)

- **NG1** — Generic any-domain AutoML (scope: revenue/business tabular data, regression target).
- **NG2** — Classification or time-series forecasting (Phase 3 candidates at most).
- **NG3** — LLM-generated arbitrary code execution (the LLM only selects from whitelisted, bounded operations).
- **NG4** — Real-time scoring API / model serving.
- **NG5** — Power BI integration (dashboard is auto-generated Plotly HTML / Streamlit).
- **NG6** — Multi-user auth and multi-tenancy (Phase 2 app is single-user).

## 3. Personas, stakeholders & user stories

| Persona | Relationship to the system | Needs |
|---|---|---|
| **Business/BI analyst** (primary user) | Feeds data in, runs the pipeline | Zero-code path; safe defaults; readable cleaning log to defend the numbers |
| **Senior management** (consumer) | Reads outputs, makes decisions | Plain-English executive summary, interactive dashboard, visible caveats |
| **Data scientist** (power user) | Inspects/overrides stages | Notebook mode, editable plan JSONs, replay, CV leaderboard (mean±std), feature importances |
| **Data engineer / IT** (operator) | Deploys it, guards the data | .env/config management, LLM kill switch, aggregates-only egress, bounded API cost |
| **Founder/maintainer** | Builds, demos, pitches it | Clean tested package; a demo that cannot fail on stage (offline fallback) |

**User stories**

- US-1 (analyst): *As an analyst, I can run `autopipeline run sales.csv --target total_revenue` and get a shareable `report.html` without writing any cleaning, modeling, or charting code.*
- US-2 (analyst): *As an analyst, I can read a cleaning log that states every action taken and why, so I can defend the numbers to my manager.*
- US-3 (management): *As a manager, I can read an executive summary and interact with the dashboard without understanding the pipeline, and every claim cites a computed fact.*
- US-4 (data scientist): *As a data scientist, I can open a notebook, run the pipeline stage by stage, inspect and hand-edit the cleaning plan JSON, and re-run from that stage.*
- US-5 (data scientist): *As a data scientist, I can replay a past run's saved plans and reproduce its cleaned data and model metrics exactly.*
- US-6 (operator): *As an operator, I can disable the LLM entirely (kill switch) or restrict it to aggregate statistics only, and know API cost is bounded per run.*
- US-7 (founder): *As the founder, I can demo the full pipeline offline with no API key and no network, using bundled synthetic data.*

## 4. Functional requirements

- **FR-1 Ingest**: load a tabular dataset from CSV or Parquet; handle dtype inference and messy headers.
- **FR-2 Profile**: produce a `DataProfile` — per-column dtype, null %, cardinality, summary stats, truncated sample values; dataset-level row/duplicate counts.
- **FR-3 Plan (cleaning)**: produce a validated `CleaningPlan` — target column, per-column role/imputation/encoding/outlier decisions — via LLM planner or rule engine; record `PlanProvenance`.
- **FR-4 Clean**: execute the plan through a whitelisted operation registry in a fixed order; emit `clean.parquet` + `CleaningLog` (every action + reason + rows affected).
- **FR-5 EDA**: compute summary stats, Pearson correlation matrix, revenue aggregations by categorical dimension; build a `FactSheet` of id'd, deterministic facts.
- **FR-6 Plan (modeling)**: produce a validated `ModelingPlan` (candidate models, CV folds, test size, metric, feature selection, preset) via LLM or rules.
- **FR-7 Model**: train candidates in leakage-safe sklearn Pipelines (encoding inside ColumnTransformer, fitted per CV fold), evaluate R²/MSE/RMSE/MAE with k-fold CV, select the winner, persist it.
- **FR-8 Insights**: generate an `InsightsReport` (executive summary + 3–8 insights) where every insight cites FactSheet ids; hallucinated citations are rejected; template fallback exists.
- **FR-9 Report**: render a single self-contained `report.html` — run summary & provenance, data quality, EDA charts, model leaderboard, insights — shareable by email/Slack.
- **FR-10 Replay**: re-run with saved plan JSONs (`--cleaning-plan`, `--modeling-plan`), bypassing the planner, reproducing results exactly.
- **FR-11 CLI**: `autopipeline synth | run | report` with `--target`, `--no-llm`, replay flags.
- **FR-12 Synthetic data**: seeded generator of a realistic cruise-spa revenue dataset with injected pathologies (nulls, outliers, duplicates, mixed date formats, constant/id columns) for demos and tests.

## 5. Non-functional requirements

- **NFR-1 Offline operation**: full pipeline runs with no API key, no network; all LLM decision points have deterministic fallbacks producing identical artifact types.
- **NFR-2 Reproducibility**: one config seed drives numpy/sklearn/xgboost; same seed + same plans ⇒ byte-identical metrics. All plans persisted as JSON per run.
- **NFR-3 Data egress control**: LLM sees aggregate profile only by default; sample rows opt-in (max 5, truncated); insights LLM sees only the FactSheet, never raw data; `llm.enabled=false` kill switch.
- **NFR-4 Bounded LLM cost**: ≤3 LLM calls per run (+≤1 corrective retry each), bounded max_tokens, temperature 0.
- **NFR-5 Safety**: no eval/exec of LLM output; enum-whitelisted operations only; all LLM free text HTML-escaped in reports; Pydantic + semantic validation of every plan.
- **NFR-6 Auditability**: every run writes a manifest with provenance, config, stage timings, and raw LLM responses for debugging.
- **NFR-7 Testability**: the fallback ladder (no key / timeout / invalid JSON / semantic failure) is fully covered by mocked tests; e2e test runs offline in CI.
- **NFR-8 Performance**: a 1,000 × 80 dataset completes end-to-end in ≈2 minutes on a laptop (default presets).

## 6. Inputs & outputs contract

### Inputs

1. **Required**: one tabular revenue/business dataset — CSV/Parquet (Phase 1). Excel and Snowflake/Postgres connectors are Phase 3 candidates.
2. **Optional hints**: `--target` column; columns to ignore; a free-text business-context blurb embedded in LLM prompts.
3. **Configuration**: LLM provider (OpenRouter or Groq), model id, API key, seed, `llm.enabled`, `send_sample_rows` — via `.env` + `configs/default.yaml`.
4. **Replay inputs**: saved `cleaning_plan.json` / `modeling_plan.json` from a prior run.

### Outputs (per run, under `artifacts/<run_id>/`)

| Output | Audience | Format |
|---|---|---|
| `report.html` — interactive dashboard (EDA, leaderboard, insights) | Management + analyst | Self-contained HTML |
| Executive summary + cited insights | Management | Report section + `insights.json` |
| Cleaned dataset + cleaning log | Analyst | `clean.parquet` + `cleaning_log.json` |
| Best model + metrics leaderboard | Data scientist | `best_model.joblib` + `model_results.json` |
| Audit trail: plans, provenance, manifest | Operator / compliance | JSON |

## 7. Success metrics & acceptance criteria

- **AC-1**: A non-technical manager understands `report.html` unaided in < 5 minutes.
- **AC-2**: An analyst goes from raw CSV to shareable dashboard with zero code, one command.
- **AC-3**: `make demo` completes offline (no `.env`, no network); report shows provenance = "rule engine".
- **AC-4 (chaos check)**: with a garbage LLM model id configured, the run still completes via fallback with `fallback_reason` populated — never crashes.
- **AC-5**: same seed + saved plans reproduce `model_results.json` byte-for-byte.
- **AC-6**: `pytest` passes fully offline; all fallback-ladder paths covered.
- **AC-7**: holdout R² > 0.6 on the bundled synthetic dataset.

## 8. Phased roadmap

| Phase | Deliverables | Definition of done |
|---|---|---|
| **P0 — PRD & architecture** | D0: `docs/PRD.md`, `docs/architecture.md` | This document; first commit |
| **P1 — Notebook pipeline** | D1 package · D2 synth generator + example CSV · D3 CLI · D4 notebooks 00–05 · D5 HTML report generator · D6 tests + README | All AC above pass locally |
| **P2 — Web app** | D7 Streamlit app · D8 deployment (Streamlit Cloud or Docker) | Upload → run → tabbed dashboard → downloads |
| **P3 — Candidates (not commitments)** | Snowflake/Postgres connectors, Excel ingest, classification targets, scheduled runs | Prioritized after P2 feedback |

## 9. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Data egress to LLM providers (column names, sample values) | Privacy/compliance | Aggregates-only default; sample rows opt-in and capped; kill switch; documented clearly |
| LLM nondeterminism (even at temp 0) | Reproducibility | All plans persisted as JSON; replay flags reproduce any run exactly |
| LLM invalid/insane output | Reliability | Pydantic + semantic validation, one corrective retry, whole-plan fallback |
| Insight hallucination | Credibility with management | Fact-id citation contract; validator rejects uncited/unknown facts; report footnote |
| Provider model-id churn (OpenRouter/Groq) | Demo breakage | Model id is config; fallback means a dead model degrades, never breaks |
| Outlier removal pre-split | Minor statistical leakage | Accepted at this scale; flagged in report caveats; revisit in P2 |
| Small data (~1k rows) | CV metric variance | Report mean±std; tiny tuning grids only |
| XGBoost on macOS | Setup friction | README: `brew install libomp` |
| Scope creep toward generic AutoML | Focus | Non-goals above; new capabilities only as new enum members with tests |
