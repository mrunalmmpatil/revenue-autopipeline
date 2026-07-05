# AutoPipeline — Architecture

Block-level architecture of the automated revenue analytics pipeline. See `PRD.md` for requirements.

## Block diagram (Mermaid)

```mermaid
flowchart TB
    subgraph IF["Interfaces (thin drivers — no pipeline logic)"]
        CLI["CLI (Typer)"]
        NB["Notebooks 00–05"]
        APP["Streamlit app (Phase 2)"]
    end

    DATA["CSV / Parquet<br/>+ --target, business-context blurb"]

    subgraph CORE["autopipeline package"]
        ING["INGESTION<br/>load_dataset()"]
        PROF["PROFILING<br/>build_profile() → DataProfile"]

        subgraph PLANNER["PLANNER (agent/)"]
            LLM["LLM client<br/>OpenRouter / Groq<br/>(OpenAI-compatible)"]
            FB["Rule-based fallback<br/>(deterministic heuristics)"]
            LLM -- "no API key / timeout /<br/>invalid JSON / semantic fail" --> FB
        end

        CLEAN["CLEANING<br/>whitelisted op registry,<br/>fixed order → CleaningLog"]
        EDA["EDA<br/>stats, Pearson matrix,<br/>FactSheet builder"]
        MODEL["MODELING<br/>ColumnTransformer + CV,<br/>select best, leaderboard"]
        INS["INSIGHTS<br/>LLM (FactSheet-grounded)<br/>or template fallback"]
        REP["REPORT<br/>Plotly + Jinja2"]
    end

    CTX[("PipelineContext<br/>persisted to artifacts/&lt;run_id&gt;/<br/>profile, plans, clean.parquet,<br/>fact_sheet, model.joblib,<br/>insights, manifest")]

    OUT["report.html<br/>self-contained interactive dashboard"]

    CLI --> ING
    NB --> ING
    APP --> ING
    DATA --> ING --> PROF --> PLANNER
    PLANNER -- "CleaningPlan (validated Pydantic + provenance)" --> CLEAN
    PLANNER -- "ModelingPlan (validated Pydantic + provenance)" --> MODEL
    CLEAN --> EDA --> MODEL --> INS --> REP --> OUT
    CORE <--> CTX
```

## Block diagram (ASCII)

```
                ┌─────────────────────── INTERFACES ────────────────────────┐
                │   CLI (Typer)   │   Notebooks 00–05   │  Streamlit (P2)   │
                └────────┬────────────────┬─────────────────────┬───────────┘
                         └────────────────┼─────────────────────┘
                                          ▼
 CSV / Parquet ──▶ ┌───────────┐    ┌───────────┐    ┌──────────────┐
   (+ --target,    │ INGESTION │───▶│ PROFILING │───▶│ DataProfile  │
    context blurb) └───────────┘    └───────────┘    └──────┬───────┘
                                                            ▼
              ┌───────────────── PLANNER (agent/) ──────────────────────┐
              │  ┌─────────────────┐  invalid / timeout  ┌────────────┐ │
              │  │   LLM client    │─── / no API key ───▶│ Rule-based │ │
              │  │ OpenRouter/Groq │                     │  fallback  │ │
              │  └─────────────────┘                     └────────────┘ │
              │        both emit validated Pydantic plans + provenance  │
              └──────────┬──────────────────────────────┬───────────────┘
                         ▼                              ▼
                   CleaningPlan                   ModelingPlan
                         ▼                              ▼
              ┌───────────────┐   ┌───────────┐   ┌───────────────┐
              │   CLEANING    │──▶│    EDA    │──▶│   MODELING    │
              │ (whitelisted  │   │ FactSheet │   │ (CV, select,  │
              │  op registry) │   │  builder  │   │  leaderboard) │
              └───────────────┘   └───────────┘   └───────┬───────┘
                                                          ▼
                                    ┌────────────┐   ┌────────────┐
                                    │  INSIGHTS  │──▶│   REPORT   │──▶ report.html
                                    │ (LLM/tmpl) │   │  (Plotly)  │
                                    └────────────┘   └────────────┘

        every stage reads/writes PipelineContext ⇄ persisted to artifacts/<run_id>/
        (profile, plans, clean.parquet, fact_sheet, model.joblib, insights, manifest)
```

## Components

| Component | Module(s) | Responsibility |
|---|---|---|
| Interfaces | `cli.py`, `notebooks/`, `app/` (P2) | Thin drivers over the same stage functions; zero pipeline logic |
| Ingestion | `ingestion.py` | Load CSV/Parquet, dtype inference |
| Profiling | `profiling.py` | `DataProfile`: dtypes, null %, cardinality, stats, truncated samples |
| Planner | `agent/client.py`, `agent/prompts.py`, `agent/planner.py`, `agent/fallback.py` | LLM proposes plans → Pydantic + semantic validation → corrective retry → whole-plan fallback; provenance always recorded |
| Cleaning | `cleaning/operations.py`, `cleaning/executor.py` | Enum→function registry; fixed op order: drop cols → parse dates → dedup → impute → outliers → coerce; emits `CleaningLog` |
| EDA | `eda.py` | Stats, Pearson matrix, groupby revenue aggregations; builds the id'd `FactSheet` that grounds all insights |
| Modeling | `modeling/registry.py`, `modeling/trainer.py` | Leakage-safe sklearn Pipelines (encoding in ColumnTransformer, fit per CV fold); CV leaderboard; winner persisted |
| Insights | `insights.py` | `FactSheet` → `InsightsReport`; every insight cites fact ids (validated); template fallback |
| Reporting | `reporting/` | Plotly figures + Jinja2 → single self-contained `report.html`; all LLM text escaped |
| Orchestrator | `pipeline.py`, `context.py` | Chains stages, persists `PipelineContext` after each, supports replay from saved plans |
| Contracts | `schemas.py` | Every cross-stage data structure is a Pydantic model — the single source of truth |
| Config | `config.py` | pydantic-settings over `.env` + `configs/default.yaml`; seed, LLM provider/model/toggles |
| Synthetic data | `synth.py` | Seeded cruise-spa dataset with injected pathologies for demos/tests |

## Key architectural decisions

1. **PipelineContext as the artifact bus** — stages are functions `stage(ctx) → ctx`; the orchestrator, CLI, notebooks, and Streamlit app are all thin drivers over the same functions. Persisted after every stage → any stage is inspectable and resumable.
2. **Plans, not code** — the LLM returns JSON plans constrained to enums and bounded numbers, validated by Pydantic + semantic cross-checks against the DataProfile. Execution happens only through the whitelisted registry. No eval/exec, ever.
3. **Whole-plan fallback** — on any LLM failure (no key, timeout, invalid JSON, semantic violation after one corrective retry) the rule engine produces the same Pydantic plan type. Provenance (`llm` vs `fallback`, reason) is recorded and displayed in the report header.
4. **FactSheet grounding** — all numbers are computed deterministically by pandas/sklearn; the insights LLM sees only the FactSheet JSON and must cite fact ids; unknown ids are rejected. The LLM narrates, it never calculates.
5. **Leakage-safe encoding** — encoding decisions live in the CleaningPlan but execute inside the sklearn ColumnTransformer so target/frequency encoders fit per CV fold; EDA runs on human-readable categories.
6. **Replayability** — every plan is JSON on disk; `--cleaning-plan/--modeling-plan` flags skip the planner and reproduce a run exactly, neutralizing LLM nondeterminism.
