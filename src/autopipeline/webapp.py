"""Streamlit web app (Phase 2 / D7): upload a CSV or Parquet, configure, run
the pipeline, and view the two-tab dashboard rendered natively with Streamlit
widgets — over the SAME ``PipelineContext`` the CLI produces (see the
``pipeline.py`` docstring: CLI, notebooks and this app are all thin drivers).

Design choices that keep parity with ``report.html`` and avoid a second source
of truth:
  * KPI tiles come from ``_kpi_tiles`` (which falls back to the rule-based
    selection when the LLM business brief is absent) — values are always the
    pipeline-computed facts, never model output.
  * Charts come from the same ``charts.py`` builders the HTML report uses,
    selected by the same ``_*_chart_builders`` helpers, rendered into
    ``st.plotly_chart`` instead of an HTML fragment.

Single-user, no auth (PRD NG6). Works fully offline: uncheck "Use LLM" (or run
with no API key) and the deterministic fallbacks produce the identical
artifacts — the same guarantee as ``make demo``.
"""

from __future__ import annotations

import io
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from autopipeline.config import AppConfig
from autopipeline.context import PipelineContext
from autopipeline.pipeline import run_pipeline
from autopipeline.reporting.html_report import (
    _business_chart_builders,
    _dataset_tags,
    _eda_chart_builders,
    _kpi_tiles,
    _model_chart_builders,
)
from autopipeline.reporting.themes import THEMES, theme_colors

PAGE_TITLE = "revenue-autopipeline"
PAGE_ICON = "📊"
# Streamlit Community Cloud gives ~1 GB RAM, and single-threaded RF keeps runs
# to a couple of minutes only at moderate sizes — so cap hosted runs by default
# (local/CLI are uncapped; the sidebar toggle can disable it).
SAMPLE_CAP_DEFAULT = 10_000
CHART_MODE = "light"  # charts render for a light surface; see .streamlit/config.toml


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def _bridge_cloud_secrets() -> None:
    """On Streamlit Cloud there is no ``.env``; mirror provider keys from
    ``st.secrets`` into the environment so ``AppConfig`` adopts them. Silent
    when no secrets file exists — offline mode still works."""
    for key in ("OPENROUTER_API_KEY", "GROQ_API_KEY"):
        if key in os.environ:
            continue
        try:
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
        except Exception:
            pass


def _save_upload(uploaded: Any) -> Path:
    """Persist the uploaded file to a temp path, preserving its suffix so
    ``load_dataset`` dispatches on extension (.csv / .parquet)."""
    dest_dir = Path(tempfile.gettempdir()) / "autopipeline_uploads"
    dest_dir.mkdir(exist_ok=True)
    dest = dest_dir / uploaded.name
    dest.write_bytes(uploaded.getbuffer())
    return dest


def _peek_columns(path: Path) -> list[str]:
    """Cheap header read to populate the target dropdown before a run."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return list(pq.ParquetFile(path).schema.names)
    return list(pd.read_csv(path, nrows=0).columns)


def _row_count(path: Path) -> int:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    with path.open("rb") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def _maybe_sample(path: Path, cap: int, seed: int) -> tuple[Path, int, bool]:
    """Down-sample to ``cap`` rows if the file is larger, writing a sibling
    CSV. Returns (path_to_use, original_rows, was_sampled)."""
    n = _row_count(path)
    if n <= cap:
        return path, n, False
    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    df = df.sample(n=cap, random_state=seed).reset_index(drop=True)
    sampled = path.with_name(f"{path.stem}_sampled{cap}.csv")
    df.to_csv(sampled, index=False)
    return sampled, n, True


def _build_config(
    *, target: str | None, theme: str, use_llm: bool, business_context: str, seed: int
) -> AppConfig:
    """Start from ``AppConfig()`` (so ``.env`` / env-configured provider and
    model still apply) and override only the UI-driven fields."""
    _bridge_cloud_secrets()
    cfg = AppConfig()
    cfg.llm.enabled = use_llm
    cfg.run.target_column = target or None
    cfg.run.theme = theme if theme in THEMES else None  # "adaptive" -> None
    cfg.run.business_context = business_context.strip() or None
    cfg.run.seed = int(seed)
    return cfg


def _extract(ctx: PipelineContext) -> dict[str, Any]:
    """Pull the lightweight objects the tabs render from — deliberately NOT
    the fitted estimator or raw frame, to keep session memory small."""
    br = ctx.business_report
    target = ctx.config.run.target_column or (
        ctx.cleaning_plan.target_column if ctx.cleaning_plan else ""
    )
    return {
        "run_id": ctx.run_id,
        "business_report": br,
        "insights": ctx.insights,
        "fact_sheet": ctx.fact_sheet,
        "profile": ctx.profile,
        "eda": ctx.eda,
        "model_results": ctx.model_results,
        "cleaning_log": ctx.cleaning_log,
        "clean_df": ctx.clean_df,
        "predictions": ctx.predictions,
        "provenances": {
            "cleaning plan": ctx.cleaning_provenance,
            "modeling plan": ctx.modeling_provenance,
            "insights": ctx.insights_provenance,
            "business report": ctx.business_provenance,
        },
        "target_column": target,
        "theme": (br.theme if br is not None else (ctx.config.run.theme or "classic")),
        "run_dir": ctx.run_dir,
        "report_path": ctx.report_path,
    }


# ---------------------------------------------------------------------------
# Rendering — Business Insights tab
# ---------------------------------------------------------------------------


def _render_tiles(tiles: list[dict[str, Any]]) -> None:
    if not tiles:
        return
    # Titles are already kept short (see html_report `_concise_label`); allow the
    # rare boundary case to wrap onto a second line rather than get an ellipsis.
    st.markdown(
        "<style>"
        "[data-testid='stMetricLabel'], [data-testid='stMetricLabel'] * {"
        " white-space: normal !important; overflow: visible !important;"
        " text-overflow: clip !important; line-height: 1.25; }"
        "</style>",
        unsafe_allow_html=True,
    )
    for col, tile in zip(st.columns(len(tiles)), tiles):
        arrow = {"up": " ▲", "down": " ▼"}.get(tile.get("direction") or "", "")
        # The tile shows a short title; the tooltip carries the full KPI name.
        full = tile.get("full_label") or tile["label"]
        col.metric(
            f'{tile["icon"]} {tile["label"]}',
            f'{tile["value"]}{arrow}',
            help=full if full != tile["label"] else None,
        )


def _render_business_tab(data: dict[str, Any]) -> None:
    br = data["business_report"]
    palette = data["palette"]

    st.subheader(br.headline if br is not None else "Business insights")

    _render_tiles(_kpi_tiles(br, data["fact_sheet"]))

    if br is None:
        # Degenerate frame (no business facts): KPIs + charts only, never the
        # technical insights narrative.
        st.caption("Business brief unavailable for this dataset — showing KPIs and charts.")
    else:
        if br.executive_summary:
            st.markdown("#### Executive summary")
            st.write(br.executive_summary)
        if br.findings:
            st.markdown("#### Business findings")
            for finding in br.findings:
                st.markdown(f"**{finding.title}**")
                st.write(finding.body)
        if br.recommendations:
            st.markdown("#### Recommendations")
            for rec in br.recommendations:
                st.markdown(f"- {rec}")

    for build, _wide in _business_chart_builders(data["eda"], data["target_column"]):
        st.plotly_chart(build(palette), use_container_width=True)


# ---------------------------------------------------------------------------
# Rendering — Pipeline Report tab
# ---------------------------------------------------------------------------


def _render_provenance(provenances: dict[str, Any]) -> None:
    chips = []
    for label, prov in provenances.items():
        if prov is None:
            continue
        bits = prov.source
        if prov.llm_model_id:
            bits += f" · {prov.llm_model_id}"
        if prov.attempts:
            bits += f" · {prov.attempts} attempt(s)"
        if prov.fallback_reason:
            bits += f" · {prov.fallback_reason}"
        chips.append(f"**{label}**: {bits}")
    if chips:
        st.caption("  |  ".join(chips))


def _leaderboard_frame(results: Any) -> pd.DataFrame:
    rows = []
    for s in results.scores:
        cv = s.cv_metrics
        rows.append(
            {
                "model": s.model.value + (" ★" if s.model == results.best_model else ""),
                "CV R²": f'{cv.get("r2_mean", float("nan")):.4f} ± {cv.get("r2_std", 0.0):.4f}',
                "CV RMSE": f'{cv.get("rmse_mean", float("nan")):.2f}',
                "CV MAE": f'{cv.get("mae_mean", float("nan")):.2f}',
                "fit (s)": f"{(s.fit_seconds or 0.0):.2f}",
            }
        )
    return pd.DataFrame(rows)


def _render_pipeline_tab(data: dict[str, Any]) -> None:
    results = data["model_results"]
    cleaning_log = data["cleaning_log"]
    palette = data["palette"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows ingested", f"{cleaning_log.rows_before:,}")
    c2.metric("Rows after cleaning", f"{cleaning_log.rows_after:,}")
    c3.metric("Columns", f"{data['profile'].n_columns if data['profile'] else 0}")
    if results is not None:
        c4.metric(
            f"Holdout R² ({results.best_model.value})",
            f'{results.holdout_metrics.get("r2", float("nan")):.3f}',
        )

    st.markdown("#### Provenance")
    _render_provenance(data["provenances"])

    insights = data["insights"]
    if insights is not None and (insights.executive_summary or insights.model_summary):
        st.markdown("#### Analyst summary")
        if insights.executive_summary:
            st.write(insights.executive_summary)
        if insights.model_summary:
            st.write(insights.model_summary)

    if insights is not None and insights.insights:
        st.markdown("#### Detailed insights")
        for ins in insights.insights:
            st.markdown(f"**{ins.title}**  ·  _{ins.kind}_")
            st.write(ins.body)

    st.markdown("#### Data quality & cleaning log")
    st.write(f"{cleaning_log.rows_before:,} rows in → {cleaning_log.rows_after:,} rows out.")
    if insights is not None and insights.data_quality_notes:
        for note in insights.data_quality_notes:
            st.markdown(f"- {note}")
    if cleaning_log.actions:
        actions = pd.DataFrame([a.model_dump() for a in cleaning_log.actions])
        st.dataframe(actions, use_container_width=True, hide_index=True)

    st.markdown("#### Exploratory analysis")
    eda_builders = _eda_chart_builders(data["eda"], data["target_column"], data["clean_df"])
    if eda_builders:
        for build, _wide in eda_builders:
            st.plotly_chart(build(palette), use_container_width=True)
    else:
        st.caption("No EDA charts available for this dataset.")

    st.markdown("#### Model comparison")
    if results is not None:
        st.dataframe(_leaderboard_frame(results), use_container_width=True, hide_index=True)
        hm = results.holdout_metrics
        st.caption(
            f'Holdout ({results.test_size:.0%} of rows): R² {hm.get("r2", float("nan")):.4f}, '
            f'RMSE {hm.get("rmse", float("nan")):.2f}, MAE {hm.get("mae", float("nan")):.2f} · '
            f"{results.n_features_used} encoded features · {results.cv_folds}-fold CV."
        )
        for build, _wide in _model_chart_builders(
            results, data["predictions"], data["target_column"]
        ):
            st.plotly_chart(build(palette), use_container_width=True)
    else:
        st.info("No model results (modeling stage was skipped).")


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def _artifacts_zip(run_dir: Path) -> bytes:
    """Zip the run's artifacts, skipping the multi-hundred-MB fitted model."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.rglob("*")):
            if p.is_file() and p.name != "best_model.joblib":
                z.write(p, p.relative_to(run_dir))
    return buf.getvalue()


def _render_downloads(data: dict[str, Any]) -> None:
    run_dir: Path = data["run_dir"]
    report_path = data["report_path"]
    st.markdown("#### Downloads")
    cols = st.columns(4)
    if report_path and Path(report_path).exists():
        cols[0].download_button(
            "report.html", Path(report_path).read_bytes(), "report.html", "text/html"
        )
    mr = run_dir / "model_results.json"
    if mr.exists():
        cols[1].download_button(
            "model_results.json", mr.read_bytes(), "model_results.json", "application/json"
        )
    cp = run_dir / "clean.parquet"
    if cp.exists():
        cols[2].download_button("clean.parquet", cp.read_bytes(), "clean.parquet")
    cols[3].download_button(
        "artifacts.zip", _artifacts_zip(run_dir), f"{run_dir.name}.zip", "application/zip"
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def _sidebar() -> dict[str, Any]:
    """Render the sidebar controls; return the current selections and, if a
    file is uploaded, its saved path and columns."""
    st.header("1 · Upload")
    uploaded = st.file_uploader("CSV or Parquet", type=["csv", "parquet"])

    saved_path: Path | None = None
    columns: list[str] = []
    if uploaded is not None:
        saved_path = _save_upload(uploaded)
        try:
            columns = _peek_columns(saved_path)
        except Exception as exc:
            st.error(f"Could not read columns: {exc}")

    st.header("2 · Configure")
    target_choice = st.selectbox("Target column", ["(auto-detect)", *columns])
    theme = st.selectbox("Report theme", ["adaptive", "classic", "forest", "ember"])
    use_llm = st.checkbox("Use LLM", value=True, help="Uncheck for offline, rule-based only.")
    business_context = st.text_area("Business context (optional)", "")
    seed = st.number_input("Seed", value=42, step=1)
    sample_on = st.checkbox(
        f"Sample large files to {SAMPLE_CAP_DEFAULT:,} rows", value=True,
        help="Keeps hosted runs within memory. Turn off to use the full file.",
    )
    st.caption(
        "Privacy: with LLM on, column names and aggregates (and sample rows only if "
        "enabled in config) are sent to the provider. Uncheck **Use LLM** to keep everything local."
    )
    run_clicked = st.button("Run pipeline", type="primary", disabled=uploaded is None)

    return {
        "saved_path": saved_path,
        "target": None if target_choice == "(auto-detect)" else target_choice,
        "theme": theme,
        "use_llm": use_llm,
        "business_context": business_context,
        "seed": int(seed),
        "sample_on": sample_on,
        "run_clicked": run_clicked,
    }


def _run(opts: dict[str, Any]) -> None:
    path = opts["saved_path"]
    if opts["sample_on"]:
        path, orig_n, sampled = _maybe_sample(path, SAMPLE_CAP_DEFAULT, opts["seed"])
        if sampled:
            st.info(f"Sampled {SAMPLE_CAP_DEFAULT:,} of {orig_n:,} rows to stay within memory.")

    cfg = _build_config(
        target=opts["target"],
        theme=opts["theme"],
        use_llm=opts["use_llm"],
        business_context=opts["business_context"],
        seed=opts["seed"],
    )
    progress = st.progress(0.0, text="Starting…")

    def _cb(name: str, index: int, total: int) -> None:
        progress.progress(min(index / total, 1.0), text=f"{name.replace('_', ' ')} ({min(index + 1, total)}/{total})")

    try:
        with st.spinner("Running pipeline…"):
            ctx = run_pipeline(path, config=cfg, on_stage=_cb)
        progress.progress(1.0, text="Done")
        st.session_state["result"] = _extract(ctx)
        st.success(f"Run {ctx.run_id} complete.")
    except Exception as exc:  # surface, never crash the app
        progress.empty()
        st.error(f"Pipeline failed: {exc}")
        st.exception(exc)


def main() -> None:
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")
    st.title(f"{PAGE_ICON} revenue-autopipeline")
    st.caption(
        "Upload a revenue/business dataset → profile, clean, model, and get a "
        "management-ready dashboard. Same pipeline as the CLI."
    )

    with st.sidebar:
        opts = _sidebar()

    if opts["run_clicked"] and opts["saved_path"] is not None:
        _run(opts)

    data = st.session_state.get("result")
    if data is None:
        st.info("⬅ Upload a dataset and click **Run pipeline** to begin.")
        return

    data = {**data, "palette": theme_colors(data["theme"], CHART_MODE)}
    tags = _dataset_tags(data["profile"], data["cleaning_log"], data["eda"])
    st.caption(" · ".join([f"Run **{data['run_id']}**", f"target **{data['target_column']}**", *tags]))

    tab_business, tab_pipeline = st.tabs(["💼 Business Insights", "🔬 Pipeline Report"])
    with tab_business:
        _render_business_tab(data)
    with tab_pipeline:
        _render_pipeline_tab(data)
        _render_downloads(data)


if __name__ == "__main__":
    main()
