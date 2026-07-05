"""Offline end-to-end tests: full pipeline, artifact layout, determinism, replay, CLI."""

import json

import pytest
from typer.testing import CliRunner

from autopipeline.cli import app
from autopipeline.config import AppConfig
from autopipeline.context import PipelineContext
from autopipeline.pipeline import run_pipeline, stage_report
from autopipeline.schemas import ModelResults
from autopipeline.synth import TARGET_COLUMN, generate

N_ROWS = 400

EXPECTED_ARTIFACTS = [
    "profile.json",
    "cleaning_plan.json",
    "cleaning_provenance.json",
    "clean.parquet",
    "cleaning_log.json",
    "eda.json",
    "fact_sheet.json",
    "modeling_plan.json",
    "modeling_provenance.json",
    "model_results.json",
    "best_model.joblib",
    "insights.json",
    "business_provenance.json",
    "report.html",
    "manifest.json",
]


def offline_config(tmp_path, seed: int = 42) -> AppConfig:
    config = AppConfig()
    config.llm.enabled = False
    config.run.seed = seed
    config.run.artifacts_dir = tmp_path / "artifacts"
    config.run.target_column = TARGET_COLUMN
    return config


@pytest.fixture(scope="module")
def dataset_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "demo.csv"
    generate(n_rows=N_ROWS, seed=42).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def first_run(tmp_path_factory, dataset_path) -> PipelineContext:
    tmp = tmp_path_factory.mktemp("run-a")
    return run_pipeline(dataset_path, config=offline_config(tmp), run_id="e2e-a")


def metrics_dump(results: ModelResults) -> dict:
    return results.model_dump(exclude={"scores": {"__all__": {"fit_seconds"}}})


class TestFullRun:
    def test_all_artifacts_exist(self, first_run):
        for name in EXPECTED_ARTIFACTS:
            assert (first_run.run_dir / name).exists(), f"missing artifact: {name}"

    def test_report_content(self, first_run):
        html = first_run.report_path.read_text()
        assert TARGET_COLUMN in html
        assert "rule-based fallback" in html  # offline run shows fallback provenance

    def test_report_business_tab_offline(self, first_run):
        html = first_run.report_path.read_text()
        assert 'id="panel-business" class="panel active"' in html
        assert "Business findings" in html  # the offline template brief now populates the tab
        assert "Detailed insights" in html  # technical narrative lives on the pipeline tab
        assert "Total revenue" in html  # rule-selected KPI tiles still render

    def test_theme_resolved_by_rules_offline(self, first_run):
        # No --theme flag, no LLM report offline -> keyword rules. The synth
        # data's own column names carry the signal: "retail_revenue" -> ember.
        html = first_run.report_path.read_text()
        assert "keyword rules" in html
        assert "--accent: #eb6834" in html
        assert 'id="mode-toggle"' in html

    def test_provenances_offline(self, first_run):
        assert first_run.cleaning_provenance.source == "fallback"
        assert first_run.cleaning_provenance.fallback_reason == "llm_disabled"
        assert first_run.modeling_provenance.source == "fallback"
        assert first_run.insights_provenance.source == "fallback"
        assert first_run.business_provenance.source == "fallback"
        assert first_run.business_provenance.fallback_reason == "llm_disabled"

    def test_business_report_from_template_offline(self, first_run):
        # The offline template brief now populates the business tab and is saved.
        assert first_run.business_report is not None
        assert first_run.business_provenance.source == "fallback"
        assert (first_run.run_dir / "business_report.json").exists()

    def test_fact_sheet_includes_model_facts(self, first_run):
        assert "model_best" in first_run.fact_sheet.ids()
        assert "dq_rows" in first_run.fact_sheet.ids()

    def test_fact_sheet_includes_business_facts(self, first_run):
        ids = first_run.fact_sheet.ids()
        assert {"biz_total_revenue", "biz_transactions", "biz_avg_transaction"} <= ids
        assert first_run.eda.business is not None
        assert first_run.eda.business.monthly_revenue  # synth data has dates

    def test_manifest(self, first_run):
        manifest = json.loads((first_run.run_dir / "manifest.json").read_text())
        assert manifest["run_id"] == "e2e-a"
        assert manifest["target_column"] == TARGET_COLUMN
        assert set(manifest["timings_seconds"]) == {
            "ingest", "profile", "plan_cleaning", "clean", "eda",
            "plan_modeling", "model", "insights", "business", "report",
        }
        assert manifest["provenance"]["cleaning_plan"]["source"] == "fallback"
        assert manifest["provenance"]["business_report"]["source"] == "fallback"
        assert manifest["config"]["llm"]["api_key"] in (None, "***")  # never leaked

    def test_holdout_quality(self, first_run):
        assert first_run.model_results.holdout_metrics["r2"] > 0.6


class TestDeterminism:
    def test_same_seed_identical_metrics(self, tmp_path, dataset_path, first_run):
        again = run_pipeline(
            dataset_path, config=offline_config(tmp_path), run_id="e2e-b"
        )
        assert metrics_dump(again.model_results) == metrics_dump(first_run.model_results)
        assert again.cleaning_log.model_dump() == first_run.cleaning_log.model_dump()
        assert again.eda.model_dump() == first_run.eda.model_dump()

    def test_replay_from_saved_plans(self, tmp_path, dataset_path, first_run):
        replayed = run_pipeline(
            dataset_path,
            config=offline_config(tmp_path),
            run_id="e2e-replay",
            cleaning_plan_path=first_run.run_dir / "cleaning_plan.json",
            modeling_plan_path=first_run.run_dir / "modeling_plan.json",
        )
        assert replayed.cleaning_provenance.source == "replay"
        assert replayed.modeling_provenance.source == "replay"
        assert metrics_dump(replayed.model_results) == metrics_dump(
            first_run.model_results
        )


class TestContextRoundTrip:
    def test_load_and_rereport(self, first_run):
        loaded = PipelineContext.load(first_run.run_dir, config=first_run.config)
        assert loaded.cleaning_plan.target_column == TARGET_COLUMN
        assert loaded.clean_df.shape == first_run.clean_df.shape
        assert loaded.model_results.best_model == first_run.model_results.best_model
        assert loaded.best_pipeline is not None
        # re-render the report from disk alone (predictions are transient)
        (first_run.run_dir / "report.html").unlink()
        loaded = stage_report(loaded)
        assert loaded.report_path.exists()

    def test_load_missing_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PipelineContext.load(tmp_path / "nope")

    def test_rerender_keeps_context_dependent_theme(self, tmp_path, dataset_path):
        # A run whose theme came from keyword rules on --context must re-render
        # with the SAME theme when loaded fresh (context restored from manifest).
        config = offline_config(tmp_path)
        config.run.business_context = "organic grocery cooperative"
        ctx = run_pipeline(dataset_path, config=config, run_id="ctx-restore")
        html = ctx.report_path.read_text()
        assert "--accent: #1baf7a" in html  # forest via "grocer"/"organic"
        loaded = PipelineContext.load(ctx.run_dir)
        assert loaded.config.run.business_context == "organic grocery cooperative"
        (ctx.run_dir / "report.html").unlink()
        loaded = stage_report(loaded)
        assert "--accent: #1baf7a" in loaded.report_path.read_text()


class TestCLI:
    def test_synth_and_run(self, tmp_path, dataset_path):
        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "run",
                str(dataset_path),
                "--no-llm",
                "--target", TARGET_COLUMN,
                "--artifacts-dir", str(tmp_path / "artifacts"),
                "--run-id", "cli-run",
            ],
        )
        assert result.exit_code == 0, result.output
        report = tmp_path / "artifacts" / "cli-run" / "report.html"
        assert report.exists()
        assert "Report:" in result.output

    def test_report_command(self, tmp_path, first_run):
        runner = CliRunner()
        result = runner.invoke(app, ["report", str(first_run.run_dir)])
        assert result.exit_code == 0, result.output

    def test_theme_flag_overrides(self, tmp_path, dataset_path):
        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "run", str(dataset_path), "--no-llm",
                "--target", TARGET_COLUMN,
                "--artifacts-dir", str(tmp_path / "artifacts"),
                "--run-id", "themed-run",
                "--theme", "ember",
            ],
        )
        assert result.exit_code == 0, result.output
        html = (tmp_path / "artifacts" / "themed-run" / "report.html").read_text()
        assert "--accent: #eb6834" in html  # ember light series
        assert "set by flag" in html

    def test_unknown_theme_flag_rejected(self, tmp_path, dataset_path):
        result = CliRunner().invoke(
            app, ["run", str(dataset_path), "--no-llm", "--theme", "neon"]
        )
        assert result.exit_code == 2
        assert "Unknown theme" in result.output
