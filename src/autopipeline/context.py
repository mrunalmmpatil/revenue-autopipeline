"""PipelineContext: the artifact bus every stage reads from and writes to.

``save()`` persists whatever is populated to ``artifacts/<run_id>/`` after
every stage, so any run is inspectable mid-flight and resumable; ``load()``
rebuilds a context from disk for replay, notebooks, or re-reporting. The
manifest records provenance, timings, and a redacted config for every run
(NFR-6).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from autopipeline.config import AppConfig
from autopipeline.schemas import (
    BusinessReport,
    CleaningLog,
    CleaningPlan,
    DataProfile,
    EDAResult,
    FactSheet,
    InsightsReport,
    ModelingPlan,
    ModelResults,
    PlanProvenance,
)

logger = logging.getLogger(__name__)

ARTIFACT_FILES = {
    "profile": "profile.json",
    "cleaning_plan": "cleaning_plan.json",
    "cleaning_provenance": "cleaning_provenance.json",
    "cleaning_log": "cleaning_log.json",
    "eda": "eda.json",
    "fact_sheet": "fact_sheet.json",
    "modeling_plan": "modeling_plan.json",
    "modeling_provenance": "modeling_provenance.json",
    "model_results": "model_results.json",
    "insights": "insights.json",
    "insights_provenance": "insights_provenance.json",
    "business_report": "business_report.json",
    "business_provenance": "business_provenance.json",
}
ARTIFACT_TYPES = {
    "profile": DataProfile,
    "cleaning_plan": CleaningPlan,
    "cleaning_provenance": PlanProvenance,
    "cleaning_log": CleaningLog,
    "eda": EDAResult,
    "fact_sheet": FactSheet,
    "modeling_plan": ModelingPlan,
    "modeling_provenance": PlanProvenance,
    "model_results": ModelResults,
    "insights": InsightsReport,
    "insights_provenance": PlanProvenance,
    "business_report": BusinessReport,
    "business_provenance": PlanProvenance,
}
CLEAN_PARQUET = "clean.parquet"
MODEL_JOBLIB = "best_model.joblib"
REPORT_HTML = "report.html"
MANIFEST_JSON = "manifest.json"


@dataclass
class PipelineContext:
    config: AppConfig
    run_id: str
    run_dir: Path
    dataset_path: Path | None = None

    df: pd.DataFrame | None = None
    profile: DataProfile | None = None
    cleaning_plan: CleaningPlan | None = None
    cleaning_provenance: PlanProvenance | None = None
    clean_df: pd.DataFrame | None = None
    cleaning_log: CleaningLog | None = None
    eda: EDAResult | None = None
    fact_sheet: FactSheet | None = None
    modeling_plan: ModelingPlan | None = None
    modeling_provenance: PlanProvenance | None = None
    model_results: ModelResults | None = None
    best_pipeline: Any = None
    predictions: tuple | None = None  # (y_true, y_pred) holdout — transient
    insights: InsightsReport | None = None
    insights_provenance: PlanProvenance | None = None
    business_report: BusinessReport | None = None  # absent when the LLM ladder fails
    business_provenance: PlanProvenance | None = None
    report_path: Path | None = None

    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    timings: dict[str, float] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        config: AppConfig | None = None,
        dataset_path: Path | str | None = None,
        run_id: str | None = None,
    ) -> PipelineContext:
        config = config or AppConfig()
        run_id = run_id or time.strftime("run-%Y%m%d-%H%M%S")
        run_dir = Path(config.run.artifacts_dir) / run_id
        return cls(
            config=config,
            run_id=run_id,
            run_dir=run_dir,
            dataset_path=Path(dataset_path) if dataset_path else None,
        )

    @property
    def target_column(self) -> str | None:
        return self.cleaning_plan.target_column if self.cleaning_plan else None

    def _manifest(self) -> dict:
        config = self.config.model_dump(mode="json")
        config["llm"]["api_key"] = "***" if self.config.llm.api_key else None
        provenances = {
            name: prov.model_dump(mode="json")
            for name, prov in (
                ("cleaning_plan", self.cleaning_provenance),
                ("modeling_plan", self.modeling_provenance),
                ("insights", self.insights_provenance),
                ("business_report", self.business_provenance),
            )
            if prov is not None
        }
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "dataset": str(self.dataset_path) if self.dataset_path else None,
            "target_column": self.target_column,
            "config": config,
            "timings_seconds": {k: round(v, 3) for k, v in self.timings.items()},
            "provenance": provenances,
        }

    def save(self) -> Path:
        """Persist every populated artifact (idempotent overwrite)."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for attr, filename in ARTIFACT_FILES.items():
            value = getattr(self, attr)
            if value is not None:
                (self.run_dir / filename).write_text(
                    value.model_dump_json(indent=2), encoding="utf-8"
                )
        if self.clean_df is not None:
            self.clean_df.to_parquet(self.run_dir / CLEAN_PARQUET, index=False)
        if self.best_pipeline is not None:
            joblib.dump(self.best_pipeline, self.run_dir / MODEL_JOBLIB)
        (self.run_dir / MANIFEST_JSON).write_text(
            json.dumps(self._manifest(), indent=2), encoding="utf-8"
        )
        return self.run_dir

    @classmethod
    def load(cls, run_dir: Path | str, config: AppConfig | None = None) -> PipelineContext:
        """Rebuild a context from a persisted run directory."""
        run_dir = Path(run_dir)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        ctx = cls(config=config or AppConfig(), run_id=run_dir.name, run_dir=run_dir)
        for attr, filename in ARTIFACT_FILES.items():
            path = run_dir / filename
            if path.exists():
                model_type = ARTIFACT_TYPES[attr]
                setattr(ctx, attr, model_type.model_validate_json(path.read_text()))
        if (run_dir / CLEAN_PARQUET).exists():
            ctx.clean_df = pd.read_parquet(run_dir / CLEAN_PARQUET)
        if (run_dir / MODEL_JOBLIB).exists():
            ctx.best_pipeline = joblib.load(run_dir / MODEL_JOBLIB)
        if (run_dir / REPORT_HTML).exists():
            ctx.report_path = run_dir / REPORT_HTML
        manifest_path = run_dir / MANIFEST_JSON
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            ctx.created_at = manifest.get("created_at", ctx.created_at)
            ctx.timings = manifest.get("timings_seconds", {})
            if manifest.get("dataset"):
                ctx.dataset_path = Path(manifest["dataset"])
            # Restore run settings that influence re-rendering (theme keyword
            # rules read business_context), unless the caller already set them.
            run_config = (manifest.get("config") or {}).get("run") or {}
            if ctx.config.run.business_context is None:
                ctx.config.run.business_context = run_config.get("business_context")
            if ctx.config.run.theme is None:
                ctx.config.run.theme = run_config.get("theme")
        logger.info("Loaded context from %s", run_dir)
        return ctx
