"""Command-line interface: thin drivers over the pipeline stage functions."""

from __future__ import annotations

from pathlib import Path

import typer

from autopipeline import synth as synth_module
from autopipeline.logsetup import setup_logging

app = typer.Typer(help="autopipeline — automated revenue analytics pipeline")


@app.callback()
def main() -> None:
    """autopipeline — automated revenue analytics pipeline."""


@app.command()
def synth(
    output: Path = typer.Option(Path("data/demo.csv"), "-o", "--output", help="Output CSV path"),
    n: int = typer.Option(1000, "-n", "--rows", help="Number of rows (duplicates included)"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Generate the synthetic cruise-spa revenue dataset."""
    setup_logging()
    df = synth_module.generate(n_rows=n, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    typer.echo(f"Wrote {len(df)} rows x {df.shape[1]} cols to {output}")


@app.command()
def run(
    dataset: Path = typer.Argument(..., help="CSV or Parquet dataset to analyze"),
    target: str = typer.Option(None, "--target", "-t", help="Target column (else auto-detected)"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Kill switch: rule-based planners only"),
    seed: int = typer.Option(None, "--seed", help="Override the run seed"),
    artifacts_dir: Path = typer.Option(None, "--artifacts-dir", help="Artifacts root directory"),
    run_id: str = typer.Option(None, "--run-id", help="Run id (defaults to a timestamp)"),
    business_context: str = typer.Option(
        None, "--context", help="Business context blurb passed to the LLM planners"
    ),
    theme: str = typer.Option(
        None,
        "--theme",
        help="Report theme (classic|forest|ember). Default: adaptive — the LLM "
        "picks one suited to the business, else keyword rules",
    ),
    cleaning_plan: Path = typer.Option(
        None, "--cleaning-plan", help="Replay: saved cleaning_plan.json (skips the planner)"
    ),
    modeling_plan: Path = typer.Option(
        None, "--modeling-plan", help="Replay: saved modeling_plan.json (skips the planner)"
    ),
) -> None:
    """Run the full pipeline: profile -> plan -> clean -> EDA -> model -> insights -> report."""
    from autopipeline.config import AppConfig
    from autopipeline.pipeline import run_pipeline

    setup_logging()
    config = AppConfig()
    if no_llm:
        config.llm.enabled = False
    if target:
        config.run.target_column = target
    if seed is not None:
        config.run.seed = seed
    if artifacts_dir is not None:
        config.run.artifacts_dir = artifacts_dir
    if business_context:
        config.run.business_context = business_context
    if theme:
        from autopipeline.reporting.themes import THEME_NAMES

        if theme not in THEME_NAMES:
            typer.echo(f"Unknown theme '{theme}'. Available: {', '.join(THEME_NAMES)}")
            raise typer.Exit(2)
        config.run.theme = theme

    ctx = run_pipeline(
        dataset,
        config=config,
        run_id=run_id,
        cleaning_plan_path=cleaning_plan,
        modeling_plan_path=modeling_plan,
    )
    typer.echo(f"Run {ctx.run_id} complete.")
    typer.echo(f"Report: {ctx.report_path}")
    typer.echo(f"Artifacts: {ctx.run_dir}")


@app.command("llm-check")
def llm_check() -> None:
    """Verify the LLM configuration: resolve the key from .env and make one tiny call."""
    from autopipeline.agent.client import LLMClient, LLMError
    from autopipeline.config import AppConfig

    setup_logging()
    llm = AppConfig().llm
    typer.echo(f"provider : {llm.provider}")
    typer.echo(f"base_url : {llm.resolved_base_url()}")
    typer.echo(f"model    : {llm.model}")
    typer.echo(f"fallback : {llm.fallback_model or '(none)'}")
    typer.echo(f"enabled  : {llm.enabled}")

    if not llm.enabled:
        typer.echo("LLM is disabled (AUTOPIPELINE_LLM__ENABLED=false) — runs will use "
                   "the rule-based fallback.")
        raise typer.Exit(1)
    key = llm.resolve_api_key()
    if not key:
        typer.echo("No API key found. Put OPENROUTER_API_KEY=... (or GROQ_API_KEY, or "
                   "AUTOPIPELINE_LLM__API_KEY) in .env next to where you run this.")
        raise typer.Exit(1)
    typer.echo(f"api key  : ...{key[-4:]}")

    client = LLMClient(llm)
    try:
        reply = client.complete(
            "You are a connectivity check.", "Reply with the single word: ready"
        )
    except (LLMError, ValueError) as exc:
        typer.echo(f"FAILED: {exc}")
        raise typer.Exit(1) from exc
    typer.echo(f"reply    : {reply.strip()[:80]}")
    if llm.fallback_model:
        try:
            client.complete(
                "You are a connectivity check.",
                "Reply with the single word: ready",
                model=llm.fallback_model,
            )
            typer.echo(f"fallback : OK ({llm.fallback_model})")
        except LLMError as exc:
            typer.echo(f"fallback : FAILED ({exc}) — runs will still work via the primary")
    typer.echo("LLM connection OK — runs will use the LLM planners.")


@app.command()
def report(
    run_dir: Path = typer.Argument(..., help="A saved run directory (artifacts/<run_id>)"),
) -> None:
    """Re-render report.html for a previously saved run."""
    from autopipeline.context import PipelineContext
    from autopipeline.pipeline import stage_report

    setup_logging()
    ctx = PipelineContext.load(run_dir)
    ctx = stage_report(ctx)
    typer.echo(f"Report: {ctx.report_path}")


if __name__ == "__main__":
    app()
