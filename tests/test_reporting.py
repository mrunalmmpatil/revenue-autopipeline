"""Chart construction + report rendering + LLM-text escaping tests."""

import numpy as np
import plotly.graph_objects as go
import pytest

from autopipeline.reporting.charts import (
    PALETTE,
    box_by_dimension,
    correlation_heatmap,
    figure_html,
    group_revenue_bars,
    importance_bars,
    leaderboard_chart,
    level_color_map,
    monthly_revenue_trend,
    predicted_vs_actual,
    ramp_colors,
)
from autopipeline.reporting.themes import CATEGORICAL, theme_colors
from autopipeline.reporting.html_report import render_report, write_report
from autopipeline.schemas import (
    BusinessFinding,
    BusinessKPI,
    BusinessMetrics,
    BusinessReport,
    CleaningLog,
    ColumnProfile,
    DataProfile,
    EDAResult,
    Fact,
    FactSheet,
    Insight,
    InsightsReport,
    ModelName,
    ModelResults,
    ModelScore,
    PlanProvenance,
    TopSegmentShare,
)

TARGET = "total_spa_revenue"


@pytest.fixture(scope="module")
def eda() -> EDAResult:
    return EDAResult(
        summary_stats={TARGET: {"mean": 100.0, "std": 20.0}},
        correlations_with_target={"massage_revenue": 0.9, "passenger_count": 0.4},
        correlation_matrix={
            TARGET: {TARGET: 1.0, "massage_revenue": 0.9},
            "massage_revenue": {TARGET: 0.9, "massage_revenue": 1.0},
        },
        group_revenue={
            "region": {"Caribbean": 120.0, "Baltic": 80.0},
            "season": {"Summer": 130.0, "Winter": 90.0},
        },
        business=BusinessMetrics(
            total_revenue=1_534_520.0,
            n_transactions=960,
            avg_transaction=128.23,
            revenue_share={"region": TopSegmentShare(level="Caribbean", share=0.42)},
            monthly_revenue={
                "2024-01": 500_000.0,
                "2024-02": 510_000.0,
                "2024-03": 524_520.0,
            },
            mom_growth=0.03,
            best_month="2024-03",
            worst_month="2024-01",
        ),
    )


@pytest.fixture(scope="module")
def fact_sheet(eda) -> FactSheet:
    biz = eda.business
    return FactSheet(
        facts=[
            Fact(
                id="biz_total_revenue",
                kind="business",
                statement="Total revenue is 1,534,520.00.",
                value=biz.total_revenue,
            ),
            Fact(
                id="biz_transactions",
                kind="business",
                statement="960 transactions.",
                value=float(biz.n_transactions),
            ),
            Fact(
                id="biz_avg_transaction",
                kind="business",
                statement="Average transaction is 128.23.",
                value=biz.avg_transaction,
            ),
            Fact(
                id="biz_mom_growth",
                kind="business",
                statement="Latest month grew +3.0%.",
                value=biz.mom_growth,
            ),
            Fact(
                id="biz_share_region",
                kind="business",
                statement="Caribbean contributes 42.0% of revenue.",
                value=0.42,
            ),
            Fact(
                id="group_region_top",
                kind="group_revenue",
                statement="Caribbean has the highest mean revenue.",
                value=120.0,
            ),
            Fact(
                id="corr_massage_revenue",
                kind="correlation",
                statement="massage_revenue correlates +0.90.",
                value=0.9,
            ),
        ]
    )


@pytest.fixture(scope="module")
def business_report() -> BusinessReport:
    return BusinessReport(
        headline="Caribbean routes and massage services carry revenue.",
        executive_summary="This brief covers spa revenue across cruise routes and months.",
        kpis=[
            BusinessKPI(fact_id="biz_total_revenue", label="Total revenue"),
            BusinessKPI(fact_id="biz_transactions", label="Transactions"),
            BusinessKPI(fact_id="biz_mom_growth", label="MoM growth"),
        ],
        findings=[
            BusinessFinding(
                title="Massage drives revenue",
                body="Massage services bring in the largest share of onboard spend.",
                supporting_fact_ids=["biz_share_region"],
            ),
            BusinessFinding(
                title="Regional concentration",
                body="Caribbean contributes 42.0% of total revenue.",
                supporting_fact_ids=["biz_share_region"],
            ),
            BusinessFinding(
                title="Growth is positive",
                body="The latest month grew +3.0% over the previous one.",
                supporting_fact_ids=["biz_mom_growth"],
            ),
        ],
        recommendations=[
            "Expand Caribbean capacity in peak season.",
            "Bundle massage upsells at booking time.",
            "Monitor the monthly trend for seasonality.",
        ],
    )


@pytest.fixture(scope="module")
def results() -> ModelResults:
    return ModelResults(
        scores=[
            ModelScore(
                model=ModelName.linear_regression,
                cv_metrics={
                    "r2_mean": 0.91, "r2_std": 0.01, "rmse_mean": 10.0,
                    "rmse_std": 0.5, "mae_mean": 7.0, "mse_mean": 100.0,
                },
                fit_seconds=0.05,
            ),
            ModelScore(
                model=ModelName.random_forest,
                cv_metrics={
                    "r2_mean": 0.95, "r2_std": 0.01, "rmse_mean": 8.0,
                    "rmse_std": 0.4, "mae_mean": 5.0, "mse_mean": 64.0,
                },
                fit_seconds=1.2,
            ),
        ],
        best_model=ModelName.random_forest,
        holdout_metrics={"r2": 0.94, "rmse": 8.5, "mse": 72.25, "mae": 5.5},
        feature_importances={"massage_revenue": 0.5, "passenger_count": 0.2},
        n_features_used=30,
        test_size=0.2,
        cv_folds=5,
    )


@pytest.fixture(scope="module")
def insights() -> InsightsReport:
    return InsightsReport(
        executive_summary="Revenue averages 100; Caribbean leads regions.",
        insights=[
            Insight(
                title="Caribbean leads",
                body="Caribbean voyages out-earn Baltic ones.",
                kind="finding",
                supporting_fact_ids=["group_region_top"],
            ),
            Insight(
                title="<script>alert('xss')</script> injection attempt",
                body="Body with <b>markup</b> & entities that must be escaped.",
                kind="caveat",
            ),
            Insight(
                title="Rerun regularly",
                body="Re-run the pipeline as new data lands.",
                kind="recommendation",
            ),
        ],
        data_quality_notes=["10 duplicate rows removed."],
        model_summary="random_forest wins with holdout R² 0.94.",
    )


@pytest.fixture(scope="module")
def report_kwargs(eda, results, insights, fact_sheet, business_report):
    profile = DataProfile(
        n_rows=1000,
        n_columns=3,
        n_duplicate_rows=10,
        columns=[
            ColumnProfile(name=TARGET, dtype="float64", null_fraction=0.0, n_unique=990),
            ColumnProfile(name="region", dtype="object", null_fraction=0.0, n_unique=5),
            ColumnProfile(name="massage_revenue", dtype="float64", null_fraction=0.0, n_unique=990),
        ],
    )
    log = CleaningLog(rows_before=1000, rows_after=960)
    log.add("drop_duplicates", "Removed 10 duplicate rows.", rows_affected=10)
    log.add("outlier_remove", "30 rows outside bounds.", column=TARGET, rows_affected=30)
    return dict(
        run_id="test-run-001",
        target_column=TARGET,
        profile=profile,
        cleaning_log=log,
        eda=eda,
        insights=insights,
        provenances={
            "cleaning plan": PlanProvenance(source="fallback", fallback_reason="llm_disabled"),
            "modeling plan": PlanProvenance(source="llm", llm_model_id="fake/model", attempts=1),
            "business report": PlanProvenance(
                source="llm", llm_model_id="fake/model", attempts=1
            ),
        },
        results=results,
        predictions=(np.array([90.0, 110.0, 100.0]), np.array([92.0, 108.0, 101.0])),
        generated_at="2026-07-02 22:00",
        fact_sheet=fact_sheet,
        business_report=business_report,
    )


class TestCharts:
    def test_correlation_heatmap(self, eda):
        figure = correlation_heatmap(eda)
        assert isinstance(figure, go.Figure)
        heatmap = figure.data[0]
        assert list(heatmap.x) == ["Total Spa Revenue", "Massage Revenue"]  # humanized
        assert heatmap.zmin == -1 and heatmap.zmax == 1

    def test_group_revenue_bars_sorted(self, eda):
        figure = group_revenue_bars(eda, "region", TARGET)
        bar = figure.data[0]
        assert list(bar.x) == ["Caribbean", "Baltic"]
        assert list(bar.y) == [120.0, 80.0]

    def test_box_by_dimension(self, synth_df):
        figure = box_by_dimension(synth_df, "region", TARGET)
        assert len(figure.data) == synth_df["region"].nunique()

    def test_leaderboard_highlights_winner(self, results):
        figure = leaderboard_chart(results)
        bar = figure.data[0]
        assert "★" in bar.text[1]  # random_forest is the winner
        assert bar.marker.color[1] != bar.marker.color[0]

    def test_predicted_vs_actual_has_reference_line(self):
        figure = predicted_vs_actual(np.array([1.0, 2.0]), np.array([1.1, 1.9]))
        assert len(figure.data) == 2  # diagonal + scatter

    def test_importance_bars(self, results):
        figure = importance_bars(results)
        assert set(figure.data[0].y) == {"Massage Revenue", "Passenger Count"}  # humanized

    def test_figure_html_fragment(self, eda):
        html = figure_html(correlation_heatmap(eda))
        assert "<html" not in html  # fragment, not a document
        with_js = figure_html(correlation_heatmap(eda), include_js=True)
        assert len(with_js) > len(html)  # runtime inlined

    def test_monthly_revenue_trend(self, eda):
        figure = monthly_revenue_trend(eda, TARGET)
        line = figure.data[0]
        assert list(line.x) == ["2024-01", "2024-02", "2024-03"]
        assert list(line.y) == [500_000.0, 510_000.0, 524_520.0]


class TestDataDrivenColors:
    def test_nominal_levels_get_distinct_categorical_hues(self, eda):
        bar = group_revenue_bars(eda, "region", TARGET).data[0]
        colors = list(bar.marker.color)
        assert colors == CATEGORICAL["light"][:2]  # slot order, never cycled
        assert len(set(colors)) == len(colors)

    def test_level_color_consistent_between_bars_and_box(self, eda, synth_df):
        levels = list(eda.group_revenue["region"])
        mapping = level_color_map(levels, PALETTE)
        bar = group_revenue_bars(eda, "region", TARGET).data[0]
        assert list(bar.marker.color) == [mapping[level] for level in levels]
        box = box_by_dimension(synth_df, "region", TARGET, level_colors=mapping)
        for trace in box.data:
            if trace.name in mapping:
                assert trace.marker.color == mapping[trace.name]

    def test_many_levels_fall_back_to_shading_ramp(self):
        levels = [f"level_{i}" for i in range(10)]
        mapping = level_color_map(levels, PALETTE)
        assert len(set(mapping.values())) == 10
        assert not set(mapping.values()) & set(CATEGORICAL["light"])

    def test_model_colors_follow_identity_not_rank(self, results):
        light = leaderboard_chart(results).data[0]
        assert list(light.marker.color) == [
            CATEGORICAL["light"][0],  # linear_regression = slot 1
            CATEGORICAL["light"][2],  # random_forest = slot 3
        ]
        dark = leaderboard_chart(results, palette=theme_colors("classic", "dark"))
        assert list(dark.data[0].marker.color) == [
            CATEGORICAL["dark"][0],
            CATEGORICAL["dark"][2],
        ]

    def test_importances_use_monotone_shading(self, results):
        bar = importance_bars(results).data[0]
        shades = list(bar.marker.color)
        assert len(set(shades)) == len(shades)
        # plotted bottom-to-top: last item (most important) is darkest
        from tests.test_themes import _luminance

        lums = [_luminance(c) for c in shades]
        assert lums == sorted(lums, reverse=True)  # light -> dark

    def test_ramp_is_theme_hued(self):
        forest = ramp_colors(3, theme_colors("forest", "light"))
        classic = ramp_colors(3, theme_colors("classic", "light"))
        assert forest != classic

    def test_single_series_charts_keep_theme_series(self, eda):
        trend = monthly_revenue_trend(eda, TARGET, palette=theme_colors("forest", "light"))
        assert trend.data[0].line.color == theme_colors("forest", "light")["series"]


@pytest.fixture(scope="module")
def html(report_kwargs) -> str:
    return render_report(**report_kwargs)


class TestRenderReport:
    def test_self_contained_document(self, html):
        assert html.startswith("<!DOCTYPE html>")
        assert "plotly" in html.lower()  # runtime inlined
        assert '<script src="http' not in html  # no external script tags
        assert '<link rel="stylesheet" href="http' not in html

    def test_sections_present(self, html):
        assert "test-run-001" in html
        assert "Revenue averages 100" in html
        assert "Removed 10 duplicate rows." in html
        assert "random_forest" in html
        assert "rule-based fallback — llm_disabled" in html
        assert "fake/model" in html

    def test_llm_text_is_escaped(self, html):
        assert "<script>alert('xss')</script>" not in html
        assert "&lt;script&gt;" in html
        assert "<b>markup</b>" not in html

    def test_fact_citations_listed(self, html):
        assert "group_region_top" in html

    def test_write_report(self, tmp_path, report_kwargs):
        path = write_report(tmp_path / "out" / "report.html", **report_kwargs)
        assert path.exists()
        assert path.stat().st_size > 1_000_000  # plotly runtime inlined

    def test_report_without_model_results(self, report_kwargs):
        kwargs = dict(report_kwargs, results=None, predictions=None)
        html = render_report(**kwargs)
        assert "Model comparison" not in html
        assert "Executive summary" in html


class TestTwoTabLayout:
    def test_both_tabs_present(self, html):
        assert 'data-tab="business"' in html
        assert 'data-tab="pipeline"' in html
        assert 'id="panel-business"' in html
        assert 'id="panel-pipeline"' in html

    def test_business_panel_first_and_active(self, html):
        assert html.index('id="panel-business"') < html.index('id="panel-pipeline"')
        assert 'id="panel-business" class="panel active"' in html
        assert 'id="panel-pipeline" class="panel"' in html

    def test_llm_kpi_tiles_show_fact_values(self, html):
        assert "Total revenue" in html
        assert "1.53M" in html  # 1,534,520 compact-formatted from the fact
        assert "MoM growth" in html
        assert "+3.0%" in html

    def test_headline_findings_and_recommendations(self, html):
        assert "Caribbean routes and massage services carry revenue." in html
        assert "Business findings" in html
        assert "Massage drives revenue" in html  # a finding title (no fact ids shown)
        assert "Bundle massage upsells at booking time." in html

    def test_detailed_insights_on_pipeline_tab(self, html):
        biz, _, pipe = html.partition('id="panel-pipeline"')
        assert "Detailed insights" in pipe
        assert "Detailed insights" not in biz
        assert "Caribbean voyages out-earn Baltic ones." in pipe

    def test_business_panel_has_no_technical_terms(self, html):
        import re

        start = html.find('id="panel-business"')
        end = html.find('id="panel-pipeline"')
        panel = re.sub(r"<script.*?</script>", " ", html[start:end], flags=re.S)
        leak = re.compile(
            r"Pearson|holdout|R²|RMSE|XGBoost|random_forest|linear_regression|"
            r"\bskew|\boutlier|per row|standard deviation|feature importance|"
            r"encoded features|correlat",
            re.I,
        )
        hits = sorted({m.group(0) for m in leak.finditer(panel)})
        assert hits == [], f"technical terms leaked into business panel: {hits}"

    def test_trend_chart_on_business_tab(self, html):
        assert "Monthly Total Spa Revenue" in html  # humanized target

    def test_fallback_uses_rule_tiles_and_insights(self, report_kwargs):
        html = render_report(**dict(report_kwargs, business_report=None))
        assert "Business findings" not in html  # no LLM brief
        assert "Detailed insights" in html  # insights carry the tab
        # adaptive rule picker: core money KPIs + growth + share
        assert "Total revenue" in html
        assert "Avg transaction" in html
        assert "Top region share" in html
        assert "42.0%" in html

    def test_no_fact_sheet_hides_kpi_row_but_renders(self, report_kwargs):
        html = render_report(
            **dict(report_kwargs, fact_sheet=None, business_report=None)
        )
        assert 'id="panel-business"' in html
        assert "Analyst summary" in html  # technical narrative lives on the pipeline tab
        assert "Total revenue" not in html

    def test_tab_switcher_dispatches_resize(self, html):
        assert 'window.dispatchEvent(new Event("resize"))' in html


class TestThemingAndModes:
    def test_default_theme_variables_in_css(self, html):
        assert "--accent: #2a78d6" in html  # classic light series
        assert ':root[data-mode="dark"]' in html
        assert "--accent: #3987e5" in html  # classic dark series

    def test_forest_theme_recolors(self, report_kwargs):
        html = render_report(**dict(report_kwargs, theme="forest"))
        assert "--accent: #1baf7a" in html
        assert "#2a78d6" not in html.split("<body")[0].split("</style>")[0]

    def test_unknown_theme_falls_back_to_classic(self, report_kwargs):
        html = render_report(**dict(report_kwargs, theme="neon"))
        assert "--accent: #2a78d6" in html

    def test_theme_badge_shows_label_and_source(self, report_kwargs):
        html = render_report(
            **dict(report_kwargs, theme="ember", theme_source="chosen by LLM")
        )
        assert "Warm ember" in html
        assert "chosen by LLM" in html

    def test_mode_toggle_and_noflash_init(self, html):
        assert 'id="mode-toggle"' in html
        assert "autopipeline-mode" in html  # localStorage key
        assert "prefers-color-scheme: dark" in html

    def test_every_chart_has_light_and_dark_variant(self, html):
        assert html.count('<div class="chart-light">') >= 1
        assert html.count('<div class="chart-light">') == html.count(
            '<div class="chart-dark">'
        )

    def test_animations_respect_reduced_motion(self, html):
        assert "prefers-reduced-motion: no-preference" in html
        assert "@keyframes panelfade" in html

    def test_kpi_count_up_wiring(self, html):
        assert 'data-value="1.53M"' in html
        assert "requestAnimationFrame(tick)" in html

    def test_growth_tile_has_trend_arrow(self, html):
        assert '<span class="trend up">▲</span>' in html

    def test_dataset_tags_render(self, html):
        assert "1,000 rows in" in html
        assert "960 rows kept" in html
        assert "2024-01 → 2024-03" in html

    def test_responsive_breakpoint_present(self, html):
        assert "@media (max-width: 720px)" in html

    def test_still_self_contained_with_theming(self, report_kwargs):
        html = render_report(**dict(report_kwargs, theme="forest"))
        assert '<script src="http' not in html
        assert '<link rel="stylesheet" href="http' not in html


class TestDashboardUI:
    def test_hero_gradient_band(self, html):
        assert 'class="hero"' in html
        assert "linear-gradient(130deg, var(--emphasis)" in html

    def test_tinted_page_and_chip_tokens(self, html):
        assert "--tint: #e3edfa" in html  # classic light chip tint
        assert "--page: #eff4fb" in html  # classic light tinted page
        assert "--deep: #143f7a" in html

    def test_kpi_cards_have_icon_chips(self, html):
        assert '<div class="kpi-icon">💰</div>' in html  # biz_total_revenue
        assert '<div class="kpi-icon">📈</div>' in html  # biz_mom_growth

    def test_section_header_icons(self, html):
        assert '<div class="section-icon">📋</div>' in html
        assert '<div class="section-icon">💡</div>' in html

    def test_pill_tabs(self, html):
        assert "💼 Business Insights" in html
        assert ".tab.active { background: var(--emphasis); color: #ffffff; }" in html

    def test_chart_grid_with_wide_charts(self, html):
        assert 'class="chart-grid"' in html
        assert 'chart-card wide' in html  # heatmap and trend span the grid

    def test_hero_chips_use_dark_glass_for_contrast(self, html):
        # White text on hero chips sits on a darkening overlay, never a
        # lightening one (which would sink contrast below AA).
        assert "background: rgba(0, 0, 0, 0.22)" in html
        assert "rgba(255, 255, 255, 0.14)" not in html
