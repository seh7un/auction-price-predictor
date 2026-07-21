"""walk-forward 백테스트 단위 테스트."""
from datetime import date

from auction_predictor.backtest import run_backtest
from auction_predictor.pipeline import run_full, train_model
from auction_predictor.scraping import SampleAuctionSource

TODAY = date(2026, 7, 21)


def _prep(session):
    run_full(session, SampleAuctionSource(n=300, seed=7, today=TODAY), mode="pct", today=TODAY)
    return train_model(session, today=TODAY)


def test_backtest_runs_and_improves(session):
    model = _prep(session)
    report = run_backtest(session, model, mode="pct", grouping="global")

    assert len(report.steps) > 20
    # 보정이 오차를 줄여야 한다 (샘플엔 일관된 경매 할인이 있으므로)
    assert report.mape_corrected < report.mape_raw
    assert report.mae_pct_improvement > 0
    # 경매 할인 방향(낙찰가 < 시세)이므로 보정치는 음수
    assert report.final_correction_global < 0


def test_backtest_no_lookahead_first_step_zero_correction(session):
    model = _prep(session)
    report = run_backtest(session, model, mode="pct", grouping="global")
    # 첫 물건은 이전 표본이 없으므로 보정치 0, raw == final
    first = report.steps[0]
    assert first.n_samples_before == 0
    assert first.correction_used == 0.0
    assert abs(first.raw - first.final) < 1e-6


def test_backtest_correction_converges_to_full_mean(session):
    model = _prep(session)
    report = run_backtest(session, model, mode="pct", grouping="global")
    # 마지막에 적용된 보정치는 최종 global 보정치와 매우 가깝다 (거의 모든 표본 반영)
    last = report.steps[-1]
    assert abs(last.correction_used - report.final_correction_global) < 0.02


def test_backtest_region_grouping(session):
    model = _prep(session)
    report = run_backtest(session, model, mode="pct", grouping="region", min_samples=5)
    assert report.final_correction_by_region
    # 지역 그룹으로 실제 사용된 스텝이 존재
    assert any(s.group_used == "region" for s in report.steps)
