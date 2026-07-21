"""엔드투엔드 통합 테스트 (오프라인 샘플 소스)."""
from datetime import date

from sqlalchemy import select

from auction_predictor.db.models import AuctionProperty, CalibrationLog
from auction_predictor.filtering import is_new_build, is_villa
from auction_predictor.pipeline import predict_property, run_full, train_model
from auction_predictor.scraping import SampleAuctionSource

TODAY = date(2026, 7, 21)


def test_full_pipeline_runs(session):
    source = SampleAuctionSource(n=150, seed=7, today=TODAY)
    report = run_full(session, source, mode="pct", today=TODAY)

    # 수집됐고, 필터로 일부는 걸러졌다
    assert report.ingest.fetched == 150
    assert 0 < report.ingest.kept < 150
    assert report.ingest.skipped_reasons  # 아파트/구축 제외 사유 존재

    # 저장된 물건은 전부 준공3년 이하 빌라여야 한다
    props = list(session.scalars(select(AuctionProperty)))
    assert props
    for p in props:
        assert is_villa(p.building_type)
        assert is_new_build(p.built_year, TODAY)

    # 실거래가가 수집되고 모델이 학습됐다
    assert report.molit_inserted > 0
    assert report.model.n_train > 0

    # 낙찰 완료 건으로 calibration_log가 채워졌다
    assert report.calibrated > 0
    assert session.query(CalibrationLog).count() == report.calibrated


def test_predict_property_applies_correction(session):
    source = SampleAuctionSource(n=150, seed=7, today=TODAY)
    run_full(session, source, mode="pct", today=TODAY)
    model = train_model(session, today=TODAY)

    ongoing = list(
        session.scalars(select(AuctionProperty).where(AuctionProperty.sale_status == "진행중"))
    )
    assert ongoing
    p = ongoing[0]
    res = predict_property(session, p, model, mode="pct", store=False)

    assert res.raw > 0
    # 최종가 = raw * (1 + correction)
    expected = res.raw * (1 + res.correction.value)
    assert abs(res.final - expected) < 1e-6
    # 추천 입찰가 범위는 최종가의 90~100%
    assert res.recommend_low < res.recommend_high <= res.final + 1e-6
