"""calibration 단위 테스트 (요청서 §7 요구사항).

검증 항목:
  - gap / gap_pct 계산 정확성
  - 표본 부족 시 global fallback
  - 새 데이터 유입 시 correction 재계산 갱신
  - 지역 보정치 vs 전체 보정치
  - 보정 적용(pct/abs) 및 case_no upsert(중복 방지)
"""
from __future__ import annotations

import math

import pytest

from auction_predictor.calibration import (
    apply_correction,
    compute_gap,
    get_correction,
    mean_or_zero,
    recompute_corrections,
    update_calibration,
)
from auction_predictor.db.models import CalibrationLog


# ---------- 순수 함수 ----------


def test_compute_gap_basic():
    gap, gap_pct = compute_gap(predicted_price=100.0, actual_price=90.0)
    assert gap == -10.0
    assert gap_pct == pytest.approx(-0.10)


def test_compute_gap_positive():
    gap, gap_pct = compute_gap(200.0, 260.0)
    assert gap == 60.0
    assert gap_pct == pytest.approx(0.30)


def test_compute_gap_zero_predicted_no_divzero():
    gap, gap_pct = compute_gap(0.0, 100.0)
    assert gap == 100.0
    assert gap_pct == 0.0  # 0나눗셈 방지


def test_mean_or_zero_empty():
    assert mean_or_zero([]) == 0.0


def test_apply_correction_modes():
    assert apply_correction(100.0, -0.1, "pct") == pytest.approx(90.0)
    assert apply_correction(100.0, -5.0, "abs") == pytest.approx(95.0)
    with pytest.raises(ValueError):
        apply_correction(100.0, 0.0, "bogus")


# ---------- DB 연동 ----------


def test_update_calibration_writes_gap(session):
    entry = update_calibration(session, "2026타경1", 100_000_000, 90_000_000, region="서울 강서구", exclusive_area=40)
    assert entry.gap == -10_000_000
    assert entry.gap_pct == pytest.approx(-0.10)
    assert entry.area_bucket == "33-45"
    assert session.query(CalibrationLog).count() == 1


def test_update_calibration_upsert_no_duplicate(session):
    update_calibration(session, "2026타경1", 100.0, 90.0, region="A")
    # 같은 case_no로 다시 기록하면 갱신(중복 생성 X)
    update_calibration(session, "2026타경1", 100.0, 80.0, region="A")
    rows = session.query(CalibrationLog).all()
    assert len(rows) == 1
    assert rows[0].actual_price == 80.0
    assert rows[0].gap_pct == pytest.approx(-0.20)


def test_get_correction_empty_returns_zero(session):
    corr = get_correction(session, region="없는지역")
    assert corr.value == 0.0
    assert corr.group_type == "global"
    assert corr.n_samples == 0


def test_region_fallback_to_global_when_insufficient(session):
    # 지역 A에 표본 2개(기본 min_samples=5 미만) → global로 폴백
    update_calibration(session, "c1", 100.0, 80.0, region="A")  # -0.20
    update_calibration(session, "c2", 100.0, 90.0, region="A")  # -0.10
    # 다른 지역 B 표본으로 global 평균을 A와 다르게 만든다
    update_calibration(session, "c3", 100.0, 100.0, region="B")  # 0.0

    corr = get_correction(session, region="A")
    assert corr.group_type == "global"
    assert corr.fell_back is True
    assert corr.n_samples == 3
    # global 평균 = (-0.20 - 0.10 + 0.0)/3
    assert corr.value == pytest.approx((-0.20 - 0.10 + 0.0) / 3)


def test_region_used_when_enough_samples(session):
    for i in range(5):
        update_calibration(session, f"a{i}", 100.0, 80.0, region="A")  # 모두 -0.20
    update_calibration(session, "b1", 100.0, 100.0, region="B")  # global을 흔들기

    corr = get_correction(session, region="A", min_samples=5)
    assert corr.group_type == "region"
    assert corr.group_key == "A"
    assert corr.fell_back is False
    assert corr.n_samples == 5
    assert corr.value == pytest.approx(-0.20)


def test_correction_recomputes_on_new_data(session):
    update_calibration(session, "c1", 100.0, 80.0, region="A")  # -0.20
    c1 = get_correction(session)  # global
    assert c1.value == pytest.approx(-0.20)

    update_calibration(session, "c2", 100.0, 120.0, region="A")  # +0.20
    c2 = get_correction(session)
    assert c2.value == pytest.approx(0.0)  # (-0.2 + 0.2)/2
    assert c2.n_samples == 2


def test_abs_mode_correction(session):
    update_calibration(session, "c1", 100.0, 80.0, region="A")  # gap -20
    update_calibration(session, "c2", 100.0, 90.0, region="A")  # gap -10
    corr = get_correction(session, mode="abs")
    assert corr.value == pytest.approx(-15.0)
    assert apply_correction(100.0, corr.value, "abs") == pytest.approx(85.0)


def test_recompute_corrections_snapshots(session):
    update_calibration(session, "c1", 100.0, 80.0, region="A", exclusive_area=40)  # 33-45
    update_calibration(session, "c2", 100.0, 90.0, region="A", exclusive_area=40)
    update_calibration(session, "c3", 100.0, 95.0, region="B", exclusive_area=55)  # 45-60

    snaps = recompute_corrections(session)
    by = {(s.group_type, s.group_key): s for s in snaps}

    assert by[("global", None)].n_samples == 3
    assert by[("region", "A")].n_samples == 2
    assert by[("region", "A")].correction_pct == pytest.approx((-0.20 - 0.10) / 2)
    assert by[("region", "B")].n_samples == 1
    assert ("area", "33-45") in by
    assert ("area", "45-60") in by
    assert by[("area", "33-45")].n_samples == 2


def test_snapshot_history_grows_over_time(session):
    update_calibration(session, "c1", 100.0, 80.0, region="A")
    recompute_corrections(session)
    update_calibration(session, "c2", 100.0, 90.0, region="A")
    recompute_corrections(session)
    from auction_predictor.db.models import CorrectionHistory

    globals_ = (
        session.query(CorrectionHistory)
        .filter(CorrectionHistory.group_type == "global")
        .order_by(CorrectionHistory.id)
        .all()
    )
    # 두 번 재계산 → global 스냅샷 2개, 값이 수렴 추이를 보인다
    assert len(globals_) == 2
    assert globals_[0].correction_pct == pytest.approx(-0.20)
    assert globals_[1].correction_pct == pytest.approx(-0.15)
