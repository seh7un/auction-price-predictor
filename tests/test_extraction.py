"""권리분석 정보추출(IE/NER) 테스트 — 다양한 표현·스팬·신뢰도·검토 라우팅."""
import pytest

from auction_predictor.extraction import (
    ASSUMED_DEPOSIT,
    ILLEGAL_BUILDING,
    LIEN,
    NO_TENANT,
    OPPOSING_TENANT,
    SENIOR_CLAIM,
    SHARE_SALE,
    RuleBasedExtractor,
    extract_rights,
    parse_won,
)
from auction_predictor.risk import effective_value, parse_rights

X = RuleBasedExtractor()


def test_clean_note():
    ex = X.extract("임차인 없음(소유자 점유). 인수할 권리 없음.")
    assert ex.has(NO_TENANT)
    assert not ex.needs_review()
    assert ex.to_risk().risk_score == 0.0


def test_opposing_tenant_various_deposit_phrasings():
    notes = [
        ("대항력 있는 임차인. 보증금 8,000만원 전액 매수인 인수.", 80_000_000),
        ("대항력 있는 임차인. 임차보증금 1억2,000만원 매수인 인수.", 120_000_000),
        ("대항력 있는 임차인. 보증금 2억원, 대항력 있어 인수 대상.", 200_000_000),
        ("대항력 있는 임차인 ○○○. 보증금 9,500만 원 인수.", 95_000_000),
    ]
    for note, expected in notes:
        ex = X.extract(note)
        assert ex.has(OPPOSING_TENANT), note
        assert ex.assumed_deposit() == expected, note
        # 인수보증금 엔티티는 스팬을 가진다
        dep = ex.by_type(ASSUMED_DEPOSIT)[0]
        assert note[dep.start : dep.end] == dep.text


def test_opposing_tenant_without_amount_flags_review():
    # 대항력은 있으나 금액을 못 뽑으면 정량화 불가 → 사람 검토
    ex = X.extract("대항력 있는 임차인 있음. 보증금 미상, 인수 여부 확인 요망.")
    assert ex.has(OPPOSING_TENANT)
    assert ex.assumed_deposit() == 0
    assert ex.needs_review()


def test_high_stakes_types_and_haircut():
    for note, etype, hc in [
        ("유치권 신고 있음(공사대금).", LIEN, 0.10),
        ("공유지분 매각(지분 1/2).", SHARE_SALE, 0.20),
        ("위반건축물 등재(무단 증축).", ILLEGAL_BUILDING, 0.07),
        ("법정지상권 성립 여지 있음.", "STATUTORY_SUPERFICIES", 0.15),
    ]:
        ex = X.extract(note)
        assert ex.has(etype)
        assert ex.uncertainty_haircut() == pytest.approx(hc)
        assert ex.needs_review()  # 고위험은 항상 검토


def test_haircut_applies_to_effective_value():
    risk = parse_rights("유치권 신고 있음.")
    assert effective_value(200_000_000, risk) == pytest.approx(180_000_000)


def test_senior_claim_detected():
    ex = X.extract("대항력 있는 임차인. 보증금 5,000만원 인수. 선순위 근저당 2건.")
    assert ex.has(SENIOR_CLAIM)


def test_contradiction_prefers_risk_over_no_tenant():
    # '임차인 없음'과 위험 표기가 섞이면 위험 우선
    ex = X.extract("임차인 없음. 다만 유치권 신고 있음.")
    assert ex.has(LIEN)
    assert not ex.has(NO_TENANT)


def test_parse_won_formats():
    import re

    from auction_predictor.extraction import _DEPOSIT_RE

    assert parse_won(_DEPOSIT_RE.search("보증금 8,000만원")) == 80_000_000
    assert parse_won(_DEPOSIT_RE.search("보증금 1억2,000만원")) == 120_000_000
    assert parse_won(_DEPOSIT_RE.search("보증금 2억원")) == 200_000_000


def test_extract_rights_module_default():
    ex = extract_rights("유치권 신고 있음.")
    assert ex.backend == "rule"
    assert ex.has(LIEN)


def test_none_and_empty():
    assert X.extract(None).entities == []
    assert parse_rights(None).risk_score == 0.0
