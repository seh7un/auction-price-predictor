from auction_predictor.risk import effective_value, parse_rights


def test_clean_property_no_risk():
    r = parse_rights("임차인 없음(소유자 점유). 말소기준권리 이후 인수할 권리 없음.")
    assert r.assumed_deposit == 0
    assert r.risk_score == 0.0
    assert not r.has_opposing_tenant
    assert effective_value(300_000_000, r) == 300_000_000


def test_opposing_tenant_deposit_manwon():
    note = "대항력 있는 임차인 ○○○(전입·확정일자 선순위). 보증금 8,000만원 전액 매수인 인수. 선순위 근저당 1건."
    r = parse_rights(note)
    assert r.has_opposing_tenant
    assert r.assumed_deposit == 80_000_000
    assert r.has_senior_claim
    assert r.risk_score > 0
    # 유효가치 = 시세 - 인수보증금
    assert effective_value(300_000_000, r) == 220_000_000


def test_deposit_eok_manwon_mixed():
    note = "대항력 있는 임차인. 보증금 1억2,000만원 전액 매수인 인수."
    r = parse_rights(note)
    assert r.assumed_deposit == 120_000_000


def test_lien_haircut():
    r = parse_rights("유치권 신고 있음(공사대금 주장, 성립 여부 불분명). 권리분석 각별 주의.")
    assert r.has_lien
    assert r.uncertainty_haircut == 0.10
    # 유효가치 = 시세 × (1 - 0.10)
    assert effective_value(200_000_000, r) == 180_000_000


def test_none_note():
    r = parse_rights(None)
    assert r.risk_score == 0.0
    assert effective_value(100.0, r) == 100.0
