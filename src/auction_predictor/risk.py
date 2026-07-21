"""권리분석 → 리스크 & 유효가치 보정.

경매에서 '싸 보이지만 실은 비싼' 물건의 주범:
  - 대항력 임차인의 인수보증금 → 실질 취득원가 상승
  - 유치권/법정지상권/지분매각/위반건축물 등 불확실 부담 → 가치 haircut
시세 V만 보고 입찰하면 이 부담만큼 과매수한다. 여기서 '유효가치 V_eff'로 낮춘다:
    V_eff = (시세 − 인수보증금) × (1 − 불확실성 haircut)

권리분석 텍스트 추출은 extraction.py의 정보추출(IE/NER) 파이프라인에 위임한다.
parse_rights는 그 결과(RightsExtraction)를 RightsRisk로 매핑하는 얇은 래퍼다.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RightsRisk:
    has_opposing_tenant: bool = False  # 대항력 임차인
    assumed_deposit: int = 0  # 매수인 인수 보증금(원)
    has_lien: bool = False  # 유치권
    has_senior_claim: bool = False  # 선순위 채권
    uncertainty_haircut: float = 0.0  # 불확실성 가치할인율
    risk_score: float = 0.0  # 0(안전)~1(고위험)
    confidence: float = 1.0  # 추출 신뢰도
    needs_review: bool = False  # 사람 검토 필요 여부
    flags: list[str] = field(default_factory=list)


def parse_rights(note: str | None, extractor=None) -> RightsRisk:
    """권리분석 요약 → RightsRisk.

    extractor 미지정 시 전역 기본 추출기(extraction.set_default_extractor로 설정)에 위임.
    extractor를 넘기면 전역 설정과 무관하게 그 추출기를 강제로 사용한다
    (예: 특정 화면에서 LLM 토글과 무관하게 항상 규칙기반만 쓰고 싶을 때).
    """
    from .extraction import extract_rights  # 지연 임포트(순환 회피)

    if extractor is not None:
        return extractor.extract(note).to_risk()
    return extract_rights(note).to_risk()


def effective_value(market_value: float, risk: RightsRisk) -> float:
    """유효가치 = (시세 − 인수보증금) × (1 − 불확실성 haircut). 음수면 0."""
    v = (market_value - risk.assumed_deposit) * (1 - risk.uncertainty_haircut)
    return max(0.0, v)
