"""권리분석 정보추출(IE/NER) 파이프라인.

규칙기반 정규식(risk.py 초기 버전)을 넘어, 타입이 있는 엔티티 스키마 + 스팬 + 정규화 +
신뢰도 + 사람검토 라우팅을 갖춘 추출기로 고도화한다. 백엔드는 교체 가능:
  - RuleBasedExtractor (기본, 오프라인) : 다양한 표현을 커버하는 확장 규칙
  - LLMExtractor (옵션)               : Claude 구조화 출력으로 추출 (키/SDK 필요)

두 백엔드 모두 동일한 RightsExtraction을 반환하고, .to_risk()로 다운스트림(risk.RightsRisk)에
매핑된다. 법적 고위험 항목(유치권·법정지상권·지분·위반건축물)이나 신뢰도가 낮은 추출은
needs_review=True로 표시해 사람 검토로 라우팅한다.

⚠️ 실데이터 권리분석은 표현이 매우 다양하므로 규칙기반은 1차 근사다. 운영에서는 LLM/파인튜닝
   백엔드를 쓰되 항상 사람 검토를 병행하고, 개인식별정보는 저장 전 마스킹한다.
"""
from __future__ import annotations

import abc
import re
from dataclasses import dataclass, field

# --- 엔티티 타입 (경매 권리분석 리스크 온톨로지) ---
NO_TENANT = "NO_TENANT"  # 임차인 없음/인수권리 없음
OPPOSING_TENANT = "OPPOSING_TENANT"  # 대항력 임차인
ASSUMED_DEPOSIT = "ASSUMED_DEPOSIT"  # 매수인 인수 보증금(원)
MOVE_IN_DATE = "MOVE_IN_DATE"  # 전입일
FIXED_DATE = "FIXED_DATE"  # 확정일자
DISTRIBUTION_DEMAND = "DISTRIBUTION_DEMAND"  # 배당요구
SENIOR_CLAIM = "SENIOR_CLAIM"  # 선순위 근저당/채권
LIEN = "LIEN"  # 유치권
STATUTORY_SUPERFICIES = "STATUTORY_SUPERFICIES"  # 법정지상권
SHARE_SALE = "SHARE_SALE"  # 지분매각
ILLEGAL_BUILDING = "ILLEGAL_BUILDING"  # 위반건축물
LAND_RIGHT_UNREGISTERED = "LAND_RIGHT_UNREGISTERED"  # 대지권미등기

# 불확실성 haircut(가치할인율) — 항목별. 샘플 생성기와 정합되게 유지.
HAIRCUT = {
    LIEN: 0.10,
    STATUTORY_SUPERFICIES: 0.15,
    SHARE_SALE: 0.20,
    ILLEGAL_BUILDING: 0.07,
    LAND_RIGHT_UNREGISTERED: 0.08,
}
# 고위험(반드시 사람 검토) 항목
HIGH_STAKES = {LIEN, STATUTORY_SUPERFICIES, SHARE_SALE, ILLEGAL_BUILDING, LAND_RIGHT_UNREGISTERED}


@dataclass
class Entity:
    type: str
    text: str  # 매칭된 원문 스팬
    start: int
    end: int
    value: object | None = None  # 정규화 값 (금액 int / 날짜 str / True)
    confidence: float = 1.0


@dataclass
class RightsExtraction:
    note: str
    entities: list[Entity] = field(default_factory=list)
    backend: str = "rule"

    def by_type(self, t: str) -> list[Entity]:
        return [e for e in self.entities if e.type == t]

    def has(self, t: str) -> bool:
        return any(e.type == t for e in self.entities)

    def assumed_deposit(self) -> int:
        return int(sum(int(e.value or 0) for e in self.by_type(ASSUMED_DEPOSIT)))

    def uncertainty_haircut(self) -> float:
        h = sum(HAIRCUT[e.type] for e in self.entities if e.type in HAIRCUT)
        return min(0.5, h)

    def overall_confidence(self) -> float:
        risky = [e for e in self.entities if e.type != NO_TENANT]
        return min((e.confidence for e in risky), default=1.0)

    def needs_review(self) -> bool:
        if any(e.type in HIGH_STAKES for e in self.entities):
            return True  # 고위험은 항상 사람 검토
        # 대항력 임차인인데 인수보증금 금액을 못 뽑았으면 정량화 불가 → 검토
        if self.has(OPPOSING_TENANT) and self.assumed_deposit() == 0:
            return True
        return self.overall_confidence() < 0.6

    def risk_score(self) -> float:
        s = 0.0
        if self.has(OPPOSING_TENANT) and self.assumed_deposit() > 0:
            s += 0.5
        s += min(0.5, self.uncertainty_haircut() * 2)
        if self.has(SENIOR_CLAIM):
            s += 0.1
        return min(1.0, s)

    def to_risk(self):
        """downstream 계약(risk.RightsRisk)으로 매핑."""
        from .risk import RightsRisk  # 지연 임포트로 순환 회피

        flags = [f"{e.type}:{e.text}" for e in self.entities if e.type != NO_TENANT]
        return RightsRisk(
            has_opposing_tenant=self.has(OPPOSING_TENANT),
            assumed_deposit=self.assumed_deposit(),
            has_lien=self.has(LIEN),
            has_senior_claim=self.has(SENIOR_CLAIM),
            uncertainty_haircut=self.uncertainty_haircut(),
            risk_score=self.risk_score(),
            confidence=self.overall_confidence(),
            needs_review=self.needs_review(),
            flags=flags,
        )


# ---------------------------------------------------------------------------
# 금액 정규화
# ---------------------------------------------------------------------------

# '보증금 1억2,000만원', '보증금 8,000만원', '보증금 2억원', '임차보증금 9,500만 원'
_DEPOSIT_RE = re.compile(
    r"(?:임차)?보증금\s*(?:([0-9]+)\s*억\s*)?([0-9][0-9,]*)?\s*만?\s*원"
)


def parse_won(m: re.Match) -> int | None:
    eok = int(m.group(1)) if m.group(1) else 0
    man = int(m.group(2).replace(",", "")) if m.group(2) else 0
    if eok == 0 and man == 0:
        return None
    return (eok * 10_000 + man) * 10_000


# ---------------------------------------------------------------------------
# 추출기 인터페이스 + 백엔드
# ---------------------------------------------------------------------------


class Extractor(abc.ABC):
    name = "base"

    @abc.abstractmethod
    def extract(self, note: str | None) -> RightsExtraction: ...


class RuleBasedExtractor(Extractor):
    name = "rule"

    # (엔티티 타입, 정규식, 신뢰도) — 표현 변주를 폭넓게 커버
    _PATTERNS: list[tuple[str, re.Pattern, float]] = [
        (NO_TENANT, re.compile(r"임차인\s*없음|소유자\s*점유|인수할\s*권리\s*없음"), 0.9),
        (OPPOSING_TENANT, re.compile(r"대항력\s*(?:있는|있음)?"), 0.85),
        (LIEN, re.compile(r"유치권"), 0.9),
        (STATUTORY_SUPERFICIES, re.compile(r"법정지상권|지상권\s*성립\s*여지"), 0.85),
        (SHARE_SALE, re.compile(r"지분\s*(?:매각|경매)|공유지분"), 0.85),
        (ILLEGAL_BUILDING, re.compile(r"위반건축물|불법\s*(?:증축|건축)|무허가"), 0.8),
        (LAND_RIGHT_UNREGISTERED, re.compile(r"대지권\s*미등기|대지권\s*없음"), 0.8),
        (SENIOR_CLAIM, re.compile(r"선순위\s*(?:근저당|채권|가압류|전세권)"), 0.8),
        (DISTRIBUTION_DEMAND, re.compile(r"배당요구\s*(?:함|있음|종기|없음)?"), 0.6),
        (MOVE_IN_DATE, re.compile(r"전입(?:일|신고)?\s*\d{4}[-.]\d{1,2}[-.]\d{1,2}"), 0.7),
        (FIXED_DATE, re.compile(r"확정일자\s*\d{4}[-.]\d{1,2}[-.]\d{1,2}"), 0.7),
    ]

    def extract(self, note: str | None) -> RightsExtraction:
        ex = RightsExtraction(note=note or "", entities=[], backend=self.name)
        if not note:
            return ex
        text = note

        for etype, pat, conf in self._PATTERNS:
            for m in pat.finditer(text):
                ex.entities.append(
                    Entity(type=etype, text=m.group(0).strip(), start=m.start(), end=m.end(), confidence=conf)
                )

        # 인수보증금: 대항력 임차인 + '인수' 문구가 함께일 때 금액을 계상
        if ex.has(OPPOSING_TENANT) and re.search(r"인수", text):
            m = _DEPOSIT_RE.search(text)
            amt = parse_won(m) if m else None
            if amt:
                ex.entities.append(
                    Entity(ASSUMED_DEPOSIT, m.group(0).strip(), m.start(), m.end(), value=amt, confidence=0.8)
                )
            # 금액을 못 찾으면 엔티티를 만들지 않음 → needs_review에서 걸림

        # NO_TENANT와 위험 엔티티가 동시에 잡히면 위험 우선(모순 표기 방지)
        if ex.has(NO_TENANT) and any(e.type in HIGH_STAKES or e.type == OPPOSING_TENANT for e in ex.entities):
            ex.entities = [e for e in ex.entities if e.type != NO_TENANT]
        return ex


class LLMExtractor(Extractor):
    """Claude 구조화 출력 기반 추출기 (옵션).

    - 규칙이 놓치는 다양한 표현/맥락을 처리. 표본이 없어도(제로샷) 동작.
    - anthropic SDK + ANTHROPIC_API_KEY 필요. 없으면 명확히 에러.
    - 비용/지연이 있으므로 배치/캐시와 함께 쓰고, 고위험은 여전히 사람 검토.
    """

    name = "llm"

    _SCHEMA = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "no_tenant": {"type": "boolean"},
            "opposing_tenant": {"type": "boolean"},
            "assumed_deposit_won": {"type": "integer"},  # 매수인 인수 보증금(원), 없으면 0
            "senior_claim": {"type": "boolean"},
            "lien": {"type": "boolean"},
            "statutory_superficies": {"type": "boolean"},
            "share_sale": {"type": "boolean"},
            "illegal_building": {"type": "boolean"},
            "land_right_unregistered": {"type": "boolean"},
            "confidence": {"type": "number"},
        },
        "required": [
            "no_tenant", "opposing_tenant", "assumed_deposit_won", "senior_claim",
            "lien", "statutory_superficies", "share_sale", "illegal_building",
            "land_right_unregistered", "confidence",
        ],
    }

    _SYSTEM = (
        "당신은 한국 부동산 경매 권리분석 전문가입니다. 주어진 권리분석 요약 텍스트에서 "
        "매수인이 인수하는 부담과 리스크를 추출하세요. 인수보증금은 '원' 단위 정수로, "
        "없으면 0. 확실하지 않으면 confidence를 낮게 매기세요. 개인 실명은 무시하세요."
    )

    def __init__(self, model: str = "claude-opus-4-8"):
        self.model = model

    def extract(self, note: str | None) -> RightsExtraction:  # pragma: no cover - 네트워크/키 필요
        ex = RightsExtraction(note=note or "", entities=[], backend=self.name)
        if not note:
            return ex
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("LLMExtractor는 anthropic SDK가 필요합니다: pip install anthropic") from e

        client = anthropic.Anthropic()  # ANTHROPIC_API_KEY 환경변수 사용
        resp = client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self._SYSTEM,
            messages=[{"role": "user", "content": f"권리분석 요약:\n{note}"}],
            output_config={"format": {"type": "json_schema", "schema": self._SCHEMA}},
        )
        import json

        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        data = json.loads(text)
        conf = float(data.get("confidence", 0.8))

        def add(flag_key: str, etype: str):
            if data.get(flag_key):
                ex.entities.append(Entity(etype, flag_key, 0, 0, value=True, confidence=conf))

        if data.get("no_tenant"):
            ex.entities.append(Entity(NO_TENANT, "no_tenant", 0, 0, confidence=conf))
        add("opposing_tenant", OPPOSING_TENANT)
        add("senior_claim", SENIOR_CLAIM)
        add("lien", LIEN)
        add("statutory_superficies", STATUTORY_SUPERFICIES)
        add("share_sale", SHARE_SALE)
        add("illegal_building", ILLEGAL_BUILDING)
        add("land_right_unregistered", LAND_RIGHT_UNREGISTERED)
        dep = int(data.get("assumed_deposit_won") or 0)
        if dep > 0:
            ex.entities.append(Entity(ASSUMED_DEPOSIT, "assumed_deposit_won", 0, 0, value=dep, confidence=conf))
        return ex


# 기본 추출기 (오프라인). LLM으로 바꾸려면 set_default_extractor(LLMExtractor()).
_default_extractor: Extractor = RuleBasedExtractor()


def set_default_extractor(extractor: Extractor) -> None:
    global _default_extractor
    _default_extractor = extractor


def extract_rights(note: str | None) -> RightsExtraction:
    return _default_extractor.extract(note)
