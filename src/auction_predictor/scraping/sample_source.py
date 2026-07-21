"""오프라인 샘플 소스.

네트워크/서비스키 없이도 전체 파이프라인(수집→필터→예측→보정)을 돌려볼 수 있도록
결정론적(seeded) 가짜 경매 물건을 생성한다. 실제 사이트/약관과 무관하므로 preflight=True.

실데이터 연동 시에는 이 파일을 참고해 CourtAuctionSource 등 실제 구현을 추가하면 된다.
(scraping/README 참고)
"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta

from .base import AuctionSource, RawItem

# (시군구, 법정동코드5, 동, 면적당 시세 만원/㎡)  — 가짜지만 지역별 가격차를 흉내
_REGIONS = [
    ("서울특별시 강서구", "11500", "화곡동", 780),
    ("서울특별시 은평구", "11380", "응암동", 720),
    ("인천광역시 부평구", "28237", "부평동", 470),
    ("경기도 부천시", "41190", "중동", 520),
    ("경기도 수원시", "41110", "매교동", 560),
]

_BUILDING_TYPES = ["다세대주택", "연립주택", "빌라", "아파트"]  # 아파트는 필터에서 탈락해야 함


def _deposit_phrase(rng: random.Random, deposit: int) -> str:
    """인수보증금을 다양한 표기로 — 추출기 강건성 테스트용."""
    man = deposit // 10000
    if man >= 10000 and rng.random() < 0.5:
        eok, rem = divmod(man, 10000)
        base = f"{eok}억{rem:,}만원" if rem else f"{eok}억원"
    else:
        base = f"{man:,}만원"
    tmpl = rng.choice([
        f"보증금 {base} 전액 매수인 인수",
        f"임차보증금 {base} 매수인 인수",
        f"보증금 {base}, 대항력 있어 인수 대상",
    ])
    return tmpl


def _gen_rights(rng: random.Random, market: float) -> tuple[str, int, float]:
    """권리분석 요약 텍스트와 (인수보증금, 불확실성 haircut)을 생성.

    실데이터에 존재하는 '싸 보이지만 실은 비싼' 리스크를 여러 유형/표현으로 심는다.
    haircut 값은 extraction.HAIRCUT과 정합되게 유지. 개인식별정보(임차인 실명)는 마스킹.
    """
    roll = rng.random()
    if roll < 0.45:
        note = rng.choice([
            "임차인 없음(소유자 점유). 말소기준권리 이후 인수할 권리 없음.",
            "소유자 점유. 인수할 권리 없음. 권리관계 단순.",
            "임차인 없음. 전입세대 없음, 인수 부담 없음.",
        ])
        return (note, 0, 0.0)
    if roll < 0.70:
        # 대항력 임차인 + 인수보증금 (표현 다양)
        deposit = int(round(market * rng.uniform(0.15, 0.45), -6))
        senior = "선순위 근저당 1건." if rng.random() < 0.5 else "배당요구 없음."
        note = f"대항력 있는 임차인 ○○○(전입·확정일자 선순위). {_deposit_phrase(rng, deposit)}. {senior}"
        return (note, deposit, 0.0)
    if roll < 0.80:
        note = rng.choice([
            "유치권 신고 있음(공사대금 주장, 성립 여부 불분명). 권리분석 각별 주의.",
            "공사업자 유치권 행사 중. 성립 여부 다툼 있음.",
        ])
        return (note, 0, 0.10)
    if roll < 0.88:
        note = rng.choice([
            "공유지분 매각(지분 1/2). 지분경매로 환가성 낮음.",
            "지분 매각 사건. 공유자 우선매수 가능성 있음.",
        ])
        return (note, 0, 0.20)
    if roll < 0.95:
        note = rng.choice([
            "위반건축물 등재(무단 증축). 원상복구·이행강제금 부담 가능.",
            "불법 증축 부분 있음(위반건축물). 시정명령 리스크.",
        ])
        return (note, 0, 0.07)
    note = rng.choice([
        "법정지상권 성립 여지 있음. 토지·건물 소유자 상이.",
        "대지권 미등기. 대지권 확보 여부 불분명.",
    ])
    return (note, 0, 0.15 if "법정지상권" in note else 0.08)


def _gen_records(n: int, seed: int, today: date) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []
    for i in range(n):
        sigungu, lawd, dong, unit_price_manwon = rng.choice(_REGIONS)
        btype = rng.choices(_BUILDING_TYPES, weights=[4, 3, 2, 1])[0]
        # 준공년도: 대부분 신축이지만 일부 구축 섞기 (필터 테스트용)
        built_year = rng.choices(
            [today.year, today.year - 1, today.year - 2, today.year - 3, today.year - 8],
            weights=[3, 4, 4, 3, 3],
        )[0]
        area = round(rng.uniform(29.0, 59.9), 2)  # 전용면적 ㎡
        land = round(area * rng.uniform(0.35, 0.6), 2)
        total_floor = rng.randint(4, 7)
        floor = rng.randint(1, total_floor)

        # 시세(원) = 면적 * 단가, 신축 프리미엄/층 보정
        base = area * unit_price_manwon * 10_000
        base *= 1.0 + max(0, (built_year - (today.year - 3))) * 0.02  # 신축일수록 ↑
        base *= 0.97 + 0.01 * min(floor, 4)  # 저층 약간 ↓
        market = base * rng.uniform(0.95, 1.05)

        appraisal = round(market * rng.uniform(0.95, 1.08), -4)  # 감정가 ≈ 시세(권리 부담과 무관)
        failed = rng.choices([0, 1, 2, 3], weights=[5, 4, 2, 1])[0]
        min_bid = round(appraisal * (0.8 ** failed), -4)

        # 권리분석 리스크: 인수보증금 / 유치권 haircut
        rights_note, assumed_deposit, lien_haircut = _gen_rights(rng, market)
        # 유효가치 = 시세 − 인수보증금 − 유치권 불확실성 haircut
        effective = (market - assumed_deposit) * (1 - lien_haircut)

        # 매각기일을 최근 ~18개월에 걸쳐 분포시켜 백테스트용 시계열이 만들어지게 함
        auction_dt = today - timedelta(days=rng.randint(-30, 540))
        # 낙찰 완료 여부
        if auction_dt < today and rng.random() < 0.7:
            status = "낙찰"
            # 실제 낙찰가 = '유효가치'의 78~95% (경매 할인) + 회차 진행할수록 근접
            # → 리스크 큰 물건은 유효가치가 낮아 낙찰가도 낮다(싸 보이는 진짜 이유).
            ratio = rng.uniform(0.78, 0.95) + failed * 0.01
            winning = round(effective * min(ratio, 0.98), -4)
            bid_ratio = round(winning / appraisal, 4) if appraisal else None
        else:
            status = "진행중"
            winning = None
            bid_ratio = None

        records.append(
            {
                "case_no": f"2026타경{10000 + i}",
                "address": f"{sigungu} {dong} {rng.randint(1, 999)}-{rng.randint(1, 99)}",
                "region_sido": sigungu.split()[0],
                "region_sigungu": sigungu,
                "region_dong": dong,
                "lawd_cd": lawd,
                "building_type": btype,
                "built_year": built_year,
                "exclusive_area": area,
                "land_area": land,
                "floor": floor,
                "total_floor": total_floor,
                "appraisal_price": int(appraisal),
                "min_bid_price": int(min_bid),
                "failed_count": failed,
                "auction_date": auction_dt.isoformat(),
                "sale_status": status,
                "winning_bid_price": int(winning) if winning else None,
                "bid_ratio": bid_ratio,
                "rights_analysis_note": rights_note,
                "source": "sample",
                # '_' 접두 필드는 평가용 정답(ground truth). parse()에서 제거되어
                # 모델/파이프라인엔 절대 노출되지 않지만, raw_records JSON엔 남아 백테스트 평가에 쓸 수 있다.
                "_true_market": int(market),
                "_true_effective": int(effective),  # 리스크 차감 후 진짜 가치(정답)
                "_assumed_deposit": int(assumed_deposit),
            }
        )
    return records


class SampleAuctionSource(AuctionSource):
    name = "sample"

    def __init__(self, n: int = 120, seed: int = 42, today: date | None = None):
        self.n = n
        self.seed = seed
        self.today = today or date.today()

    def preflight(self) -> bool:
        return True  # 오프라인 합성 데이터 — 약관/robots 무관

    def fetch_raw(self, **query) -> list[RawItem]:
        records = _gen_records(self.n, self.seed, self.today)
        return [
            RawItem(
                case_no=r["case_no"],
                source=self.name,
                content_type="json",
                raw_content=json.dumps(r, ensure_ascii=False),
            )
            for r in records
        ]

    def parse(self, item: RawItem) -> dict:
        d = json.loads(item.raw_content)
        # '_' 접두 정답 필드는 모델/DB에 노출하지 않는다 (raw_records JSON엔 보존)
        return {k: v for k, v in d.items() if not k.startswith("_")}
