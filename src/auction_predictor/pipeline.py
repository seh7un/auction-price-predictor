"""엔드투엔드 파이프라인: 수집 → 필터 → 실거래 매칭 → 예측 → 보정.

각 단계는 독립 함수라 개별 실행/테스트가 가능하다.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from .calibration import (
    CorrectionResult,
    apply_correction,
    get_correction,
    recompute_corrections,
    update_calibration,
)
from .comps import area_bucket, get_comp_stats
from .config import settings
from .db.models import AuctionProperty, Prediction, RawRecord, RealTransaction
from .filtering import evaluate
from .molit import MolitClient, recent_year_months
from .prediction import FairPriceModel, MODEL_VERSION, predict_fair_price
from .scraping.base import AuctionSource

# 스크래핑으로 채우는 컬럼만 화이트리스트 (알 수 없는 키 방지)
_PROP_FIELDS = {
    "case_no", "address", "region_sido", "region_sigungu", "region_dong", "lawd_cd",
    "building_type", "built_year", "exclusive_area", "land_area", "floor", "total_floor",
    "appraisal_price", "min_bid_price", "failed_count", "auction_date", "sale_status",
    "winning_bid_price", "bid_ratio", "rights_analysis_note", "source",
}


def _to_date(v) -> date | None:
    if v in (None, ""):
        return None
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v))


# ---------------------------------------------------------------------------
# 1) 수집 + 필터 + upsert
# ---------------------------------------------------------------------------


@dataclass
class IngestStats:
    fetched: int = 0
    kept: int = 0
    inserted: int = 0
    updated: int = 0
    skipped_reasons: dict[str, int] = field(default_factory=dict)


def upsert_property(session: Session, data: dict) -> tuple[AuctionProperty, bool]:
    """case_no 기준 upsert. (obj, created?) 반환."""
    clean = {k: v for k, v in data.items() if k in _PROP_FIELDS}
    clean["auction_date"] = _to_date(clean.get("auction_date"))
    case_no = clean["case_no"]
    obj = session.scalar(select(AuctionProperty).where(AuctionProperty.case_no == case_no))
    created = obj is None
    if created:
        obj = AuctionProperty(**clean)
        session.add(obj)
    else:
        for k, v in clean.items():
            setattr(obj, k, v)
    session.flush()
    return obj, created


def ingest_auctions(
    session: Session,
    source: AuctionSource,
    apply_filter: bool = True,
    today: date | None = None,
    **query,
) -> IngestStats:
    """소스에서 수집 → (준공3년 이하 빌라) 필터 → raw 보관 + upsert."""
    stats = IngestStats()
    raw_items, parsed = source.collect(**query)
    stats.fetched = len(parsed)

    raw_by_case = {r.case_no: r for r in raw_items}
    for data in parsed:
        if apply_filter:
            res = evaluate(data, today)
            if not res.kept:
                for reason in res.reasons:
                    key = reason.split("(")[0].strip()
                    stats.skipped_reasons[key] = stats.skipped_reasons.get(key, 0) + 1
                continue
        stats.kept += 1
        _, created = upsert_property(session, data)
        stats.inserted += int(created)
        stats.updated += int(not created)

        # 원본 raw 보관
        r = raw_by_case.get(data["case_no"])
        if r:
            session.add(
                RawRecord(
                    case_no=r.case_no,
                    source=r.source,
                    content_type=r.content_type,
                    raw_content=r.raw_content,
                )
            )
    return stats


# ---------------------------------------------------------------------------
# 2) 국토부 실거래가 수집
# ---------------------------------------------------------------------------


def upsert_transaction(session: Session, tx) -> bool:
    """실거래 upsert (자연키 중복 시 skip). 신규면 True."""
    exists = session.scalar(
        select(RealTransaction.id).where(
            RealTransaction.lawd_cd == tx.lawd_cd,
            RealTransaction.building_name == tx.building_name,
            RealTransaction.exclusive_area == tx.exclusive_area,
            RealTransaction.deal_amount == tx.deal_amount,
            RealTransaction.deal_ym == tx.deal_ym,
            RealTransaction.floor == tx.floor,
        )
    )
    if exists:
        return False
    session.add(
        RealTransaction(
            lawd_cd=tx.lawd_cd,
            region_dong=tx.region_dong,
            building_type=tx.building_type,
            building_name=tx.building_name,
            exclusive_area=tx.exclusive_area,
            deal_amount=tx.deal_amount,
            deal_ym=tx.deal_ym,
            built_year=tx.built_year,
            floor=tx.floor,
        )
    )
    return True


def ingest_molit(
    session: Session,
    lawd_cds: list[str],
    buildings: tuple[str, ...] = ("빌라", "아파트"),
    months: int | None = None,
    use_sample: bool | None = None,
    client: MolitClient | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_error: Callable[[str, str, str, Exception], None] | None = None,
) -> int:
    """대상 시군구들의 최근 실거래(빌라+아파트)를 폭넓게 수집. 신규 저장 건수 반환.

    use_sample=None이면 서비스키 유무로 자동 판단(키 없으면 오프라인 샘플).
    on_progress(done, total)은 (지역, 건물유형, 년월) 조합 하나를 처리할 때마다 호출된다.
    on_error(lawd, building, ym, exc)가 있으면 호출 실패(권한 미승인·타임아웃 등) 시
    전체를 중단하지 않고 그 조합만 건너뛴다 — 예: 아파트 API만 활용신청이 안 된 경우에도
    빌라 데이터는 계속 수집되도록.
    """
    months = months or settings.comps_recent_months
    client = client or MolitClient()
    if use_sample is None:
        use_sample = client.service_key is None
    yms = recent_year_months(months)
    total = len(lawd_cds) * len(buildings) * len(yms)

    inserted = 0
    done = 0
    for lawd in lawd_cds:
        for building in buildings:
            for ym in yms:
                try:
                    txs = (
                        client.fetch_sample(lawd, ym, building)
                        if use_sample
                        else client.fetch(lawd, ym, building)
                    )
                except Exception as exc:  # pragma: no cover - 네트워크/권한 오류
                    if on_error:
                        on_error(lawd, building, ym, exc)
                    txs = []
                for tx in txs:
                    inserted += int(upsert_transaction(session, tx))
                done += 1
                if on_progress:
                    on_progress(done, total)
    return inserted


def ingest_molit_for_property(
    session: Session,
    prop: AuctionProperty,
    on_progress: Callable[[int, int], None] | None = None,
    on_error: Callable[[str, str, str, Exception], None] | None = None,
) -> int:
    """단일 물건 하나의 법정동만 대상으로 MOLIT 실거래를 수집한다.

    대량 배치(ingest_molit에 지역 목록 전체를 넘기는 방식) 대비 호출 수를
    지역 1개분(건물유형×기간)으로 좁혀, 물건 하나만 분석할 때 비용/시간을 줄인다.
    """
    if not prop.lawd_cd:
        return 0
    return ingest_molit(session, [prop.lawd_cd], on_progress=on_progress, on_error=on_error)


# ---------------------------------------------------------------------------
# 3) 모델 학습
# ---------------------------------------------------------------------------


def train_model(session: Session, today: date | None = None) -> FairPriceModel:
    return FairPriceModel(today=today).fit(session)


# ---------------------------------------------------------------------------
# 4) 예측(보정 적용) + 저장
# ---------------------------------------------------------------------------


@dataclass
class PredictionResult:
    case_no: str
    raw: float
    correction: CorrectionResult
    final: float
    min_bid_price: int | None
    gap_vs_min_bid_pct: float | None  # (최저가 - 최종예측)/최종예측
    recommend_low: float  # 추천 입찰가 하단 (최종의 90%)
    recommend_high: float  # 추천 입찰가 상단 (최종의 100%)


def _prop_to_dict(p: AuctionProperty) -> dict:
    return {
        "case_no": p.case_no,
        "region_sigungu": p.region_sigungu,
        "lawd_cd": p.lawd_cd,
        "building_type": p.building_type,
        "built_year": p.built_year,
        "exclusive_area": p.exclusive_area,
        "land_area": p.land_area,
        "floor": p.floor,
        "total_floor": p.total_floor,
        "failed_count": p.failed_count,
        "appraisal_price": p.appraisal_price,
        "min_bid_price": p.min_bid_price,
        "rights_analysis_note": p.rights_analysis_note,
    }


def predict_property(
    session: Session,
    prop,
    model: FairPriceModel,
    mode: str = "pct",
    store: bool = True,
) -> PredictionResult:
    """단일 물건 예측: raw 적정가 → 최신 correction 적용 → 최종가."""
    data = _prop_to_dict(prop) if isinstance(prop, AuctionProperty) else dict(prop)

    raw = predict_fair_price(data, session=session, model=model)
    corr = get_correction(session, region=data.get("region_sigungu"), mode=mode)
    final = apply_correction(raw, corr.value, mode)

    min_bid = data.get("min_bid_price")
    gap_vs_min = ((min_bid - final) / final) if (min_bid and final) else None

    result = PredictionResult(
        case_no=data["case_no"],
        raw=raw,
        correction=corr,
        final=final,
        min_bid_price=min_bid,
        gap_vs_min_bid_pct=gap_vs_min,
        recommend_low=final * 0.90,
        recommend_high=final * 1.00,
    )

    if store:
        session.add(
            Prediction(
                case_no=data["case_no"],
                predicted_price_raw=raw,
                correction_mode=mode,
                correction_used=corr.value,
                correction_group=f"{corr.group_type}:{corr.group_key or ''}",
                final_predicted_price=final,
                model_version=model.model_version,
            )
        )
        session.flush()
    return result


# ---------------------------------------------------------------------------
# 5) 낙찰 완료 건으로 calibration 갱신
# ---------------------------------------------------------------------------


def backfill_calibration(
    session: Session, model: FairPriceModel, mode: str = "pct"
) -> int:
    """낙찰 완료 물건 각각에 대해 raw 예측 vs 실제 낙찰가 격차를 calibration_log에 기록.

    주의: gap은 '보정 전(raw)' 예측 대비로 계산해야 한다(요청서 4.1). 그래야 correction이
    순수 편향을 추정한다. 여기서는 예측을 새로 계산하되 correction을 적용하지 않은 raw를 사용.
    """
    sold = list(
        session.scalars(
            select(AuctionProperty).where(
                AuctionProperty.sale_status == "낙찰",
                AuctionProperty.winning_bid_price.is_not(None),
            )
        )
    )
    count = 0
    for p in sold:
        data = _prop_to_dict(p)
        raw = predict_fair_price(data, session=session, model=model)
        if raw <= 0:
            continue
        update_calibration(
            session,
            case_no=p.case_no,
            predicted_price=raw,
            actual_price=float(p.winning_bid_price),
            region=p.region_sigungu,
            exclusive_area=p.exclusive_area,
        )
        count += 1
    recompute_corrections(session)
    return count


# ---------------------------------------------------------------------------
# 오케스트레이션
# ---------------------------------------------------------------------------


@dataclass
class RunReport:
    ingest: IngestStats
    molit_inserted: int
    model: FairPriceModel
    calibrated: int


def run_full(
    session: Session,
    source: AuctionSource,
    mode: str = "pct",
    today: date | None = None,
    ingest_molit_data: bool = True,
    on_molit_progress: Callable[[int, int], None] | None = None,
    molit_use_sample: bool | None = None,
) -> RunReport:
    """전체 파이프라인 1회 실행.

    molit_use_sample=True로 넘기면 MOLIT_SERVICE_KEY가 있어도 실제 API를 호출하지 않고
    오프라인 샘플만 사용한다 (배치/대량 실행에서 실 API 비용·시간을 피하고 싶을 때).
    """
    ingest = ingest_auctions(session, source, apply_filter=True, today=today)

    molit_inserted = 0
    if ingest_molit_data:
        lawds = sorted(
            {
                p.lawd_cd
                for p in session.scalars(select(AuctionProperty))
                if p.lawd_cd
            }
        )
        if lawds:
            molit_inserted = ingest_molit(
                session, lawds, use_sample=molit_use_sample, on_progress=on_molit_progress
            )

    model = train_model(session, today=today)
    calibrated = backfill_calibration(session, model, mode=mode)
    return RunReport(ingest=ingest, molit_inserted=molit_inserted, model=model, calibrated=calibrated)
