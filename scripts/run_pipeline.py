"""파이프라인 수동 실행 CLI.

예)
  python scripts/run_pipeline.py --source sample          # 오프라인 샘플로 전체 실행
  python scripts/run_pipeline.py --source sample --mode abs
  python scripts/run_pipeline.py --predict-only           # 진행중 물건만 예측 출력

추후 cron/APScheduler로 이 스크립트를 일 1회 호출하면 자동화된다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import select

from auction_predictor.calibration import latest_corrections
from auction_predictor.db import AuctionProperty, init_db, session_scope
from auction_predictor.pipeline import predict_property, run_full, train_model
from auction_predictor.scraping import SampleAuctionSource


def _fmt(won: float | None) -> str:
    if won is None:
        return "-"
    return f"{won/1e8:.2f}억" if won >= 1e8 else f"{won/1e4:,.0f}만"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="sample", choices=["sample"], help="데이터 소스")
    ap.add_argument("--mode", default="pct", choices=["pct", "abs"], help="보정 모드")
    ap.add_argument("--n", type=int, default=120, help="샘플 물건 수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict-only", action="store_true", help="수집/보정 없이 예측만")
    args = ap.parse_args()

    init_db()
    with session_scope() as session:
        if not args.predict_only:
            source = SampleAuctionSource(n=args.n, seed=args.seed)
            report = run_full(session, source, mode=args.mode)
            print("=== 수집/필터 ===")
            print(f"  fetched={report.ingest.fetched} kept={report.ingest.kept} "
                  f"inserted={report.ingest.inserted} updated={report.ingest.updated}")
            for reason, cnt in report.ingest.skipped_reasons.items():
                print(f"    - 제외 {cnt:>3}건: {reason}")
            print(f"=== 실거래가 수집: {report.molit_inserted}건 신규 ===")
            print(f"=== 모델: stage={report.model.stage} n_train={report.model.n_train} "
                  f"cv_rmse={report.model.cv_rmse} ===")
            print(f"=== 보정: {report.calibrated}건 낙찰 데이터로 calibration 갱신 ===")

        # 보정치 현황
        print("\n=== 현재 correction 스냅샷 ===")
        for key, ch in sorted(latest_corrections(session).items()):
            print(f"  {key:<28} pct={ch.correction_pct:+.4f} abs={_fmt(ch.correction_abs):>8} n={ch.n_samples}")

        # 진행중 물건 예측
        model = train_model(session)
        ongoing = list(
            session.scalars(
                select(AuctionProperty).where(AuctionProperty.sale_status == "진행중")
            )
        )
        print(f"\n=== 진행중 물건 예측 ({len(ongoing)}건) ===")
        print(f"{'사건번호':<14}{'지역':<18}{'전용㎡':>7}{'유찰':>4}"
              f"{'raw':>10}{'최종':>10}{'최저가':>10}{'추천입찰':>16}")
        for p in ongoing[:25]:
            r = predict_property(session, p, model, mode=args.mode, store=False)
            rec = f"{_fmt(r.recommend_low)}~{_fmt(r.recommend_high)}"
            print(f"{p.case_no:<14}{(p.region_sigungu or '')[:16]:<18}"
                  f"{p.exclusive_area or 0:>7.1f}{p.failed_count:>4}"
                  f"{_fmt(r.raw):>10}{_fmt(r.final):>10}{_fmt(p.min_bid_price):>10}{rec:>16}")

    print("\n[안내] 예측치는 투자 참고용이며 법적 효력이 없습니다.")


if __name__ == "__main__":
    main()
