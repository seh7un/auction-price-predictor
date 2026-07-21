"""전략 비교 백테스트 — 정답(ground truth) 유효가치로 '실현수익'을 평가.

낙찰 완료 물건에 대해 각 전략의 추천 입찰가로 1차가격 경매를 시뮬레이션:
  - 낙찰(우리 입찰가 ≥ 실제 낙찰가)하면 우리 입찰가를 지불.
  - 실현수익 = 진짜_유효가치 − 우리입찰가×(1+비용).  ← 정답 유효가치로 정직하게 평가
정답 유효가치(_true_effective)는 샘플 raw_records JSON에만 있고 모델엔 노출되지 않는다.

    python scripts/eval_strategies.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import select

from auction_predictor.bidding import recommend_bid
from auction_predictor.db import AuctionProperty, init_db, session_scope
from auction_predictor.db.models import RawRecord
from auction_predictor.discount import DiscountModel
from auction_predictor.pipeline import train_model


def _truth_map(session) -> dict[str, dict]:
    out = {}
    for r in session.scalars(select(RawRecord)):
        try:
            d = json.loads(r.raw_content)
        except Exception:
            continue
        if "_true_effective" in d:
            out[r.case_no] = d
    return out


def evaluate(session, model, sold, truth, **kw) -> dict:
    n_bid = wins = 0
    realized = []  # 실현수익률 (정답 유효가치 대비)
    losses = 0  # 실제로 손해 본(실현수익<0) 낙찰 건수
    total = 0.0
    for p in sold:
        rec = recommend_bid(session, p, model, **kw)
        if not rec.do_bid:
            continue
        n_bid += 1
        actual = p.winning_bid_price
        if rec.optimal_bid >= actual:  # 낙찰 → 내 입찰가 지불(첫가격)
            wins += 1
            true_eff = truth.get(p.case_no, {}).get("_true_effective")
            if true_eff is None:
                continue
            profit = true_eff - rec.optimal_bid * (1 + rec.cost_rate)
            realized.append(profit / true_eff if true_eff else 0.0)
            total += profit
            if profit < 0:
                losses += 1
    return {
        "bids": n_bid,
        "wins": wins,
        "win_rate": wins / n_bid if n_bid else 0.0,
        "avg_realized_margin": st.mean(realized) if realized else 0.0,
        "loss_deals": losses,  # '싸게 산 줄 알았는데 손해' 건수
        "total_profit": total,
    }


def main() -> None:
    init_db()
    with session_scope() as s:
        truth = _truth_map(s)
        model = train_model(s)
        dm = DiscountModel().fit(s, model)
        sold = list(
            s.scalars(select(AuctionProperty).where(AuctionProperty.sale_status == "낙찰"))
        )
        print(f"정답 보유 {len(truth)}건 · 낙찰 {len(sold)}건 · 할인모델 stage={dm.stage}(n={dm.n_train})\n")

        configs = [
            ("① 레거시(리스크 무시, 안전마진20%)", dict(min_margin_rate=0.20)),
            ("② +2단계 할인·리스크 반영", dict(min_margin_rate=0.20, discount_model=dm)),
            ("③ ②+보수적 시세 q=0.35", dict(min_margin_rate=0.20, discount_model=dm, value_quantile=0.35)),
        ]
        hdr = f"{'전략':<34}{'입찰':>5}{'낙찰':>5}{'승률':>6}{'실현마진율':>10}{'손해건':>7}{'총수익':>9}"
        print(hdr)
        for name, kw in configs:
            r = evaluate(s, model, sold, truth, **kw)
            print(f"{name:<34}{r['bids']:>5}{r['wins']:>5}{r['win_rate']:>6.0%}"
                  f"{r['avg_realized_margin']:>10.0%}{r['loss_deals']:>7}{r['total_profit']/1e8:>7.1f}억")
        print("\n실현마진율/손해건은 '정답 유효가치'로 평가 — 리스크 반영이 과매수(손해)를 줄이는지 확인.")


if __name__ == "__main__":
    main()
