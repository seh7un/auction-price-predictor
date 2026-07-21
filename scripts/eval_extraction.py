"""권리분석 추출(NER) 정확도 평가 — 정답(ground truth) 대비.

샘플 raw_records JSON에는 정답(_true_market, _true_effective, _assumed_deposit)이 있다
(모델엔 비노출). 추출기가 뽑은 인수보증금·haircut으로 유효가치를 복원해 정답과 비교한다.

    python scripts/eval_extraction.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import select

from auction_predictor.db import init_db, session_scope
from auction_predictor.db.models import RawRecord
from auction_predictor.extraction import RuleBasedExtractor
from auction_predictor.risk import effective_value


def main() -> None:
    init_db()
    extractor = RuleBasedExtractor()
    with session_scope() as s:
        raws = [
            json.loads(r.raw_content)
            for r in s.scalars(select(RawRecord))
            if "_true_effective" in r.raw_content
        ]

    if not raws:
        print("정답이 있는 raw_records가 없습니다. run_pipeline을 먼저 실행하세요.")
        return

    dep_exact = dep_total = 0
    eff_errors = []
    review = 0
    detected = {}
    for d in raws:
        note = d.get("rights_analysis_note")
        true_market = d["_true_market"]
        true_eff = d["_true_effective"]
        true_dep = d.get("_assumed_deposit", 0)

        ex = extractor.extract(note)
        risk = ex.to_risk()

        # 인수보증금 정확도(정답에 보증금이 있는 건 대상)
        if true_dep > 0:
            dep_total += 1
            if risk.assumed_deposit == true_dep:
                dep_exact += 1

        # 유효가치 복원 오차
        recon = effective_value(true_market, risk)
        eff_errors.append(abs(recon - true_eff) / true_market)

        if risk.needs_review:
            review += 1
        for e in ex.entities:
            detected[e.type] = detected.get(e.type, 0) + 1

    n = len(raws)
    print(f"평가 대상 {n}건 (규칙기반 추출기)\n")
    print(f"인수보증금 금액 정확도 : {dep_exact}/{dep_total} ({(dep_exact/dep_total if dep_total else 0):.0%})")
    print(f"유효가치 복원 평균오차 : {st.mean(eff_errors):.2%} (0%면 완벽)")
    print(f"사람 검토 라우팅 비율  : {review}/{n} ({review/n:.0%})")
    print("\n검출된 엔티티 분포:")
    for t, c in sorted(detected.items(), key=lambda kv: -kv[1]):
        print(f"  {t:<26} {c}")
    print("\n※ 유효가치 복원오차는 '추출 품질 → 과매수 방지 효과'의 대리지표입니다.")


if __name__ == "__main__":
    main()
