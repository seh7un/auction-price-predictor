"""권리분석 추출 백엔드 검증 — 골든셋(사람 라벨) 대비 규칙기반 vs LLM 비교.

골든셋(sample_data/golden_rights.json)은 규칙기반이 실패하기 쉬운 실전 스타일 표현을
사람이 라벨링한 것이다(부정 표현, 보증금 키워드 없음, 복수 임차인, 부분 인수, 유치권 배제 등).

    python scripts/validate_llm_extraction.py            # 키 있으면 LLM 포함
    python scripts/validate_llm_extraction.py --rule-only # 규칙기반만

지표: 불리언 항목 micro P/R/F1, 인수보증금 정확도/MAE, 레코드 완전일치율.
LLM 백엔드는 ANTHROPIC_API_KEY가 있을 때만 호출한다(오프라인/키 없으면 자동 skip).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from auction_predictor.extraction import (
    ASSUMED_DEPOSIT,
    ILLEGAL_BUILDING,
    LAND_RIGHT_UNREGISTERED,
    LIEN,
    NO_TENANT,
    OPPOSING_TENANT,
    SENIOR_CLAIM,
    SHARE_SALE,
    STATUTORY_SUPERFICIES,
    LLMExtractor,
    RightsExtraction,
    RuleBasedExtractor,
)

GOLDEN = Path(__file__).resolve().parents[1] / "sample_data" / "golden_rights.json"

BOOL_FIELDS = [
    "no_tenant", "opposing_tenant", "senior_claim", "lien",
    "statutory_superficies", "share_sale", "illegal_building", "land_right_unregistered",
]
_TYPE_OF = {
    "no_tenant": NO_TENANT, "opposing_tenant": OPPOSING_TENANT, "senior_claim": SENIOR_CLAIM,
    "lien": LIEN, "statutory_superficies": STATUTORY_SUPERFICIES, "share_sale": SHARE_SALE,
    "illegal_building": ILLEGAL_BUILDING, "land_right_unregistered": LAND_RIGHT_UNREGISTERED,
}


def to_pred(ex: RightsExtraction) -> dict:
    p = {f: ex.has(_TYPE_OF[f]) for f in BOOL_FIELDS}
    p["assumed_deposit_won"] = ex.assumed_deposit()
    return p


def score(preds: list[dict], golds: list[dict]) -> dict:
    tp = fp = fn = 0
    for pred, gold in zip(preds, golds):
        for f in BOOL_FIELDS:
            g, pv = bool(gold[f]), bool(pred[f])
            tp += g and pv
            fp += pv and not g
            fn += g and not pv
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    dep_items = [(p, g) for p, g in zip(preds, golds) if g["assumed_deposit_won"] > 0]
    dep_exact = sum(1 for p, g in dep_items if p["assumed_deposit_won"] == g["assumed_deposit_won"])
    dep_mae = (
        sum(abs(p["assumed_deposit_won"] - g["assumed_deposit_won"]) for p, g in dep_items) / len(dep_items)
        if dep_items else 0.0
    )
    # 인수 없음(gold=0)인데 금액을 잡은 오탐
    false_dep = sum(1 for p, g in zip(preds, golds) if g["assumed_deposit_won"] == 0 and p["assumed_deposit_won"] > 0)

    exact_records = sum(
        1 for p, g in zip(preds, golds)
        if all(bool(p[f]) == bool(g[f]) for f in BOOL_FIELDS) and p["assumed_deposit_won"] == g["assumed_deposit_won"]
    )
    return {
        "precision": prec, "recall": rec, "f1": f1,
        "dep_exact": dep_exact, "dep_total": len(dep_items), "dep_mae": dep_mae,
        "false_deposit": false_dep, "exact_records": exact_records, "n": len(golds),
    }


def _print(name: str, m: dict) -> None:
    print(f"\n[{name}]")
    print(f"  불리언 micro  P={m['precision']:.2f}  R={m['recall']:.2f}  F1={m['f1']:.2f}")
    print(f"  인수보증금    정확 {m['dep_exact']}/{m['dep_total']}  MAE {m['dep_mae']/1e4:,.0f}만  오탐 {m['false_deposit']}")
    print(f"  레코드 완전일치 {m['exact_records']}/{m['n']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule-only", action="store_true")
    ap.add_argument("--model", default="claude-opus-4-8")
    args = ap.parse_args()

    items = json.loads(GOLDEN.read_text())
    notes = [it["note"] for it in items]
    golds = [it["gold"] for it in items]
    print(f"골든셋 {len(items)}건 (규칙기반이 어려워하는 실전 스타일)")

    rule = RuleBasedExtractor()
    rule_preds = [to_pred(rule.extract(n)) for n in notes]
    _print("규칙기반", score(rule_preds, golds))

    has_key = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
    if args.rule_only or not has_key:
        if not has_key:
            print("\n[LLM] ANTHROPIC_API_KEY 없음 → LLM 백엔드 검증 skip.")
            print("      키 설정 후 다시 실행하면 규칙기반과 나란히 비교됩니다.")
        return

    print(f"\n[LLM] {args.model} 호출 중... ({len(notes)}건)")
    llm = LLMExtractor(model=args.model)
    llm_preds, errors = [], 0
    for i, n in enumerate(notes):
        try:
            llm_preds.append(to_pred(llm.extract(n)))
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"  [{i}] 호출 실패: {type(e).__name__}: {str(e)[:80]}")
            llm_preds.append({f: False for f in BOOL_FIELDS} | {"assumed_deposit_won": 0})
    if errors:
        print(f"  ({errors}건 실패 — 아래 지표는 실패건 포함)")
    _print("LLM", score(llm_preds, golds))

    # 항목별 불일치 상세 (규칙 or LLM이 틀린 곳)
    print("\n=== 항목별 정답 대비 (R=규칙 L=LLM, ✓정답 ✗오답) ===")
    for i, (n, g) in enumerate(zip(notes, golds)):
        rp, lp = rule_preds[i], llm_preds[i]
        rok = all(bool(rp[f]) == bool(g[f]) for f in BOOL_FIELDS) and rp["assumed_deposit_won"] == g["assumed_deposit_won"]
        lok = all(bool(lp[f]) == bool(g[f]) for f in BOOL_FIELDS) and lp["assumed_deposit_won"] == g["assumed_deposit_won"]
        if rok and lok:
            continue
        print(f"  [{i}] R={'✓' if rok else '✗'} L={'✓' if lok else '✗'}  {items[i]['note_en']}")
        if not rok:
            print(f"       규칙: dep={rp['assumed_deposit_won']//10000}만 " + " ".join(f for f in BOOL_FIELDS if rp[f]))
        if not lok:
            print(f"       LLM : dep={lp['assumed_deposit_won']//10000}만 " + " ".join(f for f in BOOL_FIELDS if lp[f]))
        print(f"       정답: dep={g['assumed_deposit_won']//10000}만 " + " ".join(f for f in BOOL_FIELDS if g[f]))


if __name__ == "__main__":
    main()
