"""낙찰 완료 물건으로 walk-forward 백테스트 → 그래프 PNG 생성 + 요약 출력.

예)
  python scripts/backtest.py                          # 전체 낙찰건, global 보정
  python scripts/backtest.py --grouping region        # 지역별 보정
  python scripts/backtest.py --start 2025-07-21       # 1년 전부터
  python scripts/backtest.py --mode abs               # 절대금액 보정
  python scripts/backtest.py --no-open                # PNG 자동 열기 끄기
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 한글 폰트 (macOS)
for _f in ("AppleGothic", "NanumGothic"):
    try:
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

from auction_predictor.backtest import run_backtest
from auction_predictor.db import init_db, session_scope
from auction_predictor.pipeline import train_model


def _rolling(vals: list[float], w: int) -> list[float]:
    w = max(1, min(w, len(vals)))
    out = []
    for i in range(len(vals)):
        lo = max(0, i - w + 1)
        out.append(sum(vals[lo : i + 1]) / (i - lo + 1))
    return out


def make_chart(report, out_path: Path) -> None:
    steps = report.steps
    x = [s.idx for s in steps]
    err_corr = [s.err_pct_corrected * 100 for s in steps]
    err_raw = [s.err_pct_raw * 100 for s in steps]
    corr_track = [s.correction_used * 100 for s in steps] if report.mode == "pct" else [s.correction_used for s in steps]
    w = max(3, len(steps) // 8)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    # (상단) 예측 오차 % : 보정 전 vs 보정 후
    ax1.axhline(0, color="black", lw=0.8)
    ax1.scatter(x, err_raw, s=18, color="#d62728", alpha=0.30, label="보정 전 오차(개별)")
    ax1.scatter(x, err_corr, s=22, color="#1f77b4", alpha=0.55, label="보정 후 오차(개별)")
    ax1.plot(x, _rolling(err_raw, w), color="#d62728", lw=2, ls="--", label=f"보정 전 오차(이동평균{w})")
    ax1.plot(x, _rolling(err_corr, w), color="#1f77b4", lw=2.5, label=f"보정 후 오차(이동평균{w})")
    ax1.set_ylabel("예측 오차 %  =(예측-실제)/실제")
    ax1.set_title(
        f"Walk-forward 백테스트 · 예측가 vs 실제 낙찰가 오차\n"
        f"보정 전 MAPE {report.mape_raw:.1%}  →  보정 후 MAPE {report.mape_corrected:.1%}  "
        f"(오차 {report.mae_pct_improvement:+.0f}% 개선)",
        fontsize=12,
    )
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(alpha=0.25)

    # (하단) 보정치가 학습되며 수렴하는 추이
    ax2.plot(x, corr_track, color="#2ca02c", lw=2, marker="o", ms=3)
    ax2.axhline(
        report.final_correction_global * (100 if report.mode == "pct" else 1),
        color="#2ca02c", ls=":", lw=1.5,
        label=f"최종 보정치 {report.final_correction_global:+.2%}" if report.mode == "pct"
        else f"최종 보정치 {report.final_correction_global:+,.0f}원",
    )
    ax2.set_ylabel("적용된 보정치 " + ("%" if report.mode == "pct" else "원"))
    ax2.set_xlabel("매물 순번 (매각기일 순, 시간 →)")
    ax2.set_title("누적 학습에 따른 보정치 수렴 (과적합 감지용)", fontsize=11)
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pct", choices=["pct", "abs"])
    ap.add_argument("--grouping", default="global", choices=["global", "region"])
    ap.add_argument("--start", default=None, help="시작 매각기일 YYYY-MM-DD (예: 1년전)")
    ap.add_argument("--min-samples", type=int, default=None)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    start = date.fromisoformat(args.start) if args.start else None

    init_db()
    with session_scope() as s:
        model = train_model(s)
        report = run_backtest(
            s, model, mode=args.mode, grouping=args.grouping,
            min_samples=args.min_samples, start_date=start,
        )

    if not report.steps:
        print("낙찰 완료 물건이 없습니다. 먼저 scripts/run_pipeline.py 로 데이터를 적재하세요.")
        return

    print(report.summary())

    out = Path(__file__).resolve().parents[1] / "data" / "backtest.png"
    make_chart(report, out)
    print(f"\n[그래프 저장] {out}")
    print("\n[안내] 백테스트 결과는 투자 참고용이며 법적 효력이 없습니다.")

    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(out)], check=False)


if __name__ == "__main__":
    main()
