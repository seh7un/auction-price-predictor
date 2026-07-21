"""Streamlit 대시보드.

실행:
    streamlit run app/streamlit_app.py

탭:
  1) 신규 물건 예측  — 필터링된 빌라, raw/최종 예측가, 최저가 대비 괴리율, 추천 입찰가
  2) Calibration 현황 — 누적 표본, 그룹별 correction, 예측오차 추이 그래프
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import select

from auction_predictor.backtest import run_backtest
from auction_predictor.bidding import recommend_bid
from auction_predictor.calibration import latest_corrections
from auction_predictor.discount import DiscountModel
from auction_predictor.extraction import LLMExtractor, RuleBasedExtractor, set_default_extractor
from auction_predictor.risk import parse_rights
from auction_predictor.config import settings
from auction_predictor.db import AuctionProperty, CalibrationLog, CorrectionHistory, init_db, session_scope
from auction_predictor.pipeline import (
    ingest_molit_for_property,
    predict_property,
    run_full,
    train_model,
    upsert_property,
)
from auction_predictor.scraping import SampleAuctionSource

st.set_page_config(page_title="신축 빌라 경매 적정가 예측", layout="wide")

init_db()

st.title("🏠 신축 빌라 경매 낙찰가 예측 + 자기보정")
st.caption(
    f"준공 {settings.max_building_age_years}년 이하 빌라(다세대/연립) · "
    f"준공 컷오프 {settings.built_year_cutoff()}년 이상"
)
st.warning("⚠️ 본 예측치는 **투자 참고용**이며 법적 효력이 없습니다. 실제 입찰 판단의 책임은 이용자에게 있습니다.", icon="⚠️")

# ---------------- 사이드바: 데이터 적재 ----------------
with st.sidebar:
    st.header("데이터")
    mode = st.radio("보정 모드", ["pct", "abs"], horizontal=True)
    n = st.slider("샘플 물건 수", 50, 400, 120, step=10)
    seed = st.number_input("seed", value=42, step=1)
    if st.button("🔄 샘플로 파이프라인 실행", use_container_width=True):
        progress_bar = st.progress(0.0, text="수집 · 필터링 중...")

        def _on_molit_progress(done: int, total: int) -> None:
            progress_bar.progress(
                done / total if total else 1.0,
                text=f"국토부 실거래 조회 중... ({done}/{total})",
            )

        with session_scope() as s:
            report = run_full(
                s,
                SampleAuctionSource(n=int(n), seed=int(seed)),
                mode=mode,
                on_molit_progress=_on_molit_progress,
                molit_use_sample=True,  # MOLIT 실 API는 '단건 분석' 탭 전용. 배치는 항상 오프라인 샘플.
            )
        progress_bar.progress(1.0, text="완료")
        st.success(
            f"수집 {report.ingest.fetched} · 통과 {report.ingest.kept} · "
            f"실거래 {report.molit_inserted} · 보정 {report.calibrated}건 "
            f"(모델 {report.model.stage}, n_train={report.model.n_train})"
        )
    st.caption("ℹ️ 여기(배치 실행)는 `MOLIT_SERVICE_KEY`가 있어도 항상 오프라인 샘플만 사용합니다.")
    st.divider()
    st.subheader("🧠 권리분석 추출 엔진 (단건 분석 탭 전용)")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    use_llm = st.toggle(
        "LLM(Claude) 추출 사용",
        value=has_key,
        disabled=not has_key,
        help="🔍 단건 분석 탭에서만 적용됩니다. '신규 물건 예측' 탭과 배치 실행은 이 토글과 무관하게 "
        "항상 규칙기반만 사용해 비용을 발생시키지 않습니다. 키는 .env의 ANTHROPIC_API_KEY로 설정합니다.",
    )
    if use_llm:
        llm_model = st.text_input("모델", value="claude-opus-4-8")
        set_default_extractor(LLMExtractor(model=llm_model.strip() or "claude-opus-4-8"))
        st.success("LLM(Claude) 추출 활성화됨 (단건 분석 탭에서만)")
    else:
        set_default_extractor(RuleBasedExtractor())
        if not has_key:
            st.caption("`.env`에 ANTHROPIC_API_KEY가 없어 규칙기반만 사용 가능합니다.")
        else:
            st.caption("현재 **규칙기반** 추출 사용 중.")

    st.divider()
    st.caption(
        "실데이터: `MOLIT_SERVICE_KEY` 환경변수로 국토부 실거래가 API 연동(단건 분석 탭에서만 실호출), "
        "경매 소스는 약관/robots 확인 후 `CourtAuctionSource` 구현."
    )


def _won(v):
    if v is None:
        return "-"
    return f"{v/1e8:.2f}억" if v >= 1e8 else f"{v/1e4:,.0f}만"


tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 신규 물건 예측", "📈 Calibration 현황", "🔬 백테스팅", "🔍 단건 분석(경매번호)"]
)

# ---------------- 탭1: 신규 물건 예측 ----------------
with tab1:
    cc1, cc2, cc3, cc4 = st.columns([2, 2, 2, 2])
    include_sold = cc1.checkbox(
        "실제 낙찰 결과와 비교",
        value=True,
        help="이미 낙찰된 물건도 함께 예측하고, 우리 최적 입찰가로 이겼을지·실현마진을 검증합니다.",
    )
    objective = cc2.radio(
        "목적함수", ["ev", "roi"], horizontal=True,
        format_func=lambda x: {"ev": "총수익(EV)", "roi": "수익률(ROI)"}[x],
        help="EV=총 기대수익 최대(공격적), ROI=자본수익률 최대(더 낮게 입찰)",
    )
    cost_rate = cc3.slider("부대비용률", 0.0, 0.15, float(settings.bid_cost_rate), step=0.01,
                           help="취득세·명도·등기 등. 낙찰가 대비 근사.")
    min_margin = cc4.slider(
        "안전마진(시세 대비 최소 마진율)", 0.0, 0.40, float(settings.bid_min_margin_rate), step=0.01,
        help="이 마진율을 못 채우는 물건은 입찰하지 않음. 높일수록 '싸게만' 삽니다(과매수 방지).",
    )
    d1, d2 = st.columns([2, 3])
    use_advanced = d1.checkbox(
        "리스크·2단계 할인모델 적용", value=True,
        help="권리분석 리스크(인수보증금·유치권)를 시세에서 차감하고, 유효가치×할인율로 기대낙찰가를 추정합니다.",
    )
    value_q = d2.slider(
        "보수적 시세 분위수(비대칭 손실 방지)", 0.1, 0.5, 0.35, step=0.05,
        help="0.5=중앙값(중립), 낮출수록 시세를 보수적으로 하향해 과매수 위험을 더 줄임.",
        disabled=not use_advanced,
    )
    st.caption(
        "⚠️ 한국 경매는 **1차가격(기일입찰)** → 낙찰 시 **내 입찰가를 그대로 지불**. "
        "‘리스크·2단계’를 켜면 인수보증금·유치권을 시세에서 빼 **과매수(마이너스 마진)** 를 막습니다."
    )

    # 이 탭은 물건 수가 많을 수 있어(최대 수백 건), LLM 토글과 무관하게 항상 규칙기반만 사용.
    # Claude 호출은 '단건 분석' 탭에서 지정한 물건 1건에 대해서만 일어난다.
    _tab1_extractor = RuleBasedExtractor()

    with session_scope() as s:
        model = train_model(s)
        disc_model = DiscountModel().fit(s, model) if use_advanced else None
        statuses = ["진행중", "낙찰"] if include_sold else ["진행중"]
        props = list(
            s.scalars(
                select(AuctionProperty)
                .where(AuctionProperty.sale_status.in_(statuses))
                .order_by(AuctionProperty.sale_status.desc(), AuctionProperty.case_no)
            )
        )
        rows = []
        for p in props:
            r = predict_property(s, p, model, mode=mode, store=False)
            bid = recommend_bid(s, p, model, mode=mode, cost_rate=cost_rate,
                                objective=objective, min_margin_rate=min_margin,
                                discount_model=disc_model,
                                value_quantile=(value_q if use_advanced else None),
                                extractor=_tab1_extractor)
            risk = parse_rights(p.rights_analysis_note, extractor=_tab1_extractor)
            if risk.assumed_deposit:
                risk_label = f"🔴 인수 {_won(risk.assumed_deposit)}"
            elif risk.uncertainty_haircut > 0:
                risk_label = f"🟠 haircut {risk.uncertainty_haircut:.0%}"
            else:
                risk_label = "🟢 없음"
            if risk.needs_review:
                risk_label += " ⚠️검토"
            actual = p.winning_bid_price
            realized = None
            if p.sale_status == "낙찰" and actual:
                if not bid.do_bid:
                    verdict = "⚪ 미입찰(보류)"
                elif bid.optimal_bid >= actual:  # 낙찰: 내 입찰가 지불
                    realized = (bid.value - bid.optimal_bid * (1 + cost_rate)) / bid.value if bid.value else 0
                    verdict = f"✅ 낙찰 (실현마진 {realized:+.0%})"
                else:
                    verdict = f"❌ 패찰 (실제 {_won(actual)})"
            else:
                verdict = "⏳ 진행중(미확정)"
            rows.append(
                {
                    "상태": p.sale_status,
                    "사건번호": p.case_no,
                    "지역": p.region_sigungu,
                    "전용㎡": p.exclusive_area,
                    "유찰": p.failed_count,
                    "시세 V": r.raw,
                    "리스크": risk_label,
                    "유효가치": bid.value,
                    "기대낙찰 Ŵ": bid.w_hat,
                    "추천 입찰가": bid.optimal_bid,
                    "마진율": bid.margin_rate,
                    "낙찰확률": bid.win_prob,
                    "입찰판정": "🟢 입찰" if bid.do_bid else "🔴 보류",
                    "_actual": actual,
                    "_do_bid": bid.do_bid,
                    "_realized": realized,
                    "_bid": bid.optimal_bid,
                    "_review": risk.needs_review,
                    "낙찰 여부": verdict,
                }
            )

    if not rows:
        st.info("표시할 물건이 없습니다. 사이드바에서 '샘플로 파이프라인 실행'을 눌러 데이터를 적재하세요.")
    else:
        df = pd.DataFrame(rows)
        bid_df = df[df["_do_bid"]]
        sold_bid = df[(df["상태"] == "낙찰") & (df["_do_bid"])]
        won_df = sold_bid[sold_bid["_bid"] >= sold_bid["_actual"]]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("입찰 권장(🟢)", f"{len(bid_df)}건", help="안전마진을 충족하고 기대수익>0 인 물건")
        c2.metric("평균 낙찰확률", f"{bid_df['낙찰확률'].mean():.0%}" if len(bid_df) else "-")
        c3.metric("평균 목표 마진율", f"{bid_df['마진율'].mean():.0%}" if len(bid_df) else "-")
        if len(won_df):
            c4.metric("낙찰 시 평균 실현마진", f"{won_df['_realized'].mean():.0%}",
                      help="낙찰된 물건에서 (시세−내 입찰가−비용)/시세. 첫가격 지불 기준.")

        show = df.drop(columns=["_actual", "_do_bid", "_realized", "_bid", "_review"]).copy()
        for col in ["시세 V", "유효가치", "기대낙찰 Ŵ", "추천 입찰가"]:
            show[col] = show[col].map(_won)
        show["마진율"] = show["마진율"].map(lambda v: f"{v:.0%}")
        show["낙찰확률"] = show["낙찰확률"].map(lambda v: f"{v:.0%}")
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption(
            f"⚠️ 권리분석 **사람 검토 권장: {int(df['_review'].sum())}건** "
            "(유치권·법정지상권·지분·위반건축물 등 고위험, 또는 추출 신뢰도 낮음) — ‘리스크’ 열의 ⚠️검토 표시.  \n"
            "**유효가치** = 시세 − 인수보증금·불확실성 haircut(권리분석 NER). **기대낙찰 Ŵ** = 유효가치 × 할인율(2단계). "
            "🔴 리스크 큰 물건은 유효가치가 낮아 자동 보류/저가 입찰됩니다(과매수 방지). 권리분석 추출은 근사이며 검토 필수."
        )

# ---------------- 탭2: Calibration 현황 ----------------
with tab2:
    with session_scope() as s:
        calib = list(s.scalars(select(CalibrationLog)))
        latest = latest_corrections(s)
        hist = list(s.scalars(select(CorrectionHistory).order_by(CorrectionHistory.created_at)))

    if not calib:
        st.info("아직 낙찰(정답) 데이터가 없습니다. 파이프라인을 실행하세요.")
    else:
        c1, c2, c3 = st.columns(3)
        g = latest.get("global:")
        c1.metric("누적 calibration 표본", f"{len(calib)}건")
        if g:
            c2.metric("현재 global 보정치(%)", f"{g.correction_pct:+.2%}")
            c3.metric("현재 global 보정치(원)", _won(g.correction_abs))

        st.subheader("그룹별 최신 보정치")
        crows = [
            {
                "그룹": f"{ch.group_type}:{ch.group_key or '(전체)'}",
                "correction %": ch.correction_pct,
                "correction 원": ch.correction_abs,
                "표본수": ch.n_samples,
            }
            for ch in latest.values()
        ]
        st.dataframe(
            pd.DataFrame(crows).sort_values("그룹"), use_container_width=True, hide_index=True
        )

        st.subheader("예측 오차(gap_pct) 분포")
        gaps = pd.DataFrame({"gap_pct": [c.gap_pct for c in calib], "region": [c.region for c in calib]})
        st.altair_chart(
            alt.Chart(gaps).mark_bar().encode(
                alt.X("gap_pct:Q", bin=alt.Bin(maxbins=30), title="gap_pct = (낙찰가-예측)/예측"),
                alt.Y("count()", title="건수"),
            ),
            use_container_width=True,
        )

        if len(hist) > 1:
            st.subheader("보정치 수렴 추이 (과적합 감지용)")
            hdf = pd.DataFrame(
                [
                    {
                        "시각": ch.created_at,
                        "그룹": f"{ch.group_type}:{ch.group_key or '(전체)'}",
                        "correction_pct": ch.correction_pct,
                    }
                    for ch in hist
                ]
            )
            st.altair_chart(
                alt.Chart(hdf).mark_line(point=True).encode(
                    x="시각:T", y="correction_pct:Q", color="그룹:N"
                ),
                use_container_width=True,
            )
            st.caption("보정치가 시간이 지나며 안정적으로 수렴하면 정상. 계속 요동치면 표본 부족/과적합 신호.")

# ---------------- 탭3: 백테스팅 (walk-forward) ----------------
with tab3:
    st.markdown(
        "**낙찰 완료 물건만** 매각기일 순으로 하나씩: "
        "① 이전까지 배운 보정치로만 예측 → ② 실제 낙찰가와 오차 기록 → "
        "③ 그 격차를 보정에 반영 → 다음 물건. (미래 정보 미사용 = no lookahead)"
    )
    c1, c2 = st.columns(2)
    bt_mode = c1.radio("보정 모드", ["pct", "abs"], horizontal=True, key="bt_mode")
    bt_group = c2.radio("보정 그룹", ["global", "region"], horizontal=True, key="bt_group")

    with session_scope() as s:
        model = train_model(s)
        report = run_backtest(s, model, mode=bt_mode, grouping=bt_group)

    if not report.steps:
        st.info("낙찰(정답) 데이터가 없습니다. 사이드바에서 파이프라인을 실행하세요.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("백테스트 물건 수", f"{len(report.steps)}건")
        m2.metric("최종 보정치", f"{report.final_correction_global:+.2%}")
        m3.metric("보정 전 MAPE", f"{report.mape_raw:.1%}")
        m4.metric("보정 후 MAPE", f"{report.mape_corrected:.1%}", delta=f"{-report.mae_pct_improvement:.0f}% 오차")

        df = pd.DataFrame(
            [
                {
                    "순번": s_.idx,
                    "매각기일": s_.auction_date,
                    "지역": s_.region,
                    "보정 전 오차%": s_.err_pct_raw * 100,
                    "보정 후 오차%": s_.err_pct_corrected * 100,
                    "적용 보정치%": s_.correction_used * 100,
                }
                for s_ in report.steps
            ]
        )

        st.subheader("① 예측가 vs 실제 낙찰가 오차 (%) — 보정 전 vs 후")
        long = df.melt(
            id_vars=["순번"], value_vars=["보정 전 오차%", "보정 후 오차%"],
            var_name="종류", value_name="오차%",
        )
        pts = alt.Chart(long).mark_circle(opacity=0.35, size=30).encode(
            x=alt.X("순번:Q", title="매물 순번 (시간 →)"),
            y=alt.Y("오차%:Q", title="(예측-실제)/실제 %"),
            color=alt.Color("종류:N", scale=alt.Scale(domain=["보정 전 오차%", "보정 후 오차%"], range=["#d62728", "#1f77b4"])),
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="black").encode(y="y:Q")
        st.altair_chart((pts + zero).interactive(), use_container_width=True)
        st.caption("빨강(보정 전)은 한쪽으로 치우쳐 있고, 파랑(보정 후)은 0 주위로 모입니다 = 자기보정 효과.")

        st.subheader("② 누적 학습에 따른 보정치 수렴 (과적합 감지)")
        st.altair_chart(
            alt.Chart(df).mark_line(point=False, color="#2ca02c").encode(
                x=alt.X("순번:Q", title="매물 순번 (시간 →)"),
                y=alt.Y("적용 보정치%:Q", title="적용된 보정치 %"),
            ),
            use_container_width=True,
        )

        if report.final_correction_by_region:
            st.subheader("지역별 최종 보정치")
            st.dataframe(
                pd.DataFrame(
                    [{"지역": r, "보정치%": f"{c:+.2%}"} for r, c in sorted(report.final_correction_by_region.items())]
                ),
                use_container_width=True, hide_index=True,
            )

        with st.expander("상세 스텝 데이터 보기"):
            st.dataframe(df, use_container_width=True, hide_index=True)

# ---------------- 탭4: 단건 분석(경매번호 하나만) ----------------
with tab4:
    st.caption(
        "경매번호(사건번호) 하나만 지정해서 MOLIT·LLM 두 API를 **그 물건 한정**으로만 호출합니다. "
        "사이드바의 대량 배치 실행보다 API 호출 수가 훨씬 적어 빠르고 저렴합니다. "
        "탭1의 목적함수/부대비용률/안전마진/리스크모델 설정을 그대로 사용합니다."
    )
    case_no_input = st.text_input("사건번호(경매번호)", placeholder="예: 2025타경12345")

    existing = None
    if case_no_input.strip():
        with session_scope() as s:
            existing = s.scalar(
                select(AuctionProperty).where(AuctionProperty.case_no == case_no_input.strip())
            )
        if existing:
            st.info("기존 DB에 있는 물건입니다. 아래 값이 자동으로 채워졌습니다(필요시 수정 가능).")

    _BUILDING_CHOICES = ["빌라", "다세대주택", "연립주택", "아파트"]
    with st.form("single_case_form"):
        st.write("DB에 없으면 아래 정보를 직접 입력하세요.")
        f1, f2, f3 = st.columns(3)
        region_sigungu = f1.text_input(
            "시군구", value=existing.region_sigungu if existing else ""
        )
        lawd_cd = f2.text_input(
            "법정동코드(5자리)", value=existing.lawd_cd if existing else "",
            help="MOLIT 실거래 조회에 필수. 예: 서울 강남구=11680",
        )
        building_type = f3.selectbox(
            "건물유형", _BUILDING_CHOICES,
            index=(
                _BUILDING_CHOICES.index(existing.building_type)
                if existing and existing.building_type in _BUILDING_CHOICES
                else 0
            ),
        )
        f4, f5, f6 = st.columns(3)
        built_year = f4.number_input(
            "건축년도", value=int(existing.built_year) if existing and existing.built_year else 2023, step=1
        )
        exclusive_area = f5.number_input(
            "전용면적(㎡)",
            value=float(existing.exclusive_area) if existing and existing.exclusive_area else 40.0,
            step=0.1,
        )
        floor = f6.number_input("층", value=int(existing.floor) if existing and existing.floor else 3, step=1)
        f7, f8 = st.columns(2)
        appraisal_price = f7.number_input(
            "감정가(원)",
            value=int(existing.appraisal_price) if existing and existing.appraisal_price else 300_000_000,
            step=1_000_000,
        )
        min_bid_price = f8.number_input(
            "최저입찰가(원)",
            value=int(existing.min_bid_price) if existing and existing.min_bid_price else 210_000_000,
            step=1_000_000,
        )
        rights_note = st.text_area(
            "권리분석 요약 텍스트", value=existing.rights_analysis_note or "",
            help="LLM(Claude) 추출이 켜져있으면 이 텍스트에서 인수보증금·유치권 등을 자동 추출합니다.",
        )
        submitted = st.form_submit_button("🔎 이 물건만 분석 실행", use_container_width=True)

    if submitted:
        if not case_no_input.strip():
            st.error("사건번호를 입력하세요.")
        elif not lawd_cd.strip():
            st.error("법정동코드(5자리)가 있어야 MOLIT 실거래 매칭이 가능합니다.")
        else:
            progress_bar = st.progress(0.0, text="이 물건의 지역만 국토부 실거래 조회 중...")

            def _on_single_progress(done: int, total: int) -> None:
                progress_bar.progress(
                    done / total if total else 1.0,
                    text=f"국토부 실거래 조회 중... ({done}/{total})",
                )

            with session_scope() as s:
                prop, _ = upsert_property(
                    s,
                    {
                        "case_no": case_no_input.strip(),
                        "region_sigungu": region_sigungu.strip() or None,
                        "lawd_cd": lawd_cd.strip(),
                        "building_type": building_type,
                        "built_year": int(built_year),
                        "exclusive_area": float(exclusive_area),
                        "floor": int(floor),
                        "appraisal_price": int(appraisal_price),
                        "min_bid_price": int(min_bid_price),
                        "rights_analysis_note": rights_note.strip() or None,
                        "sale_status": existing.sale_status if existing else "진행중",
                    },
                )
                molit_errors: list[str] = []

                def _on_single_error(lawd: str, building: str, ym: str, exc: Exception) -> None:
                    molit_errors.append(f"{building} {ym}: {exc}")

                inserted = ingest_molit_for_property(
                    s, prop, on_progress=_on_single_progress, on_error=_on_single_error
                )
                progress_bar.progress(1.0, text="완료")

                model = train_model(s)
                disc_model = DiscountModel().fit(s, model) if use_advanced else None
                r = predict_property(s, prop, model, mode=mode, store=False)
                bid = recommend_bid(
                    s, prop, model, mode=mode, cost_rate=cost_rate,
                    objective=objective, min_margin_rate=min_margin,
                    discount_model=disc_model,
                    value_quantile=(value_q if use_advanced else None),
                )
                risk = parse_rights(prop.rights_analysis_note)

            st.success(f"MOLIT 신규 실거래 {inserted}건 반영 · 모델 n_train={model.n_train}")
            if molit_errors:
                building_failed = sorted({e.split(" ", 1)[0] for e in molit_errors})
                st.warning(
                    f"⚠️ MOLIT 일부 호출 실패({', '.join(building_failed)}) — "
                    "해당 건물유형은 data.go.kr에서 활용신청/승인이 안 됐을 수 있습니다. "
                    "성공한 나머지 데이터로만 분석을 계속합니다."
                )
                with st.expander(f"실패 상세 ({len(molit_errors)}건)"):
                    for e in molit_errors:
                        st.text(e)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("시세 V", _won(r.raw))
            m2.metric("유효가치", _won(bid.value))
            m3.metric("추천 입찰가", _won(bid.optimal_bid))
            m4.metric("낙찰확률", f"{bid.win_prob:.0%}")

            if risk.assumed_deposit:
                st.warning(f"🔴 인수보증금 {_won(risk.assumed_deposit)}")
            elif risk.uncertainty_haircut > 0:
                st.warning(f"🟠 불확실성 haircut {risk.uncertainty_haircut:.0%}")
            else:
                st.success("🟢 권리분석 리스크 없음")
            if risk.needs_review:
                st.error("⚠️ 사람 검토 권장 (추출 신뢰도 낮음 또는 고위험 항목)")

            st.caption(
                f"입찰판정: {'🟢 입찰' if bid.do_bid else '🔴 보류'} · "
                f"마진율 {bid.margin_rate:.0%} · 최저가 대비 괴리 "
                f"{((min_bid_price - r.final) / r.final):+.1%}" if r.final else ""
            )
