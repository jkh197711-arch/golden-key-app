import os
from datetime import datetime
import pandas as pd
import streamlit as st
from pykrx import stock
from google import genai
from google.genai import types

st.set_page_config(page_title="나만의 주도주 황금키 리포트", layout="wide")
st.title("📈 나만의 AI 주도주 & 수급 분석기")
st.caption("거래대금 상위 + 외인·기관 수급 + 당일 뉴스 이슈 종합 분석")


@st.cache_data(ttl=3600)
def get_latest_trading_day() -> str:
    today = datetime.now().strftime("%Y%m%d")
    df = stock.get_market_ohlcv_by_date("20260101", today, "005930")
    return today if df.empty else df.index[-1].strftime("%Y%m%d")


@st.cache_data(ttl=600)
def fetch_market_data(target_date: str, top_n: int = 12):
    summary_lines = [f"[기준일: {target_date}]"]
    tables = {}

    for market in ["KOSPI", "KOSDAQ"]:
        ohlcv = stock.get_market_ohlcv_by_ticker(target_date, market=market)
        if ohlcv.empty:
            continue

        value_col = "거래대금" if "거래대금" in ohlcv.columns else ohlcv.columns[-1]
        top_df = ohlcv.sort_values(by=value_col, ascending=False).head(top_n).copy()

        frn_df = stock.get_market_net_purchases_of_equities(
            target_date, target_date, market, "외국인"
        )
        inst_df = stock.get_market_net_purchases_of_equities(
            target_date, target_date, market, "기관합계"
        )

        def to_net_map(df: pd.DataFrame) -> dict[str, int]:
            if df is None or df.empty:
                return {}
            net_col = next(
                (c for c in df.columns if "순매수" in c and "거래대금" in c),
                df.columns[-1],
            )
            return {str(idx).strip(): int(row[net_col]) for idx, row in df.iterrows()}

        frn_map = to_net_map(frn_df)
        inst_map = to_net_map(inst_df)

        rows = []
        summary_lines.append(f"\n--- {market} 거래대금 상위 {top_n} ---")
        for rank, (ticker, row) in enumerate(top_df.iterrows(), start=1):
            t_str = str(ticker).zfill(6)
            name = stock.get_market_ticker_name(t_str) or t_str
            close_p = int(row.get("종가", 0))
            chg = float(row.get("등락률", 0.0))
            val_억 = round(int(row.get(value_col, 0)) / 100_000_000, 1)
            frn_억 = round(frn_map.get(t_str, 0) / 100_000_000, 1)
            inst_억 = round(inst_map.get(t_str, 0) / 100_000_000, 1)

            rows.append({
                "순위": rank,
                "종목명": name,
                "코드": t_str,
                "종가": close_p,
                "등락률(%)": round(chg, 2),
                "거래대금(억)": val_억,
                "외인순매수(억)": frn_억,
                "기관순매수(억)": inst_억,
            })
            summary_lines.append(
                f"{rank}. {name}({t_str}) | 등락률 {chg:+.2f}% | 거래대금 {val_억}억 | "
                f"외인 {frn_억:+}억 | 기관 {inst_억:+}억"
            )

        tables[market] = pd.DataFrame(rows)

    return "\n".join(summary_lines), tables


def generate_ai_report(market_text: str, api_key: str) -> str:
    client = genai.Client(api_key=api_key)
    system_instruction = """
    당신은 한국 주식 시장의 주도주·테마·수급 분석가입니다.
    입력된 거래대금 상위 종목 및 외인·기관 순매수 데이터를 바탕으로,
    구글 검색으로 당일 특징주 뉴스와 섹터 재료를 확인해 아래 4가지 항목으로 정리하세요.
    1. 오늘 시장의 핵심 주도 테마 및 자금 흐름
    2. 테마별 대장주·주목 종목 (거래대금, 등락률, 수급 동반 여부 근거)
    3. 외인·기관 양매수 또는 강한 수급이 포착된 종목 특징
    4. 단기 트레이딩 관점의 유의점 및 리스크 관리 기준
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"{market_text}\n\n위 종목들의 상승 배경과 테마 연결고리를 검색해서 실전 리포트로 작성해 줘.",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.3,
        ),
    )
    return response.text


with st.sidebar:
    st.header("⚙️ 설정")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="구글 AI 스튜디오에서 발급받은 API 키를 입력하세요.",
    )
    default_day = get_latest_trading_day()
    target_date = st.text_input("조회 기준일 (YYYYMMDD)", value=default_day)
    top_n = st.slider("시장별 조회 종목 수", min_value=5, max_value=20, value=12)

if st.button("📊 데이터 불러오기 및 AI 리포트 생성", type="primary"):
    if not api_key_input:
        st.error("왼쪽 사이드바에 Gemini API Key를 먼저 입력해 주세요.")
    else:
        with st.spinner("KRX 거래대금·수급 데이터 수집 중..."):
            market_text, tables = fetch_market_data(target_date, top_n)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("코스피 거래대금 상위")
            if "KOSPI" in tables:
                st.dataframe(tables["KOSPI"], use_container_width=True, hide_index=True)
        with col2:
            st.subheader("코스닥 거래대금 상위")
            if "KOSDAQ" in tables:
                st.dataframe(tables["KOSDAQ"], use_container_width=True, hide_index=True)

        st.divider()
        with st.spinner("Gemini가 뉴스 검색 및 주도주 리포트 작성 중..."):
            report = generate_ai_report(market_text, api_key_input)
            st.subheader("🔑 AI 주도주 핵심 리포트")
            st.markdown(report)