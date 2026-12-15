import os
from datetime import datetime
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(
    page_title="나만의 주도주 황금키 리포트",
    layout="wide"
)

st.title("📈 나만의 AI 주도주 & 수급 분석기")
st.caption("거래대금 상위 + 외인·기관 수급 + 당일 뉴스 이슈 종합 분석")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://m.stock.naver.com/",
}


def _to_float(val, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = (
        str(val)
        .replace(",", "")
        .replace("%", "")
        .replace("+", "")
        .strip()
    )
    try:
        return float(cleaned)
    except ValueError:
        return default


def _extract_stocks_list(payload: dict) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    for key in ("stocks", "items", "list"):
        if isinstance(payload.get(key), list):
            return payload[key]
    result = payload.get("result")
    if isinstance(result, dict):
        for key in ("stocks", "items", "list"):
            if isinstance(result.get(key), list):
                return result[key]
    return []


def get_naver_api_stocks(market: str, page_size: int = 40) -> pd.DataFrame:
    url = (
        f"https://m.stock.naver.com/api/stocks/marketValue/{market}"
        f"?page=1&pageSize={page_size}"
    )
    res = requests.get(url, headers=HEADERS, timeout=10)
    res.raise_for_status()
    data = res.json()

    raw_items = _extract_stocks_list(data)
    if not raw_items:
        return pd.DataFrame()

    rows = []
    for item in raw_items:
        code = str(item.get("itemCode") or item.get("code") or "").strip()
        name = str(item.get("stockName") or item.get("name") or code).strip()
        if not code:
            continue

        close_p = int(_to_float(
            item.get("closePrice") or item.get("nowPrice") or item.get("tradePrice"),
            0.0,
        ))
        chg_rate = _to_float(
            item.get("fluctuationsRatio") or item.get("changeRate") or item.get("chgRate"),
            0.0,
        )
        vol = _to_float(
            item.get("accumulatedTradingVolume") or item.get("volume") or item.get("accQuant"),
            0.0,
        )

        raw_amt = (
            item.get("accumulatedTradingValue")
            or item.get("tradingValue")
            or item.get("accPrice")
        )
        if raw_amt is not None and _to_float(raw_amt) > 0:
            amt_val = _to_float(raw_amt)
            trade_억 = round(amt_val / 100_000_000, 1) if amt_val >= 1_000_000 else round(amt_val / 100, 1)
        else:
            trade_억 = round((close_p * vol) / 100_000_000, 1)

        rows.append({
            "종목명": name,
            "코드": code,
            "종가": close_p,
            "등락률(%)": round(chg_rate, 2),
            "거래대금(억)": trade_억,
        })

    return pd.DataFrame(rows)


def _extract_investor_row(payload) -> dict | None:
    """투자자별 매매동향 API 응답에서 가장 최근 일자 항목 1개 추출"""
    if isinstance(payload, list) and payload:
        return payload[0] if isinstance(payload[0], dict) else None
    if isinstance(payload, dict):
        for key in ("items", "list", "trend", "investorTrends", "result"):
            val = payload.get(key)
            if isinstance(val, list) and val:
                return val[0] if isinstance(val[0], dict) else None
            if isinstance(val, dict):
                found = _extract_investor_row(val)
                if found:
                    return found
    return None


def get_stock_investor_net(code: str, close_p: int) -> tuple[float, float]:
    """
    개별 종목 최근 거래일 외국인·기관 순매수 금액(억 원 단위) 조회
    - 금액 필드가 있으면 억 원으로 환산
    - 순매수 수량 필드만 있으면 (수량 * 종가) / 1억 원으로 근사 계산
    """
    urls = [
        f"https://m.stock.naver.com/api/stock/{code}/trend",
        f"https://m.stock.naver.com/api/stock/{code}/investor",
    ]

    for url in urls:
        try:
            res = requests.get(url, headers=HEADERS, timeout=6)
            if res.status_code != 200:
                continue
            row = _extract_investor_row(res.json())
            if not row:
                continue

            # 금액 기준 필드 탐색 (원 단위 기준)
            frn_amt = (
                row.get("foreignerPureBuyAmt")
                or row.get("foreignerNetBuyAmt")
                or row.get("frgnNetBuyAmt")
                or row.get("foreignerBuyAmt")
            )
            inst_amt = (
                row.get("organPureBuyAmt")
                or row.get("institutionNetBuyAmt")
                or row.get("instNetBuyAmt")
                or row.get("organBuyAmt")
            )

            if frn_amt is not None or inst_amt is not None:
                frn_억 = round(_to_float(frn_amt, 0.0) / 100_000_000, 1)
                inst_억 = round(_to_float(inst_amt, 0.0) / 100_000_000, 1)
                if frn_억 != 0.0 or inst_억 != 0.0:
                    return frn_억, inst_억

            # 수량 기준 필드 탐색 (주 단위 -> 금액 환산)
            frn_vol = (
                row.get("foreignerPureBuyQuant")
                or row.get("foreignerNetBuyQuant")
                or row.get("frgnNetBuyQuant")
                or row.get("foreignerBuyQuant")
            )
            inst_vol = (
                row.get("organPureBuyQuant")
                or row.get("institutionNetBuyQuant")
                or row.get("instNetBuyQuant")
                or row.get("organBuyQuant")
            )

            if frn_vol is not None or inst_vol is not None:
                frn_억 = round((_to_float(frn_vol, 0.0) * close_p) / 100_000_000, 1)
                inst_억 = round((_to_float(inst_vol, 0.0) * close_p) / 100_000_000, 1)
                return frn_억, inst_억

        except Exception:
            continue

    return 0.0, 0.0


@st.cache_data(ttl=600)
def fetch_market_data(top_n: int = 12):
    today_str = datetime.now().strftime("%Y-%m-%d %H:%M 기준")
    summary_lines = [f"[조회 시점: {today_str}]"]
    tables = {}

    for market in ["KOSPI", "KOSDAQ"]:
        try:
            df = get_naver_api_stocks(market, page_size=40)
            if df.empty:
                st.warning(f"{market} 데이터를 불러오지 못했습니다.")
                continue

            top_df = (
                df.sort_values(by="거래대금(억)", ascending=False)
                .head(top_n)
                .reset_index(drop=True)
            )
            top_df.insert(0, "순위", top_df.index + 1)

            frn_list = []
            inst_list = []

            summary_lines.append(f"\n--- {market} 거래대금 상위 {top_n} ---")
            for _, row in top_df.iterrows():
                frn_억, inst_억 = get_stock_investor_net(row["코드"], int(row["종가"]))
                frn_list.append(frn_억)
                inst_list.append(inst_억)

                summary_lines.append(
                    f"{row['순위']}. {row['종목명']}({row['코드']}) | "
                    f"종가 {row['종가']:,}원 | "
                    f"등락률 {row['등락률(%)']:+.2f}% | "
                    f"거래대금 {row['거래대금(억)']}억 | "
                    f"외인 {frn_억:+.1f}억 | "
                    f"기관 {inst_억:+.1f}억"
                )

            top_df["외인순매수(억)"] = frn_list
            top_df["기관순매수(억)"] = inst_list
            tables[market] = top_df

        except Exception as e:
            st.warning(f"{market} 데이터 수집 실패: {e}")

    return "\n".join(summary_lines), tables


# --------------------------------------------------
# 2. Gemini AI 리포트 생성
# --------------------------------------------------

def generate_ai_report(market_text: str, api_key: str) -> str:
    client = genai.Client(api_key=api_key)

    system_instruction = """
    당신은 한국 주식 시장의 주도주·테마·수급 전문 분석가입니다.

    입력된 거래대금 상위 종목 및 외국인·기관 순매수 데이터를 바탕으로
    뉴스와 섹터 재료를 확인하여 다음 4가지 항목으로 분석하세요.

1. 오늘 시장의 핵심 주도 테마 및 자금 흐름

2. 테마별 대장주 및 주목 종목
- 거래대금
- 등락률
- 외국인 수급
- 기관 수급

3. 외국인·기관 양매수 또는 강한 수급이 포착된 종목

4. 단기 트레이딩 관점의 유의점 및 리스크 관리 기준

    분석 시 반드시 다음 원칙을 지키세요.

- 데이터에 없는 수치는 만들어내지 마세요.
- 확인되지 않은 뉴스는 사실처럼 단정하지 마세요.
- 실제 수급과 주가 움직임을 근거로 분석하세요.
- 상승 가능성과 하락 위험을 균형 있게 설명하세요.
- 투자 판단은 사용자가 직접 할 수 있도록 작성하세요.
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"""
            다음은 오늘의 한국 주식시장 데이터입니다.

            {market_text}

            위 종목들의 상승 배경과 테마 연결고리를 검색하고,
            실전 투자자가 활용할 수 있는 주도주 분석 리포트를 작성해 주세요.
            """,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.3,
            ),
        )

        if response.text:
            return response.text

        return "AI가 분석 결과를 반환하지 않았습니다."

    except Exception as e:
        return f"""
        ### Gemini API 오류

        AI 리포트 생성 중 문제가 발생했습니다.

        오류 내용:
        `{str(e)}`

        다음 사항을 확인해 주세요.

1. Gemini API Key가 올바른지 확인
2. Google AI Studio에서 해당 모델을 사용할 수 있는지 확인
3. google-genai 라이브러리 업데이트 여부 확인
        """


# --------------------------------------------------
# 3. 사이드바 설정
# --------------------------------------------------

def get_default_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


default_key = get_default_api_key()

with st.sidebar:
    st.header("⚙️ 설정")

    if default_key:
        st.success("저장된 Gemini API Key를 자동으로 불러왔습니다.")
        api_key_input = st.text_input(
            "Gemini API Key (필요 시 변경)",
            value=default_key,
            type="password",
            key="gemini_api_key_input",
            help="Secrets에 저장된 키가 자동 적용됩니다. 다른 키로 쓰려면 수정 후 Enter를 누르세요."
        )
    else:
        api_key_input = st.text_input(
            "Gemini API Key",
            value="",
            type="password",
            key="gemini_api_key_input",
            help="Google AI Studio에서 발급받은 API 키를 붙여넣고 Enter를 누르세요."
        )

    top_n = st.slider(
        "시장별 조회 종목 수",
        min_value=5,
        max_value=20,
        value=12,
        key="top_n_slider"
    )


# --------------------------------------------------
# 4. 메인 분석 실행
# --------------------------------------------------

if st.button("📊 데이터 불러오기 및 AI 리포트 생성", type="primary", key="run_report_btn"):
    clean_api_key = (api_key_input or "").strip()

    if not clean_api_key:
        st.error("왼쪽 사이드바에 Gemini API Key를 입력한 뒤 Enter를 눌러 주세요.")
    else:
        try:
            with st.spinner("시장 거래대금·수급 데이터 수집 중..."):
                market_text, tables = fetch_market_data(top_n)

            if not tables:
                st.error("조회된 시장 데이터가 없습니다. 잠시 후 다시 시도해 주세요.")
            else:
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("📈 코스피 거래대금 상위")
                    if "KOSPI" in tables:
                        st.dataframe(
                            tables["KOSPI"],
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info("코스피 데이터가 없습니다.")

                with col2:
                    st.subheader("📊 코스닥 거래대금 상위")
                    if "KOSDAQ" in tables:
                        st.dataframe(
                            tables["KOSDAQ"],
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info("코스닥 데이터가 없습니다.")

                st.divider()

                with st.spinner("Gemini가 뉴스 검색 및 주도주 리포트 작성 중..."):
                    report = generate_ai_report(market_text, clean_api_key)

                st.subheader("🔑 AI 주도주 핵심 리포트")
                st.markdown(report)

        except Exception as e:
            st.error(f"프로그램 실행 중 오류가 발생했습니다: {e}")