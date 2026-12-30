"""상차림 에이전트 팀 데모 화면.

실행: python -m streamlit run app.py
필요한 환경변수: OPENAI_API_KEY, TAVILY_API_KEY (화면에서 입력받지 않는다)
"""

import hmac
import html
import os
import re

import altair as alt
import pandas as pd
import streamlit as st

import graph


def timeline(results: list, dishes: list):
    """워커마다 언제 출발하고 돌아왔는지 막대로 그린다. 0초는 첫 워커의 출발 시각이다."""
    first = min(r["start"] for r in results)
    rows = [{"워커": f"{r['idx']}. {dishes[r['idx']]['title']}", "바퀴": f"{r['round']}번째",
             "시작": r["start"] - first, "끝": r["start"] - first + r["seconds"], "걸린 시간(초)": r["seconds"]}
            for r in results]
    return alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X("시작:Q", title="초"), x2="끝:Q", y=alt.Y("워커:N", title=None),
        color="바퀴:N", tooltip=["워커", "바퀴", "걸린 시간(초)"])


DETAILS = re.compile(r"<details>\n<summary>(.*?)</summary>\n(.*?)\n</details>", re.DOTALL)


def show_report(report: str) -> None:
    """접는 부분은 expander 로 그린다. 검색에서 온 글이 섞이므로 HTML 은 허용하지 않는다."""
    parts = DETAILS.split(report)  # [앞글, 제목, 본문, 사이 글, 제목, 본문, ..., 뒷글]
    st.markdown(parts[0])
    for title, body, after in zip(parts[1::3], parts[2::3], parts[3::3]):
        with st.expander(html.unescape(title)):
            st.markdown(body)
        if after.strip():
            st.markdown(after)


def show(out: dict) -> None:
    results, dishes = out["results"], out["dishes"]
    total = out["lead_tokens"] + sum(r["tokens"] for r in results)
    retried = sorted({r["idx"] for r in results if r["round"] > 1})

    a, b, c, d = st.columns(4)
    a.metric("요리 수", len(dishes))
    b.metric("검색 횟수", sum(r["searches"] for r in results))
    c.metric("토큰", f"{total:,}")
    d.metric("다시 맡긴 요리", len(retried))

    report_tab, team_tab, log_tab = st.tabs(["결과", "워커별 지시와 결과", "진행 기록"])
    with report_tab:
        show_report(out["report"])
        st.download_button("보고서 내려받기", out["report"], file_name="menu.md")
    with team_tab:
        st.subheader("코디네이터가 나눈 과제")
        st.table([{"번호": i, "요리": x["title"], "주재료": x["main_ingredient"], "지시": x["brief"]}
                  for i, x in enumerate(dishes)])
        st.write("다시 맡긴 요리: " + (", ".join(dishes[i]["title"] for i in retried) or "없음"))
        if results:
            st.subheader("시간 막대")
            st.altair_chart(timeline(results, dishes))
        for r in sorted(results, key=lambda r: (r["idx"], r["round"])):
            state = "실패" if r["error"] else f"검색 {r['searches']}번, 토큰 {r['tokens']:,}"
            with st.expander(f"{r['idx']}. {dishes[r['idx']]['title']} / {r['round']}번째 ({state}, {r['seconds']}초)"):
                st.caption("받은 지시")
                st.text(r["task"])
                st.caption("돌려준 결과")
                if r["error"]:
                    st.error(r["error"])
                else:
                    st.json(r["recipe"])
    with log_tab:
        st.text("\n".join(out["log"]))


st.set_page_config(page_title="상차림 에이전트 팀", layout="wide")
st.title("상차림 에이전트 팀")

# 배포 환경에서는 Secrets 에 넣은 값을 환경변수로 옮긴다. 내 컴퓨터에는 secrets 파일이 없어 그냥 넘어간다
try:
    for name in ("OPENAI_API_KEY", "TAVILY_API_KEY", "APP_PASSWORD"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:
    pass

# APP_PASSWORD 가 있으면 잠근다. 공개 주소에서는 실행 비용이 키 주인에게 나간다
password = os.environ.get("APP_PASSWORD")
if password:
    typed = st.text_input("비밀번호", type="password")
    if not hmac.compare_digest(typed.encode(), password.encode()):
        if typed:
            st.error("비밀번호가 다릅니다.")
        st.stop()

missing_keys = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]
if missing_keys:
    st.error(f"환경변수를 먼저 설정하세요: {', '.join(missing_keys)}")
    st.stop()

with st.form("request"):
    request = st.text_input("어떤 상을 차릴까요?", graph.DEFAULT_REQUEST)
    submitted = st.form_submit_button("팀에게 맡기기")
st.caption("실행할 때마다 OpenAI 비용과 Tavily 크레딧이 사용됩니다.")

if submitted and request.strip():
    st.session_state.pop("out", None)  # 실패했을 때 앞의 결과가 새 입력의 결과처럼 보이지 않게 지운다
    try:
        with st.spinner("코디네이터와 워커가 일하는 중입니다..."):
            st.session_state["out"] = graph.run(request.strip())
    except Exception as e:
        st.error(f"실행에 실패했습니다: {type(e).__name__}: {e}")

if "out" in st.session_state:
    show(st.session_state["out"])
