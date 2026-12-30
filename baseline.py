"""비교용 단일 에이전트. 에이전트 하나가 메뉴 선정부터 레시피, 준비 순서까지 모두 한다.

팀과 같게 둔 것: 검색 도구, 검색 예산(팀이 실제로 쓴 횟수를 넘겨준다), 결과 양식, 점검 기준, 보고서 형식.
다른 것: 모델은 코디네이터의 큰 모델 하나를 쓰고(팀의 워커는 작은 모델), 점검 뒤 다시 맡기는 단계가 없다.

실행: python baseline.py "4인 집들이, 새우 제외, 요리당 1시간 이내" 9
"""

import os
import sys
import time

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

import graph

SINGLE_MODEL = graph.LEAD_MODEL  # 대조군이 약하면 비교가 의미 없으므로 큰 모델을 쓴다


class Menu(BaseModel):
    people: int = Field(description="인원. 말이 없으면 2")
    max_minutes: int = Field(description="요리 하나의 조리 시간 상한(분). 말이 없으면 0")
    excluded_terms: list[str] = Field(
        description="쓰면 안 되는 재료 이름. 가공식품과 다른 이름까지 풀어 쓴다. 없으면 빈 목록")
    recipes: list[graph.Recipe]
    order: list[str] = Field(description="여러 요리를 함께 준비하는 순서. 요리가 하나면 빈 목록")


PROMPT = """너는 혼자 일하는 상차림 도우미다. 요청을 읽고 메뉴를 정한 뒤 요리마다 레시피 카드를 만들고 준비 순서를 짠다.
- 요리는 최대 {max_dishes}개. 요청이 요리 하나만 말하면 하나만 만든다. 주재료가 겹치지 않게 한다.
- tavily_search 로 검색한다. 검색은 모두 합쳐 최대 {budget}번이다.
- 검색 결과에 있는 내용으로 만들고, 분량은 인원에 맞춘다. 제외 재료는 쓰지 않는다.
- sources 에는 검색 결과에 있는 URL 만 적는다. 찾지 못한 점은 missing 에 적는다.

준비 순서는 아래를 따른다.
{order_rules}"""


def make_agent(budget: int):
    model = ChatOpenAI(model=SINGLE_MODEL, use_responses_api=True, timeout=300, max_retries=3)
    return create_agent(
        model,
        tools=[graph.tavily_search],
        system_prompt=PROMPT.format(max_dishes=graph.MAX_DISHES, budget=budget, order_rules=graph.ORDER_PROMPT),
        response_format=ToolStrategy(Menu),
        middleware=[ToolCallLimitMiddleware(tool_name="tavily_search", run_limit=budget)],
    )


def run_single(request: str = graph.DEFAULT_REQUEST,
               budget: int = graph.MAX_DISHES * graph.SEARCH_BUDGET, videos: bool = False) -> dict:
    """단일 에이전트를 한 번 돌린다. 참고 영상은 지표에 넣지 않으므로 기본으로 찾지 않는다."""
    start = time.time()
    out = make_agent(budget).invoke({"messages": [{"role": "user", "content": request}]})
    menu = out["structured_response"].model_dump()
    searches, found = graph.search_trace(out["messages"])
    tokens = sum((m.usage_metadata or {}).get("total_tokens", 0)
                 for m in out["messages"] if isinstance(m, AIMessage))

    results = {i: {"idx": i, "recipe": r, "found": sorted(found), "error": ""}
               for i, r in enumerate(menu["recipes"][:graph.MAX_DISHES])}
    for r in results.values():  # 팀의 워커와 같은 정리를 한다
        r["dropped"] = graph.drop_unknown_sources(r["recipe"], found)
    excluded = [t.strip() for t in menu["excluded_terms"] if t.strip()]
    found_problems = graph.check(results, excluded, menu["max_minutes"])
    problems = [f"{results[i]['recipe']['title']}: {'; '.join(p)}" for i, p in found_problems.items()]
    report = graph.build_report(request, menu["people"], excluded, list(results.values()),
                                menu["order"],
                                problems + graph.review_notes(list(results.values()), excluded), videos=videos)
    return {"request": request, "people": menu["people"], "max_minutes": menu["max_minutes"],
            "excluded": excluded, "results": list(results.values()), "problems": problems,
            "report": report, "searches": searches, "tokens": tokens,
            "seconds": round(time.time() - start, 1)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    missing_keys = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]
    if missing_keys:
        sys.exit(f"환경변수를 먼저 설정하세요: {', '.join(missing_keys)}")
    request = sys.argv[1] if len(sys.argv) > 1 else graph.DEFAULT_REQUEST
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else graph.MAX_DISHES * graph.SEARCH_BUDGET
    out = run_single(request, budget)
    print(out["report"])
    print(f"\n토큰 합계 {out['tokens']:,}, 검색 {out['searches']}번 (상한 {budget}), {out['seconds']}초")
