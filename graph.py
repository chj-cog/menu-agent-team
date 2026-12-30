"""상차림 메뉴 짜기 에이전트 팀 (오케스트레이터-워커).

plan → worker(요리마다 동시에) → review → (문제 있는 요리만 1번 다시) → synthesize

실행: python graph.py "4인 집들이, 새우 제외, 요리당 1시간 이내"
필요한 환경변수: OPENAI_API_KEY, TAVILY_API_KEY
"""

import html
import json
import operator
import os
import re
import sys
import time
from functools import lru_cache
from typing import Annotated, TypedDict
from urllib.parse import urlparse

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

LEAD_MODEL = "gpt-5.6-terra"    # 코디네이터: 메뉴를 나누고 조리 순서를 짠다
WORKER_MODEL = "gpt-5.6-luna"   # 워커: 검색하고 레시피 카드를 만든다

# 코드로 막는 상한
MAX_DISHES = 4       # 워커 수
SEARCH_BUDGET = 2    # 워커 한 번당 검색 횟수
MAX_ROUNDS = 2       # 2면 다시 맡기기는 1번

DEFAULT_REQUEST = "4인 집들이, 새우 제외, 요리당 1시간 이내"


# ---------- 구조화 출력 ----------

class Dish(BaseModel):
    title: str = Field(description="요리 이름")
    main_ingredient: str = Field(description="주재료 하나. 예: 두부, 돼지고기")
    brief: str = Field(description="워커에게 주는 지시. 어떤 레시피를 찾을지")


class MenuPlan(BaseModel):
    people: int = Field(description="인원. 말이 없으면 2")
    max_minutes: int = Field(description="요리 하나의 조리 시간 상한(분). 말이 없으면 0")
    excluded_terms: list[str] = Field(
        description="쓰면 안 되는 재료 이름. 가공식품과 다른 이름까지 풀어 쓴다. 없으면 빈 목록")
    dishes: list[Dish]


class Ingredient(BaseModel):
    name: str = Field(description="재료 이름만. 분량이나 손질법은 넣지 않는다")
    amount: str = Field(description="인원에 맞춘 분량")


class Recipe(BaseModel):
    title: str
    main_ingredient: str = Field(description="주재료 하나")
    ingredients: list[Ingredient] = Field(description="양념까지 모두")
    steps: list[str]
    minutes: int = Field(description="손질부터 완성까지 걸리는 시간(분)")
    sources: list[str] = Field(description="근거가 된 검색 결과의 URL")
    missing: str = Field(description="찾지 못한 점. 없으면 빈 문자열")


class Timeline(BaseModel):
    order: list[str] = Field(description="여러 요리를 함께 준비하는 순서")


# ---------- State ----------

class MenuState(TypedDict):
    request: str
    people: int
    max_minutes: int
    excluded: list
    dishes: list                              # 코디네이터가 나눈 과제
    todo: list                                # 이번에 워커를 보낼 요리 번호
    feedback: dict                            # {요리 번호: 다시 맡기는 이유}
    round: int
    results: Annotated[list, operator.add]    # 워커 결과. 다시 맡긴 것도 함께 남긴다
    problems: list                            # 마지막 점검에서 남은 문제
    report: str
    lead_tokens: Annotated[int, operator.add]
    log: Annotated[list, operator.add]


class WorkerState(TypedDict):
    idx: int
    dish: dict
    others: list
    people: int
    max_minutes: int
    excluded: list
    feedback: str
    round: int


# ---------- 검색 도구 (Tavily) ----------

PAGE_CHARS = 3000   # 결과 하나에서 워커가 읽는 본문 길이. 토큰이 늘지 않게 자른다
MAX_RESULTS = 3     # 검색 한 번에 받는 결과 수

RECIPE_HEADING = re.compile(r"재료|ingredients", re.IGNORECASE)
QUANTITY = re.compile(r"[0-9½¼¾⅓⅔]\s*(?:kg|g\b|ml|L\b|큰술|작은술|스푼|컵|개|마리|모|대|쪽|줌|cups?\b|tbsp|tsp|oz\b|lbs?\b|cloves?\b)",
                      re.IGNORECASE)


def recipe_excerpt(text: str) -> str:
    """본문에서 분량이 가장 많이 따라오는 '재료' 근처부터 자른다. 못 찾으면 앞부분을 쓴다."""
    best_start, best_count = 0, 1  # 분량이 2개 이상 따라와야 재료 목록으로 본다
    for match in RECIPE_HEADING.finditer(text):
        count = len(QUANTITY.findall(text[match.start():match.start() + 600]))
        if count > best_count:
            best_start, best_count = max(0, match.start() - 200), count
    return text[best_start:best_start + PAGE_CHARS]


BLOCKED_SITES = ["youtube.com", "youtu.be", "tiktok.com", "facebook.com", "instagram.com"]  # 동영상·SNS


def blocked(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == site or host.endswith("." + site) for site in BLOCKED_SITES)


@tool
def tavily_search(query: str) -> str:
    """웹을 검색해 결과의 제목, URL, 본문을 JSON 으로 돌려준다."""
    response = TavilySearch(max_results=MAX_RESULTS, include_raw_content=True,
                            exclude_domains=BLOCKED_SITES).invoke({"query": query})
    if "results" not in response:  # 오류는 검색 횟수와 출처에 넣지 않는다
        raise RuntimeError(f"Tavily 검색 실패: {response.get('error', response)}")
    results = [{"title": r.get("title", ""), "url": r.get("url", ""),
                "content": recipe_excerpt(r.get("raw_content") or r.get("content") or "")}
               for r in response["results"] if not blocked(r.get("url", ""))]
    return json.dumps({"results": results}, ensure_ascii=False)


def reference_videos(dish_title: str, limit: int = 2) -> list[str]:
    """사람이 볼 유튜브 링크를 찾는다. 제목과 링크만 쓰고 레시피 근거로는 쓰지 않는다.
    요리마다 검색을 1번 더 한다. 실패해도 보고서는 만든다."""
    try:
        response = TavilySearch(max_results=5, include_domains=["youtube.com"]).invoke(
            {"query": f"{dish_title} 만들기"})
        links = []
        for r in response["results"]:
            url = urlparse(r.get("url", ""))
            if url.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com") and url.path == "/watch":
                title = r.get("title", "영상").replace("[", "(").replace("]", ")")
                links.append(f"- [{title}]({r['url']})")
        return links[:limit]
    except Exception:
        return []


# ---------- 모델 (처음 쓸 때 만든다) ----------

@lru_cache
def lead_model():
    return ChatOpenAI(model=LEAD_MODEL, use_responses_api=True, timeout=120, max_retries=3)


@lru_cache
def worker_agent():
    model = ChatOpenAI(model=WORKER_MODEL, use_responses_api=True, timeout=120, max_retries=3)
    return create_agent(
        model,
        tools=[tavily_search],
        system_prompt=WORKER_PROMPT,
        response_format=ToolStrategy(Recipe),
        middleware=[ToolCallLimitMiddleware(tool_name="tavily_search", run_limit=SEARCH_BUDGET)],
    )


def ask_lead(schema, system: str, user: str):
    """코디네이터에게 schema 형식의 답을 받고, 쓴 토큰 수를 함께 돌려준다."""
    out = lead_model().with_structured_output(schema, include_raw=True).invoke(
        [{"role": "system", "content": system}, {"role": "user", "content": user}])
    if out["parsed"] is None:
        raise RuntimeError(f"코디네이터의 답을 읽지 못했습니다: {out['parsing_error']}")
    usage = out["raw"].usage_metadata or {}
    return out["parsed"], usage.get("total_tokens", 0)


# ---------- 노드 ----------

PLAN_PROMPT = f"""너는 상차림 팀의 코디네이터다. 요청을 읽고 만들 요리를 정해, 요리마다 워커 한 명에게 맡긴다.
- 요리는 최대 {MAX_DISHES}개. 요청이 요리 하나만 말하면 하나만 만든다.
- 요리끼리 주재료가 겹치지 않게 한다. 워커는 다른 워커의 결과를 보지 못한다.
- 제외 재료는 그것이 들어간 가공식품과 다른 이름까지 excluded_terms 에 적는다. 채식 같은 조건도 빼야 할 재료로 풀어 적는다."""


def plan(state: MenuState) -> dict:
    """① 기획"""
    p, tokens = ask_lead(MenuPlan, PLAN_PROMPT, state["request"])
    dishes = [d.model_dump() for d in p.dishes][:MAX_DISHES]
    lines = [f"① 기획   요리 {len(dishes)}개, {p.people}인, 토큰 {tokens:,}"]
    lines += [f"     {i}. {d['title']} ({d['main_ingredient']})" for i, d in enumerate(dishes)]
    return {"people": p.people, "max_minutes": p.max_minutes,
            "excluded": [t.strip() for t in p.excluded_terms if t.strip()],
            "dishes": dishes, "todo": list(range(len(dishes))), "round": 1,
            "lead_tokens": tokens, "log": lines}


WORKER_PROMPT = f"""너는 상차림 팀의 워커다. 맡은 요리 하나의 레시피 카드만 만든다.
- tavily_search 로 검색한다. 최대 {SEARCH_BUDGET}번이다.
- 검색 결과에 있는 내용으로 만들고, 분량은 인원에 맞춘다.
- 제외 재료는 쓰지 않는다. 다른 워커가 맡은 요리는 만들지 않는다.
- sources 에는 검색 결과에 있는 URL 만 적는다. 찾지 못한 점은 missing 에 적는다."""


def drop_unknown_sources(recipe: dict, found: set) -> list:
    """검색에서 받은 적 없는 출처를 지우고 지운 목록을 돌려준다.
    확인된 출처가 하나도 없으면 그대로 두어 점검에서 다시 맡기게 한다."""
    known = [u for u in recipe["sources"] if u in found]
    if not known:
        return []
    dropped = [u for u in recipe["sources"] if u not in found]
    recipe["sources"] = known
    return dropped


# 제외 재료가 이름에 드러나지 않게 들어 있을 수 있는 가공식품
HIDDEN_RISK = ["김치", "젓갈", "액젓", "굴소스", "스톡", "육수", "다시다", "어묵", "소시지", "카레"]


def review_notes(records: list, excluded: list) -> list[str]:
    """다시 맡기지는 않지만 사람이 확인해야 하는 점."""
    notes = []
    for r in records:
        recipe = r["recipe"]
        if r.get("dropped"):
            notes.append(f"{recipe['title']}: 받은 적 없는 출처 {len(r['dropped'])}개를 지움. 그 주소를 근거로 쓴 내용이 남아 있을 수 있음")
        risky = [i["name"] for i in recipe["ingredients"] if any(word in i["name"] for word in HIDDEN_RISK)]
        if excluded and risky:
            notes.append(f"{recipe['title']}: {', '.join(risky)} 는 제외 재료가 들어 있을 수 있으니 라벨을 확인")
    return notes


def search_trace(messages: list) -> tuple[int, set]:
    """실제로 실행된 검색 횟수와 받은 URL. 상한에 막힌 호출은 status 가 'error' 라 세지 않는다."""
    count, found = 0, set()
    for m in messages:
        if isinstance(m, ToolMessage) and m.name == "tavily_search" and m.status != "error":
            count += 1
            found.update(re.findall(r'"url":\s*"([^"]+)"', str(m.content)))
    return count, found


def worker(state: WorkerState) -> dict:
    """② 워커. 한 명이 실패해도 나머지 결과는 남긴다."""
    dish = state["dish"]
    task = (f"[맡은 요리] {dish['title']} (주재료: {dish['main_ingredient']})\n"
            f"[지시] {dish['brief']}\n[인원] {state['people']}명\n"
            f"[조리 시간 상한] {state['max_minutes'] or '없음'}\n"
            f"[제외 재료] {', '.join(state['excluded']) or '없음'}\n"
            f"[다른 워커의 요리] {', '.join(state['others']) or '없음'}")
    if state["feedback"]:
        task += f"\n[다시 맡기는 이유] {state['feedback']}"

    start = time.time()
    record = {"idx": state["idx"], "round": state["round"], "task": task, "recipe": None,
              "error": "", "searches": 0, "found": [], "tokens": 0, "start": start}
    try:
        out = worker_agent().invoke({"messages": [{"role": "user", "content": task}]})
        searches, found = search_trace(out["messages"])
        recipe = out["structured_response"].model_dump()
        record.update(
            recipe=recipe, dropped=drop_unknown_sources(recipe, found),
            searches=searches, found=sorted(found),
            tokens=sum((m.usage_metadata or {}).get("total_tokens", 0)
                       for m in out["messages"] if isinstance(m, AIMessage)))
    except Exception as e:  # 실패는 기록하고 점검 단계가 다시 맡긴다
        record["error"] = f"{type(e).__name__}: {e}"
    record["seconds"] = round(time.time() - start, 1)
    status = f"실패 ({record['error'][:60]})" if record["error"] else f"검색 {record['searches']}번, 토큰 {record['tokens']:,}"
    return {"results": [record],
            "log": [f"   ② 워커 «{dish['title']}» {status}, {record['seconds']}초"]}


def latest(results: list) -> dict:
    """요리마다 쓸 결과 하나를 고른다. 다시 맡긴 것이 실패했으면 앞의 결과를 남긴다."""
    best = {}
    for r in sorted(results, key=lambda r: r["round"]):
        if r["recipe"] or r["idx"] not in best:
            best[r["idx"]] = r
    return dict(sorted(best.items()))


def check(results: dict, excluded: list, max_minutes: int) -> dict:
    """③ 점검 기준. LLM 없이 코드로만 판단한다. {요리 번호: [문제]}

    제외 재료는 글자가 들어 있는지만 본다. 다른 이름은 놓칠 수 있고 엉뚱하게 걸릴 수도 있다.
    """
    problems, mains = {}, {}
    for idx, r in results.items():
        found_problems = []
        recipe = r["recipe"]
        if recipe is None:
            problems[idx] = [f"결과 없음: {r['error'][:80]}"]
            continue
        names = [recipe["title"]] + [i["name"] for i in recipe["ingredients"]]
        hit = sorted({t for t in excluded for n in names if t in n})
        if hit:
            found_problems.append(f"제외 재료 포함: {', '.join(hit)}")
        if max_minutes and recipe["minutes"] > max_minutes:
            found_problems.append(f"조리 시간 {recipe['minutes']}분 (상한 {max_minutes}분)")
        main = recipe["main_ingredient"].replace(" ", "")
        if main in mains:
            found_problems.append(f"주재료 중복: {recipe['main_ingredient']} ({mains[main]}번 요리)")
        else:
            mains[main] = idx
        if not recipe["sources"]:
            found_problems.append("출처 없음")
        elif any(u not in r["found"] for u in recipe["sources"]):
            found_problems.append("검색에서 받은 적 없는 출처")
        if found_problems:
            problems[idx] = found_problems
    return problems


def review(state: MenuState) -> dict:
    """③ 점검: 문제 있는 요리만 다시 맡긴다."""
    problems = check(latest(state["results"]), state["excluded"], state["max_minutes"])
    lines = [f"③ 점검   문제 있는 요리 {len(problems)}개"]
    lines += [f"     {i}. {'; '.join(p)}" for i, p in problems.items()]
    listed = [f"{state['dishes'][i]['title']}: {'; '.join(p)}" for i, p in problems.items()]
    if not problems or state["round"] >= MAX_ROUNDS:
        return {"todo": [], "problems": listed, "log": lines}
    return {"todo": list(problems), "feedback": {i: "; ".join(p) for i, p in problems.items()},
            "round": state["round"] + 1, "problems": listed, "log": lines}


# 같은 재료의 다른 이름. 새로 보이는 중복은 여기에 더한다
SAME_INGREDIENT = {"무염 버터": "버터", "무염버터": "버터", "후춧가루": "후추", "후춧 가루": "후추",
                   "빨강 파프리카": "빨간 파프리카", "노란 파프리카": "노랑 파프리카",
                   "올리브오일": "올리브유", "올리브 오일": "올리브유"}

# "2큰술", "1 1/2컵", "약 900g", "300g(1모)" 처럼 숫자와 단위가 분명한 것만 더한다. 범위(1~2)는 더하지 않는다
AMOUNT = re.compile(r"^(?:약\s*)?(\d+\s+\d/\d|\d+\s*[½¼¾⅓⅔]|\d/\d|\d+(?:\.\d+)?|[½¼¾⅓⅔])\s*"
                    r"(kg|g|ml|mL|L|큰술|작은술|컵|개|마리|모|대|쪽|줌|장|알|톨|봉|팩)\s*(?:\(.*\))?\s*(?:,.*)?$")
FRACTIONS = {"½": 1 / 2, "¼": 1 / 4, "¾": 3 / 4, "⅓": 1 / 3, "⅔": 2 / 3}
SMALL_UNIT = {"kg": ("g", 1000), "L": ("ml", 1000), "mL": ("ml", 1), "큰술": ("작은술", 3)}


def parse_amount(text: str):
    """(수량, 단위)를 돌려준다. 더할 수 없는 표현이면 None. kg, L, 큰술은 작은 단위로 바꾼다."""
    match = AMOUNT.match(text.strip())
    if not match:
        return None
    number, unit = match.groups()
    value = 0.0
    for part in re.findall(r"\d/\d|\d+(?:\.\d+)?|[½¼¾⅓⅔]", number):
        if "/" in part:
            top, bottom = map(int, part.split("/"))
            if not bottom:
                return None
            value += top / bottom
        else:
            value += FRACTIONS[part] if part in FRACTIONS else float(part)
    unit, factor = SMALL_UNIT.get(unit, (unit, 1))
    return value * factor, unit


def format_number(value: float) -> str:
    whole, rest = int(value), value - int(value)
    if rest < 0.01:
        return str(whole)
    for text, size in (("1/4", 1 / 4), ("1/3", 1 / 3), ("1/2", 1 / 2), ("2/3", 2 / 3), ("3/4", 3 / 4)):
        if abs(rest - size) < 0.01:
            return f"{whole} {text}" if whole else text
    return f"{value:.2f}".rstrip("0").rstrip(".")


def total_amount(amounts: list) -> str:
    """같은 단위끼리 더하고, 더할 수 없는 표현은 그대로 뒤에 붙인다."""
    sums, others = {}, []
    for text in amounts:
        parsed = parse_amount(text)
        if parsed:
            sums[parsed[1]] = sums.get(parsed[1], 0) + parsed[0]
        elif text.strip() not in others:
            others.append(text.strip())
    parts = []
    for unit, value in sums.items():
        if unit == "작은술" and value >= 3:
            unit, value = "큰술", value / 3
        elif unit in ("g", "ml") and value >= 1000:
            unit, value = {"g": "kg", "ml": "L"}[unit], value / 1000
        parts.append(f"{format_number(value)}{unit}")
    return " + ".join(parts + others)


# 장보기 분류. 위에서부터 먼저 맞는 것을 쓰고, 어디에도 없으면 '그 밖'
WATER = {"물", "찬물", "뜨거운 물", "따뜻한 물"}
CATEGORIES = [
    ("그 밖", re.compile(r"육수|스톡|밀가루|빵가루|전분|우유|두부|김치|어묵")),
    ("양념", re.compile(r"가루|소금|설탕|후추|간장|[된추쌈]장|소스|기름|유$|버터|식초|[레몬]즙|액$|액젓|젓$|맛술|청주|소주|와인|"
                      r"물엿|올리고당|꿀|케첩|마요네즈|깨$|월계수|^말린|^타임$")),
    ("고기·생선", re.compile(r"고기|돼지|닭|오리|삼겹|목살|갈비|안심|등심|채끝|연어|생선|고등어|오징어|새우|참치|베이컨|소시지|햄$")),
    ("채소·과일", re.compile(r"양파|마늘|파$|파프리카|피망|고추|버섯|당근|감자|고구마|호박|오이|부추|상추|배추|시금치|토마토|"
                          r"브로콜리|아스파라거스|깻잎|콩나물|숙주|생강|레몬|사과|바질|파슬리|딜|로즈마리|로즈메리|^배$|채소|가지|^무$")),
]


def category(name: str) -> str:
    return next((label for label, pattern in CATEGORIES if pattern.search(name)), "그 밖")


def shopping_list(recipes: list) -> list[str]:
    """이름이 같은 재료를 모아 분량을 더하고 종류별로 묶는다. 양념은 이름만 적는다."""
    items = {}
    for recipe in recipes:
        for i in recipe["ingredients"]:
            name = SAME_INGREDIENT.get(i["name"].strip(), i["name"].strip())
            if name not in WATER:
                items.setdefault(name, []).append(i["amount"])
    groups = {}
    for name in sorted(items):
        groups.setdefault(category(name), []).append(name)
    lines = []
    for label in ("고기·생선", "채소·과일", "그 밖"):
        if label in groups:
            lines += ["", f"**{label}**"] + [f"- {name}: {total_amount(items[name])}" for name in groups[label]]
    if "양념" in groups:
        lines += ["", "**양념** (집에 있는지 확인. 분량은 레시피 참고)", ", ".join(groups["양념"])]
    return lines


ORDER_PROMPT = """너는 상차림 팀의 코디네이터다. 레시피들을 읽고, 여러 요리를 함께 준비하는 순서를 5~10단계로 짠다.
레시피에 있는 내용만 쓰고, 재료의 분량이나 조리 시간을 바꾸지 않는다.
- 한 작업은 한 단계에만 적는다. 이미 시킨 굽기나 손질을 뒤에서 다시 시키지 않는다.
- 오븐은 온도와 시간을 따져, 함께 넣을지 차례로 넣을지 정한다.
- 손질, 소스, 오븐 요리는 앞에서 끝낸다. 마지막에 불 앞에서 동시에 해야 하는 요리는 두 개를 넘기지 않게 차례를 나눈다."""


# 문장 앞의 "1. ", "2) " 같은 번호. 뒤에 공백이 있어야 해서 "1.5L" 은 지우지 않는다
STEP_NUMBER = re.compile(r"^\s*(?:\d+\s*[.)]\s+)+")


def build_report(request: str, people: int, excluded: list, done: list, order: list,
                 problems: list, videos: bool = True) -> str:
    """레시피 카드와 장보기 목록은 코드로 만들어 숫자와 출처가 바뀌지 않게 한다. 단일 에이전트도 같이 쓴다."""
    parts = [f"# 상차림: {request}"]
    if done:
        parts.append("\n".join(
            [f"## 한눈에 보기 ({people}인)", "", "| 요리 | 시간 | 주재료 |", "| --- | --- | --- |"]
            + [f"| {c['title']} | {c['minutes']}분 | {c['main_ingredient']} |".replace("\n", " ")
               for c in (r["recipe"] for r in done)]))
    # 확인할 점은 접히거나 밀려나지 않게 위에 둔다
    if problems:
        parts.append("\n".join(["## 확인이 필요한 점"] + [f"- {p}" for p in problems]))
    if excluded:
        parts.append("> 제외 재료 검사는 글자 비교라 완전하지 않습니다. 알레르기가 있으면 재료를 직접 확인하세요.")
    parts.append("\n".join(["## 장보기 목록"] + shopping_list([r["recipe"] for r in done])))
    if order:
        steps = [STEP_NUMBER.sub("", s) for s in order]  # LLM 이 붙인 번호는 지우고 다시 매긴다
        parts.append("\n".join(["## 준비 순서"] + [f"{n}. {s}" for n, s in enumerate(steps, 1)]))
    parts.append("## 요리별 레시피")
    for r in done:
        c = r["recipe"]
        lines = (["**재료**"]
                 + [f"- {i['name']} {i['amount']}" for i in c["ingredients"]]
                 + ["", "**만들기**"]
                 + [f"{n}. {s}" for n, s in enumerate(c["steps"], 1)]
                 + ["", "**출처**"]
                 + [f"- {u}" if u in r["found"] else f"- {u} (확인 안 됨)" for u in c["sources"]])
        links = reference_videos(c["title"]) if videos else []
        if links:
            lines += ["", "**참고 영상** (레시피 근거로 쓰지 않았고 내용을 확인하지 않음)"] + links
        summary = html.escape(f"{c['title']} ({c['minutes']}분)", quote=False)
        # 빈 줄이 있어야 접힌 안쪽의 마크다운이 그려진다
        parts.append("\n".join(["<details>", f"<summary>{summary}</summary>", ""] + lines + ["", "</details>"]))
    return "\n\n".join(parts)


def synthesize(state: MenuState) -> dict:
    """④ 종합: 준비 순서만 코디네이터에게 맡기고 나머지는 코드로 조립한다."""
    done = [r for r in latest(state["results"]).values() if r["recipe"]]
    order, tokens = [], 0
    if len(done) > 1:
        notes = json.dumps([{k: r["recipe"][k] for k in ("title", "minutes", "steps")} for r in done],
                           ensure_ascii=False)
        t, tokens = ask_lead(Timeline, ORDER_PROMPT, f"[요청] {state['request']}\n{notes}")
        order = t.order
    report = build_report(state["request"], state["people"], state["excluded"], done, order,
                          state["problems"] + review_notes(done, state["excluded"]))
    return {"report": report, "lead_tokens": tokens, "log": [f"④ 종합   요리 {len(done)}개, 토큰 {tokens:,}"]}


def assign(state: MenuState):
    if not state["todo"]:
        return "synthesize"
    titles = [d["title"] for d in state["dishes"]]
    return [Send("worker", {
        "idx": i, "dish": state["dishes"][i],
        "others": [t for j, t in enumerate(titles) if j != i],
        "people": state["people"], "max_minutes": state["max_minutes"],
        "excluded": state["excluded"], "feedback": state["feedback"].get(i, ""),
        "round": state["round"],
    }) for i in state["todo"]]


def build_graph():
    g = StateGraph(MenuState)
    g.add_node("plan", plan)
    g.add_node("worker", worker)
    g.add_node("review", review)
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", assign, ["worker", "synthesize"])
    g.add_edge("worker", "review")
    g.add_conditional_edges("review", assign, ["worker", "synthesize"])
    g.add_edge("synthesize", END)
    return g.compile()


def run(request: str = DEFAULT_REQUEST) -> dict:
    """팀을 한 번 돌린다. 비교 스크립트와 데모 화면이 이 함수를 부른다."""
    return build_graph().invoke({
        "request": request, "people": 2, "max_minutes": 0, "excluded": [], "dishes": [],
        "todo": [], "feedback": {}, "round": 0, "results": [], "problems": [],
        "report": "", "lead_tokens": 0, "log": []})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    missing_keys = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]
    if missing_keys:
        sys.exit(f"환경변수를 먼저 설정하세요: {', '.join(missing_keys)}")
    out = run(" ".join(sys.argv[1:]) or DEFAULT_REQUEST)
    print("\n".join(out["log"]))
    print()
    print(out["report"])
    total = out["lead_tokens"] + sum(r["tokens"] for r in out["results"])
    print(f"\n토큰 합계 {total:,}, 검색 {sum(r['searches'] for r in out['results'])}번")
