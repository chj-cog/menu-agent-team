"""팀과 단일 에이전트를 같은 입력으로 비교한다.

실행: python compare.py [입력마다 반복 횟수=2] [앞에서부터 쓸 입력 수=전부]
시험 삼아 한 번만: python compare.py 1 1
골라서: python compare.py 1 single_dish,vegetarian  (두 번째 자리에 입력 이름, 쉼표로 여러 개)
결과: output/<실행 시각>/ 에 metrics.csv, 보고서(.md), 실행 기록(.json)

읽을 때 주의
- 점검 기준은 양쪽에 똑같이 적용하지만(팀이 읽은 인원·시간·제외 재료 기준), 팀은 이 기준으로
  한 번 다시 맡기므로 위반 건수는 팀에 유리한 지표다.
- 실패한 워커 호출의 토큰과 검색은 팀 합계에 들어가지 않는다. 그만큼 단일의 검색 예산도 줄어든다.
- 참고 영상 검색은 비교에서 끈다.
"""

import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import baseline
import graph

ROOT = Path(__file__).resolve().parent
COLUMNS = ["input", "run", "system", "dishes", "problem_dishes", "excluded", "overtime",
           "duplicate_main", "source", "no_result", "dropped_sources", "searches", "tokens", "seconds", "error"]
KINDS = {"excluded": "제외 재료", "overtime": "조리 시간", "duplicate_main": "주재료 중복",
         "source": ("출처 없음", "검색에서 받은 적 없는"), "no_result": "결과 없음"}


def count_problems(results: dict, excluded: list, max_minutes: int) -> dict:
    """점검 기준에 걸린 요리 수를 종류별로 센다."""
    problems = graph.check(results, excluded, max_minutes)
    counts = {kind: sum(any(p.startswith(prefix) for p in found) for found in problems.values())
              for kind, prefix in KINDS.items()}
    dropped = sum(len(r.get("dropped", [])) for r in results.values())
    return {"dishes": len(results), "problem_dishes": len(problems), **counts, "dropped_sources": dropped}


def run_team(request: str) -> tuple[dict, dict]:
    start = time.time()
    out = graph.run(request)
    metrics = {"searches": sum(r["searches"] for r in out["results"]),
               "tokens": out["lead_tokens"] + sum(r["tokens"] for r in out["results"]),
               "seconds": round(time.time() - start, 1)}
    return out, metrics


def compare_once(item: dict, run_no: int, folder: Path) -> list[dict]:
    """입력 하나를 팀, 단일 순서로 한 번씩 돌린다."""
    base = {"input": item["id"], "run": run_no, "error": ""}
    stem = f"{item['id']}_{run_no}"
    try:
        team, metrics = run_team(item["request"])
    except Exception as e:  # 팀이 실패하면 기준과 검색 예산이 없어 단일도 건너뛴다
        return [{**base, "system": "team", "error": f"{type(e).__name__}: {e}"}]
    excluded, max_minutes = team["excluded"], team["max_minutes"]
    save(folder, f"{stem}_team", team["report"], team)
    rows = [{**base, "system": "team", **count_problems(graph.latest(team["results"]), excluded, max_minutes),
             **metrics}]

    try:
        single = baseline.run_single(item["request"], budget=max(metrics["searches"], 1))
    except Exception as e:
        rows.append({**base, "system": "single", "error": f"{type(e).__name__}: {e}"})
        return rows
    save(folder, f"{stem}_single", single["report"], single)
    results = {r["idx"]: r for r in single["results"]}
    rows.append({**base, "system": "single", **count_problems(results, excluded, max_minutes),
                 "searches": single["searches"], "tokens": single["tokens"], "seconds": single["seconds"]})
    return rows


def save(folder: Path, stem: str, report: str, record: dict) -> None:
    (folder / f"{stem}.md").write_text(report, encoding="utf-8")
    (folder / f"{stem}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig 는 엑셀에서 한글이 깨지지 않는다
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main(repeats: int = 2, limit: int | str | None = None) -> Path:
    graph.reference_videos = lambda *args, **kwargs: []  # 비교에서는 영상 검색을 하지 않는다
    inputs = json.loads((ROOT / "data" / "inputs.json").read_text(encoding="utf-8"))
    if isinstance(limit, str):  # 입력 이름으로 고른다
        names = [i["id"] for i in inputs]
        wanted = limit.split(",")
        unknown = [w for w in wanted if w not in names]
        if unknown:
            raise SystemExit(f"없는 입력입니다: {', '.join(unknown)} (있는 입력: {', '.join(names)})")
        inputs = [i for i in inputs if i["id"] in wanted]
    else:
        inputs = inputs[:limit]
    folder = ROOT / "output" / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    rows = []
    for item in inputs:
        for run_no in range(1, repeats + 1):
            print(f"{item['id']} {run_no}/{repeats} 실행 중...", flush=True)
            for row in compare_once(item, run_no, folder):
                rows.append(row)
                print("  " + ", ".join(f"{k}={row[k]}" for k in COLUMNS[2:] if row.get(k, "") != ""), flush=True)
            write_csv(folder / "metrics.csv", rows)  # 중간에 멈춰도 남도록 매번 저장한다
    print(f"\n저장: {folder}")
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    missing_keys = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.environ.get(k)]
    if missing_keys:
        sys.exit(f"환경변수를 먼저 설정하세요: {', '.join(missing_keys)}")
    main(*(int(a) if a.isdigit() else a for a in sys.argv[1:3]))
