"""검색 비교표 (report_search.md, 보조). 검색 설정마다 코드 지표와 (심판이 있으면) RAGAS 지표를 한 줄로 적는다."""

from __future__ import annotations

import asyncio
import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from common.interfaces import DataProvider
from common.io import read_jsonl
from common.types import Passage, QAItem
from evaluation.files import ragas_path, search_names, search_path, search_report_path
from evaluation.run.checks import NO_GOLD
from evaluation.search.metrics import SearchScore, reference_chunk_ids, score_item
from evaluation.search.ragas_judge import METRICS, ContextJob, ContextJudge, Scores, score_jobs
from evaluation.search.runs import load_search
from evaluation.settings import MISSING

COVERAGE = ("전부", "일부", "없음", NO_GOLD)


@dataclass(frozen=True)
class RagasScores:
    """한 검색 설정의 RAGAS 점수."""

    scores: Mapping[str, Mapping[str, float | None]]
    """문항 → 지표 → 점수. 심판에게 보낸 문항만."""
    failed: int
    """심판 호출이 실패한 문항 수 ('확인 안 됨', 0점으로 섞지 않는다)."""


def compare_search(data: DataProvider, *, judge: ContextJudge | None = None, names: Sequence[str] | None = None) -> str:
    """저장된 검색 결과(search/*.jsonl)로 검색 비교표를 만들어 report_search.md 에 쓰고 돌려준다.

    judge 를 주면 RAGAS 지표도 계산한다. 같은 심판으로 이미 매긴 문항은 다시 부르지 않는다.

    Raises:
      DataValidationError: 저장된 검색 결과가 지금 최종 문항 목록과 다를 때.
      ValueError: 비교할 검색 결과가 없을 때.
    """
    names = list(names or search_names())
    if not names:
        raise ValueError("search/*.jsonl 이 없습니다. 검색 설정마다 run_search 를 먼저 실행하세요")
    items = data.load_eval_items("final")
    rows, settings = [], []
    for name in names:
        ctx, errors = load_search(name, items)
        scores = [score_item(i, ctx[i.qid], failed=i.qid in errors) for i in items]
        ragas = asyncio.run(_ragas_scores(name, items, ctx, errors, judge)) if judge else None
        rows.append(_row(name, scores, ragas))
        settings.append(f"- `{name}`: {json.dumps(read_jsonl(search_path(name))[0]['search'], ensure_ascii=False)}")
    text = "\n".join(_report(rows, settings, judge))
    path = search_report_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


async def _ragas_scores(
    name: str,
    items: Sequence[QAItem],
    ctx: Mapping[str, list[Passage]],
    errors: Mapping[str, object],
    judge: ContextJudge,
) -> RagasScores:
    key = judge.key()
    path = ragas_path(name)
    done = {
        r["qid"]: r["scores"]
        for r in (read_jsonl(path) if path.exists() else [])
        if r["judge"] == key and "scores" in r
    }
    # 근거 청크가 있고 검색에 성공해 지문이 있는 문항만 심판에게 보낸다 (근거 문서 없는 예외 문항은 참고 답이 거절문이다)
    jobs = [
        ContextJob(i.qid, i.question, i.answer, tuple(p.text for p in ctx[i.qid]))
        for i in items
        if reference_chunk_ids(i) and i.qid not in errors and ctx[i.qid] and i.qid not in done
    ]

    def save(job: ContextJob, scores: Scores | None, error: str | None) -> None:
        row: dict[str, object] = {"qid": job.qid, "judge": key}
        if scores is None:
            row["error"] = error
        else:
            done[job.qid] = scores
            row["scores"] = scores
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:  # 한 문항씩 바로 남겨 중간에 끊겨도 이어서 쓴다
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    failed = await score_jobs(judge, jobs, save)
    return RagasScores(scores={q: s for q, s in done.items() if q in ctx}, failed=failed)


def _row(name: str, scores: Sequence[SearchScore], ragas: RagasScores | None) -> list[object]:
    ok = [s for s in scores if not s.failed]
    with_refs = [s for s in ok if s.recall is not None]
    coverage = Counter(s.page_coverage for s in ok)
    row: list[object] = [
        f"`{name}`",
        len(scores),
        len(scores) - len(ok),
        len(with_refs),
        _mean([s.recall for s in with_refs]),
        _mean([s.reciprocal_rank for s in with_refs]),
        *(coverage[c] for c in COVERAGE),
    ]
    if ragas is not None:
        for metric in METRICS:
            values = [v for s in ragas.scores.values() if (v := s.get(metric)) is not None]
            row.append(f"{statistics.median(values):.3f} (n={len(values)})" if values else MISSING)
        row.append(ragas.failed)
    return row


def _mean(values: Sequence[float | None]) -> str:
    numbers = [v for v in values if v is not None]
    return f"{statistics.fmean(numbers):.3f}" if numbers else MISSING


def _model(judge: ContextJudge) -> str:
    """RAGAS 심판 모델 이름. 설정에 없으면 '심판 모델'."""
    return str(judge.key().get("model") or "심판 모델")


def _report(rows: Sequence[Sequence[object]], settings: Sequence[str], judge: ContextJudge | None) -> list[str]:
    head = [
        "검색 설정",
        "최종 문항",
        "검색 실패",
        "근거 청크 있는 문항",
        "recall@k (평균)",
        "MRR (평균)",
        "근거 쪽 전부",
        "일부",
        "없음",
        NO_GOLD,
    ]
    if judge:
        head += ["RAGAS 문맥 재현율 (중앙값)", "RAGAS 문맥 정밀도 (중앙값)", f"{_model(judge)} 호출 실패"]
    lines = [
        "# 검색 비교 (최종 문항, 보조 지표)",
        "",
        "검색 설정마다 최종 문항을 한 번 검색한 결과다. 모델 답은 보지 않는다. 학습 전후 비교 · 버전 선택에 쓰지 않는다.",
        "검색 설정을 고르는 데도 쓰지 않는다 (최종 문항으로 고르면 평가 문항에 맞춘 설정이 된다. 설정은 학습 · 개발 문항으로 정한다).",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(str(c) for c in r) + " |" for r in rows),
        "",
        "- recall@k · MRR 의 분모는 '근거 청크 있는 문항'이다 (gold_chunks 중 evidence 가 있는 청크를 chunk_id 로 맞춘다). "
        "검색 실패는 0 이 아니라 분모에서 빼고 따로 센다.",
        "- 합친 지문(`문서ID#0013+0016`)은 조각 청크 id 로 풀어 센다.",
        f"- 근거 쪽은 검색 결과에 근거 쪽이 든 정도다. '{NO_GOLD}'는 근거 문서가 없는 예외 문항이다. "
        "검색 지문이 `Passage.pages` 를 채우지 않으면 합친 지문도 시작 쪽만 세어 '일부' · '없음'이 실제보다 많을 수 있다.",
    ]
    if judge:
        lines += [
            f"- RAGAS 는 {_model(judge)} 이 매긴 보조 점수다. 근거 청크가 있고 지문이 있는 문항만 보낸다 (n = 점수가 나온 문항).",
            "  사람 판정과 일치하는지 확인하기 전에는 결론에 쓰지 않는다.",
            f"- {_model(judge)} 설정: `{json.dumps(judge.key(), ensure_ascii=False)}`",
        ]
    lines += ["", "## 검색 설정", "", *settings, ""]
    return lines
