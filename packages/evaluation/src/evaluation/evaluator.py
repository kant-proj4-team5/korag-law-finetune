"""평가 (담당: 평가). 계약: common.interfaces.Evaluator. 가장 단순한 구현이며 자유롭게 바꿔도 된다.

지켜야 할 것 (발제문 STEP 4·5, 8장)
- 고정한 평가 문항 전체를 실행한다. 실패한 문항도 status=error 와 이유로 남긴다 (건너뛰지 않는다)
- dev: 지정 원문(gold_passages). final: 문항마다 검색을 '한 번만' 해서 저장하고 모든 버전이 같은 지문·순서를 받는다
- 버전 간 입력(지문·순서·실제 모델 입력)이 다르면 비교표를 만들지 않는다
- 실패 건수도 분모에 넣는다. 정답(answer)은 모델 입력에 넣지 않는다 (결과 파일에는 판정용으로 함께 적는다)

TODO(evaluation): 중간에 끊겨도 이어서 실행, 판정 집계(기준별 충족 수, 개선/유지/악화, 실패는 미충족으로),
                  최종 20문항 이상 확인, 시연 버전 선택 근거 정리
"""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter

from common.errors import DataValidationError, ProjectError
from common.interfaces import DataProvider, Generator, Retriever
from common.io import artifacts_dir, read_jsonl, write_jsonl
from common.types import Passage, Stage

from .criteria import CRITERIA

log = logging.getLogger(__name__)
VERSIONS = ("base", "sft", "dpo", "mock")


class SimpleEvaluator:
    def __init__(self, data: DataProvider, retriever: Retriever, generator: Generator, top_k: int) -> None:
        self._data, self._retriever, self._generator, self._top_k = data, retriever, generator, top_k

    # ---------- 실행 ----------

    def _contexts(self, stage: Stage, items) -> dict[str, list[Passage]]:
        if stage == "dev":
            return {i.qid: self._data.gold_passages(i) for i in items}
        path = artifacts_dir("eval", "final_contexts.jsonl")
        key = self._search_key()
        if path.exists():  # 검색은 한 번만. 모든 버전이 같은 지문을 받는다
            rows = read_jsonl(path)
            if [r["qid"] for r in rows] != [i.qid for i in items] or any(r.get("search") != key for r in rows):
                raise DataValidationError(
                    f"{path} 는 다른 평가 문항이나 검색 설정({rows[0].get('search')})으로 만들었습니다. 지금: {key}. "
                    f"검색기를 바꿨다면 이 파일과 final_*.jsonl 을 지우고 모든 버전을 다시 실행하세요")
            return {r["qid"]: [Passage(**p) for p in r["passages"]] for r in rows}
        ctx = {i.qid: self._retriever.retrieve(i.question, self._top_k) for i in items}  # 질문만으로 검색
        write_jsonl(path, [{"qid": q, "search": key, "passages": [p.model_dump() for p in ps]} for q, ps in ctx.items()])
        return ctx

    def _search_key(self) -> dict:
        """어떤 검색기·코퍼스·top_k 로 만든 지문인지 (바뀌면 예전 검색 결과를 쓰지 않는다)."""
        h = hashlib.sha256()
        for p in self._data.load_corpus():
            h.update(f"{p.doc_id}|{p.page}|{p.text}".encode())
        return {"retriever": type(self._retriever).__name__, "corpus_sha256": h.hexdigest()[:16], "top_k": self._top_k}

    def run(self, stage: Stage, version: str) -> dict:
        items = self._data.load_eval_items(stage)
        contexts = self._contexts(stage, items)
        self._generator.warmup(version)
        rows = []
        for it in items:
            passages = contexts[it.qid]
            row = {"qid": it.qid, "version": version, "question": it.question, "reference_answer": it.answer,
                   "retrieved_ids": [p.chunk_id for p in passages]}
            if not passages:
                row.update(status="error", error_code="no_context")
            else:
                try:
                    g = self._generator.generate(it.question, passages, version)
                    row.update(status="ok", answer=g.answer, model_name=g.model_name, messages=g.messages,
                               used_ids=[p.chunk_id for p in g.used_passages])
                except ProjectError as e:
                    log.error("qid=%s 실패 [%s]: %s", it.qid, e.code, e)
                    row.update(status="error", error_code=e.code, error=str(e))
            rows.append(row)
        write_jsonl(artifacts_dir("eval", f"{stage}_{version}.jsonl"), rows)
        summary = {"stage": stage, "version": version, "total": len(rows), **Counter(r["status"] for r in rows)}
        log.info("평가 결과: %s", summary)
        return summary

    # ---------- 판정 시트 ----------

    def _runs(self, stage: Stage) -> dict[str, list[dict]]:
        runs = {}
        for v in VERSIONS:
            p = artifacts_dir("eval", f"{stage}_{v}.jsonl")
            if p.exists():
                runs[v] = read_jsonl(p)
        if not runs:
            raise FileNotFoundError(f"{stage} 실행 결과가 없습니다. 먼저 run 을 실행하세요")
        return runs

    def _aligned_runs(self, stage: Stage) -> dict[str, list[dict]]:
        """모든 버전이 같은 문항을 같은 순서로 가졌는지 확인한 실행 결과 (판정 시트·비교표 공통)."""
        runs = self._runs(stage)
        ref_v, ref = next(iter(runs.items()))
        for v, rows in runs.items():
            if [r["qid"] for r in rows] != [r["qid"] for r in ref]:
                raise DataValidationError(f"{v} 와 {ref_v} 의 문항 목록이 다릅니다 (평가 문항이 바뀐 뒤 실행한 버전이 있음)")
        return runs

    def make_sheet(self, stage: Stage) -> None:
        """시트가 이미 있으면 사람이 적은 판정·메모를 그대로 옮기고 새 버전 칸만 추가한다 (STEP 1 base → STEP 4 sft)."""
        runs = self._aligned_runs(stage)
        out = artifacts_dir("eval", f"judge_{stage}.csv")
        header = ["qid", "question", "reference_answer"]
        for v in runs:
            header += [f"{v}_status", f"{v}_answer"] + [f"{v}_{c}" for c in CRITERIA]
        header += ["evidence_sentence", "note"]
        human = [c for c in header if c.endswith(tuple(CRITERIA)) or c in ("evidence_sentence", "note")]
        previous: dict[str, dict] = {}
        if out.exists():
            with out.open(encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                previous = {r["qid"]: r for r in reader}
            first_qids = [r["qid"] for r in next(iter(runs.values()))]
            if set(previous) != set(first_qids):
                raise DataValidationError(f"{out} 의 문항이 지금 실행 결과와 다릅니다 (엑셀이 qid 앞자리 0을 지웠는지 확인)")
            lost = [c for c in (reader.fieldnames or []) if c not in header and not c.endswith(("_status", "_answer"))
                    and any((r.get(c) or "").strip() for r in previous.values())]
            if lost:
                raise DataValidationError(f"기존 시트의 {lost} 칸에 적힌 판정이 새 시트에 들어갈 자리가 없습니다 (기준 이름 변경?)")
        first = next(iter(runs.values()))
        with out.open("w", encoding="utf-8-sig", newline="") as f:  # 엑셀 한글 깨짐 방지
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for i, r in enumerate(first):
                row = {"qid": r["qid"], "question": r["question"], "reference_answer": r["reference_answer"]}
                for v, rows in runs.items():
                    row[f"{v}_status"] = rows[i]["status"]
                    row[f"{v}_answer"] = rows[i].get("answer", "")
                row.update({c: (previous.get(r["qid"]) or {}).get(c, "") for c in human})
                w.writerow(row)
        log.info("판정 시트: %s (기존 판정 %d행 보존)", out, len(previous))

    # ---------- 비교표 ----------

    def compare(self, stage: Stage) -> str:
        runs = self._aligned_runs(stage)
        ref_v, ref = next(iter(runs.items()))
        for v, rows in runs.items():
            for r, o in zip(rows, ref):
                if r["retrieved_ids"] != o["retrieved_ids"]:
                    raise DataValidationError(f"qid={r['qid']}: {v} 와 {ref_v} 가 다른 지문(순서)을 받았습니다")
                if r["status"] == o["status"] == "ok" and r["messages"] != o["messages"]:
                    raise DataValidationError(f"qid={r['qid']}: {v} 와 {ref_v} 의 실제 모델 입력이 다릅니다")
        lines = [f"# 비교표 ({stage})", "", "| 버전 | 전체 | 응답 성공 | 호출 실패 |", "|---|---|---|---|"]
        for v, rows in runs.items():
            ok = sum(r["status"] == "ok" for r in rows)
            lines.append(f"| {v} | {len(rows)} | {ok} | {len(rows) - ok} |")
        lines += ["", "TODO(evaluation): 판정 시트의 기준별 충족 수, 개선/유지/악화 집계"]
        report = "\n".join(lines)
        artifacts_dir("eval", f"report_{stage}.md").write_text(report, encoding="utf-8")
        return report
