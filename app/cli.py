"""명령줄 실행 (조립).  uv run python -m app.cli <명령>

  prepare-data                         데이터 준비 (data.prepare)
  eval-run --stage dev|final --version base|sft|dpo|mock
  eval-sheet --stage dev|final         사람 판정 시트
  eval-compare --stage dev|final       비교표
  eval-search --name <이름>            검색 비교(보조): 지금 검색 설정(.env 의 RETRIEVAL_*)으로 최종 문항을 한 번 검색해 eval/search/<이름>.jsonl 에 저장
  eval-search-compare                  검색 비교표 (eval/report_search.md). 검색 설정을 고르는 데는 쓰지 않는다
  build-sft-data                       파인튜닝용: sft_train.jsonl, sft_excluded.jsonl, dpo_pairs.jsonl, comparison_item.json
  check-deliverables                   발제문 결과물 점검
"""

from __future__ import annotations

import argparse
import json
import logging
import random

from dotenv import load_dotenv

from common import setup_logging
from common.constants import MAX_NEW_TOKENS, MAX_TOTAL_TOKENS, MIN_PREFERENCE_PAIRS
import data
import generation
import retrieval
from common.errors import DataValidationError
from common.interfaces import DataProvider, Generator
from common.io import artifacts_dir, write_jsonl
from common.tokens import count_prompt_tokens
from common.types import Passage
from evaluation.search.report import compare_search
from evaluation.search.runs import run_search

from . import deliverables, wiring
from .tokenizer import get_token_counter
from .deliverables import eval_items_hash

log = logging.getLogger(__name__)


def _group_ids(items) -> dict[str, str]:
    """qid → group_id. 근거 문서를 하나라도 같이 쓰는 문항은 같은 그룹이다 (문서가 이어진 문항끼리 묶음).

    그룹 이름은 묶음 안의 가장 작은 doc_id 라서, 문서가 하나뿐인 문항은 그 doc_id 가 그대로 이름이 된다.
    근거 문서가 없는 예외 문항(sources 빈 목록)은 묶을 문서가 없어 혼자 한 그룹(nosrc:<qid>)이다.
    문항이 추가되면 이름이 바뀔 수 있으므로 실행 사이의 고정 키로 쓰지 않는다.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in items:
        docs = [sc["doc_id"] for sc in it.sources]
        if not docs:
            continue
        for d in docs[1:]:
            parent[find(d)] = find(docs[0])
        find(docs[0])
    root_min: dict[str, str] = {}
    for d in parent:
        r = find(d)
        root_min[r] = min(root_min.get(r, d), d)
    return {it.qid: root_min[find(it.sources[0]["doc_id"])] if it.sources else f"nosrc:{it.qid}" for it in items}


SHUFFLE_SALT = "sft-passages-v1"  # 바꾸면 학습 데이터의 지문 순서가 모두 바뀐다 (바꾸는 것도 PR 로 남긴다)


def _chunk_passages(item) -> list[Passage]:
    """학습 입력 지문: 문항의 gold_chunks(근거 청크 + 일부러 넣은 오답 청크)를 지문으로 바꾸고 순서를 섞는다.

    데이터에는 근거 청크가 앞에 오는 문항이 많아, 그대로 두면 모델이 "첫 지문 = 근거"라는 지름길을 배울 수 있다 (팀 결정 2026-12-07).
    시드는 문항 id 로 정해 누가 언제 돌려도 같은 순서가 나온다 (문자열 시드는 PYTHONHASHSEED 와 상관없다).
    SFT · DPO 학습 입력에만 쓴다. 평가 · 서비스(검색 순위 순서)와 비교 문항(지정 원문)은 섞지 않는다.
    검색을 거치지 않아 점수 · 순위는 비워 둔다.
    """
    ps = [Passage(chunk_id=c.chunk_id, doc_id=c.doc_id, source=c.doc, page=c.pages[0], pages=c.pages, text=c.chunk_text)
          for c in item.gold_chunks]
    random.Random(f"{SHUFFLE_SALT}:{item.qid}").shuffle(ps)
    return ps


def build_sft_data(dp: DataProvider, gen: Generator, count) -> dict:
    """학습 문서 문항 → [system, user, assistant]. 입력 지문은 문항의 gold_chunks 이고, 쪽 본문으로 대신하지 않는다.

    학습 입력 청크가 없거나 입력+출력 한도를 넘는 문항은 이유(reason)와 함께 뺀다 (sft_excluded.jsonl).
    DPO 프롬프트도 같은 청크로 만들고, 청크가 없는 선호쌍은 dpo_pairs.jsonl 에서 빼고 경고한다 (DPO 는 선택이라 SFT 를 막지 않음).
    개발 비교 문항(comparison_item.json)은 평가 1단계처럼 지정 원문(쪽)을 쓴다.
    검색기는 쓰지 않는다 (코퍼스·인덱스 없이도 실행). 평가 문항 목록의 해시를 남겨 "학습 전에 고정"을 증명한다.
    """
    rows, excluded = [], []
    items = dp.load_items("train")
    groups = _group_ids(items)  # 길이 한도로 빠지는 문항까지 넣어 묶는다 (문서 연결을 끊지 않게)
    for it in items:
        if not it.gold_chunks:
            excluded.append({"qid": it.qid, "reason": "no_gold_chunks"})
            continue
        msgs = gen.build_messages(it.question, _chunk_passages(it))
        n_in, n_out = count_prompt_tokens(msgs, count), count(it.answer) + 1
        if n_in + MAX_NEW_TOKENS > MAX_TOTAL_TOKENS or n_out > MAX_NEW_TOKENS:
            excluded.append({"qid": it.qid, "reason": "token_limit", "input_tokens": n_in, "answer_tokens": n_out})
            continue
        # group_id: 문서 단위 묶음. 근거 문서가 하나라도 겹치는 문항은 같은 그룹
        rows.append({"id": it.qid, "group_id": groups[it.qid], "messages": msgs + [{"role": "assistant", "content": it.answer}]})
    if not rows:
        raise DataValidationError("학습할 문항이 0개입니다 (모두 학습 입력 청크(gold_chunks)가 없거나 길이 한도로 빠졌거나, train 이 비었음)")
    train = {i.qid: i for i in dp.load_items("train")}
    pairs, pairs_no_chunks = [], []
    for p in dp.load_preference_pairs():
        if not train[p.qid].gold_chunks:  # DPO 는 선택이라 SFT 를 막지 않고 그 쌍만 뺀다 (3쌍 검사는 데이터 불러올 때 · check-deliverables)
            pairs_no_chunks.append(p.qid)
            continue
        pairs.append({"id": p.qid, "prompt": gen.build_messages(p.question, _chunk_passages(train[p.qid])),
                      "chosen": p.chosen, "rejected": p.rejected, "reason": p.reason})
    dev = dp.load_eval_items("dev")[0]
    comparison = {"qid": dev.qid, "question": dev.question, "reference_answer": dev.answer,
                  "messages": gen.build_messages(dev.question, dp.gold_passages(dev), gold=True),
                  "data_provider": type(dp).__name__, "eval_items_sha256": eval_items_hash(dp)}
    out = artifacts_dir("finetune")
    write_jsonl(out / "sft_train.jsonl", rows)
    write_jsonl(out / "sft_excluded.jsonl", excluded)
    write_jsonl(out / "dpo_pairs.jsonl", pairs)
    (out / "comparison_item.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    no_chunks = sum(e["reason"] == "no_gold_chunks" for e in excluded)
    summary = {"data_provider": type(dp).__name__, "sft": len(rows), "excluded": len(excluded),
               "excluded_no_chunks": no_chunks, "preference_pairs": len(pairs),
               "pairs_excluded_no_chunks": len(pairs_no_chunks), "comparison_qid": dev.qid}
    if pairs_no_chunks:
        short = f" — {MIN_PREFERENCE_PAIRS}쌍보다 적음" if len(pairs) < MIN_PREFERENCE_PAIRS else ""
        log.warning("학습 입력 청크(gold_chunks)가 없어 dpo_pairs.jsonl 에서 뺀 선호쌍 %d쌍 (%s), 남은 선호쌍 %d쌍%s",
                    len(pairs_no_chunks), ", ".join(pairs_no_chunks), len(pairs), short)
    if no_chunks:
        log.warning("학습 입력 청크(gold_chunks)가 없어 뺀 학습 문항 %d개 → sft_excluded.jsonl", no_chunks)
    if len(excluded) > no_chunks:
        log.warning("길이 한도로 뺀 학습 문항 %d개 → sft_excluded.jsonl", len(excluded) - no_chunks)
    return summary


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    setup_logging()
    ap = argparse.ArgumentParser(prog="app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare-data")
    for name in ("eval-run", "eval-sheet", "eval-compare"):
        p = sub.add_parser(name)
        p.add_argument("--stage", choices=["dev", "final"], required=True)
        if name == "eval-run":
            p.add_argument("--version", choices=list(wiring.VERSIONS), required=True)
    p = sub.add_parser("eval-search")
    p.add_argument("--name", required=True, help="검색 설정 이름. 결과는 eval/search/<이름>.jsonl (설정을 바꾸면 이름도 바꾼다)")
    sub.add_parser("eval-search-compare")
    sub.add_parser("build-sft-data")
    sub.add_parser("check-deliverables")
    args = ap.parse_args(argv)

    if args.cmd == "check-deliverables":
        ok = deliverables.print_report(deliverables.check_all())
        raise SystemExit(0 if ok else 1)
    if args.cmd == "prepare-data":  # 코퍼스가 아직 없으므로 검색기를 만들지 않는다
        print(data.create_data_provider().prepare())
        return
    if args.cmd == "build-sft-data":  # 데이터 + 생성 모듈만 필요 (검색기 불필요)
        count = get_token_counter()
        print(build_sft_data(data.create_data_provider(), generation.create_generator(count), count))
        return
    if args.cmd == "eval-search":  # 데이터 + 검색 모듈만 필요 (생성기 불필요). 같은 이름 · 같은 설정이면 다시 검색하지 않는다
        dp = data.create_data_provider()
        print(run_search(dp, retrieval.create_retriever(dp.load_corpus()), retrieval.DEFAULT_TOP_K, args.name))
        return
    if args.cmd == "eval-search-compare":  # 저장된 검색 결과만 읽는다 (RAGAS 는 평가 README 의 명령으로)
        print(compare_search(data.create_data_provider()))
        return
    a = wiring.build(version=getattr(args, "version", None))
    if args.cmd == "eval-run":
        print(a.evaluator.run(args.stage, args.version))
    elif args.cmd == "eval-sheet":
        a.evaluator.make_sheet(args.stage)
    elif args.cmd == "eval-compare":
        print(a.evaluator.compare(args.stage))


if __name__ == "__main__":
    main()
