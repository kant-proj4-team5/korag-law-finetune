"""명령줄 실행 (조립).  uv run python -m app.cli <명령>

  prepare-data                         데이터 준비 (data.prepare)
  eval-run --stage dev|final --version base|sft|dpo|mock
  eval-sheet --stage dev|final         사람 판정 시트
  eval-compare --stage dev|final       비교표
  build-sft-data                       파인튜닝용: sft_train.jsonl, dpo_pairs.jsonl, comparison_item.json
  check-deliverables                   발제문 결과물 점검
"""

from __future__ import annotations

import argparse
import json
import logging

from dotenv import load_dotenv

from common import setup_logging
from common.constants import MAX_NEW_TOKENS, MAX_TOTAL_TOKENS
import data
import generation
from common.errors import DataValidationError
from common.interfaces import DataProvider, Generator
from common.io import artifacts_dir, write_jsonl
from common.tokens import count_prompt_tokens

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


def build_sft_data(dp: DataProvider, gen: Generator, count) -> dict:
    """학습 문서 문항 → [system, user, assistant]. 입력+출력 한도를 넘는 문항은 이유와 함께 뺀다.

    검색기는 쓰지 않는다 (코퍼스·인덱스 없이도 실행). 평가 문항 목록의 해시를 남겨 "학습 전에 고정"을 증명한다.
    """
    rows, excluded = [], []
    items = dp.load_items("train")
    groups = _group_ids(items)  # 길이 한도로 빠지는 문항까지 넣어 묶는다 (문서 연결을 끊지 않게)
    for it in items:
        msgs = gen.build_messages(it.question, dp.gold_passages(it))
        n_in, n_out = count_prompt_tokens(msgs, count), count(it.answer) + 1
        if n_in + MAX_NEW_TOKENS > MAX_TOTAL_TOKENS or n_out > MAX_NEW_TOKENS:
            excluded.append({"qid": it.qid, "input_tokens": n_in, "answer_tokens": n_out})
            continue
        # group_id: 문서 단위 묶음. 근거 문서가 하나라도 겹치는 문항은 같은 그룹
        rows.append({"id": it.qid, "group_id": groups[it.qid], "messages": msgs + [{"role": "assistant", "content": it.answer}]})
    if not rows:
        raise DataValidationError("학습할 문항이 0개입니다 (모두 길이 한도로 빠졌거나 train 이 비었음)")
    train = {i.qid: i for i in dp.load_items("train")}
    pairs = [{"id": p.qid, "prompt": gen.build_messages(p.question, dp.gold_passages(train[p.qid])),
              "chosen": p.chosen, "rejected": p.rejected, "reason": p.reason} for p in dp.load_preference_pairs()]
    dev = dp.load_eval_items("dev")[0]
    comparison = {"qid": dev.qid, "question": dev.question, "reference_answer": dev.answer,
                  "messages": gen.build_messages(dev.question, dp.gold_passages(dev)),
                  "data_provider": type(dp).__name__, "eval_items_sha256": eval_items_hash(dp)}
    out = artifacts_dir("finetune")
    write_jsonl(out / "sft_train.jsonl", rows)
    write_jsonl(out / "sft_excluded.jsonl", excluded)
    write_jsonl(out / "dpo_pairs.jsonl", pairs)
    (out / "comparison_item.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"data_provider": type(dp).__name__, "sft": len(rows), "excluded": len(excluded),
               "preference_pairs": len(pairs), "comparison_qid": dev.qid}
    if excluded:
        log.warning("길이 한도로 뺀 학습 문항 %d개 → sft_excluded.jsonl", len(excluded))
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
    a = wiring.build(version=getattr(args, "version", None))
    if args.cmd == "eval-run":
        print(a.evaluator.run(args.stage, args.version))
    elif args.cmd == "eval-sheet":
        a.evaluator.make_sheet(args.stage)
    elif args.cmd == "eval-compare":
        print(a.evaluator.compare(args.stage))


if __name__ == "__main__":
    main()
