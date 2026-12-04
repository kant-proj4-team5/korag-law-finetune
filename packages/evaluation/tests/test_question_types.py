import json

import pytest

from common.errors import DataValidationError
from evaluation.question_types import write_question_types


def _golden(qa_dir, folder, rows):
    path = qa_dir / folder / f"law_golden_dataset_{folder}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_question_types_follow_run_order_from_golden_dataset(fakes, artifacts, h, tmp_path):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    qids = [r["qid"] for r in h.rows(artifacts / "dev_base.jsonl")]
    qa_dir = tmp_path / "qa"
    _golden(qa_dir, "dev", [{"id": q, "question_type": "정보 추출" if i else "복합 질문"} for i, q in enumerate(reversed(qids))])

    path = write_question_types("dev", qa_dir)

    types = json.loads(path.read_text(encoding="utf-8"))
    assert path == artifacts / "dev_question_types.json"
    assert list(types) == qids
    assert types[qids[-1]] == "복합 질문"


def test_question_types_stop_when_golden_dataset_lacks_a_question(fakes, artifacts, h, tmp_path):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    qids = [r["qid"] for r in h.rows(artifacts / "dev_base.jsonl")]
    qa_dir = tmp_path / "qa"
    _golden(qa_dir, "dev", [{"id": qids[0], "question_type": "정보 추출"}])

    with pytest.raises(DataValidationError, match="질문 유형이 없는 문항"):
        write_question_types("dev", qa_dir)
    assert not (artifacts / "dev_question_types.json").exists()


def test_final_stage_reads_val_golden_folder(tmp_path):
    from evaluation.question_types import golden_files

    _golden(tmp_path, "val", [])
    (tmp_path / "val" / "law_golden_dataset_val_extra.jsonl").write_text("", encoding="utf-8")

    assert [p.name for p in golden_files("final", tmp_path)] == [
        "law_golden_dataset_val.jsonl",
        "law_golden_dataset_val_extra.jsonl",
    ]
