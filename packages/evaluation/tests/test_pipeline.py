"""로컬 파이프라인: Drive zip 풀기 · 실행 폴더 찾기 · 비교표까지 한 번에."""

import json
import os
import shutil
import zipfile

import pytest

from common.errors import DataValidationError
from evaluation.criteria import CRITERIA
from evaluation.judge.llm import judge_stage
from evaluation.judge.standard import export_standard
from evaluation.pipeline import find_run_dirs, process, process_all, resolve_inputs, unzip_runs


def _run_dir(path, stage="dev"):
    (path / "eval").mkdir(parents=True)
    (path / "eval" / f"{stage}_base.jsonl").write_text("{}\n", encoding="utf-8")
    return path


def _drive_zip(path, run_name, wrapper, sft="{}\n"):
    """Drive 가 폴더를 받을 때처럼 겉 폴더 안에 실행 폴더를 넣은 zip."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{wrapper}/{run_name}/eval/dev_base.jsonl", "{}\n")
        z.writestr(f"{wrapper}/{run_name}/eval/dev_sft.jsonl", sft)
    return path


def test_find_run_dirs_sees_through_wrapper_folders_and_ignores_ragas_files(tmp_path):
    run = _run_dir(tmp_path / "wrap" / "20261205_sft_yps_e1of3")
    ragas_only = tmp_path / "wrap" / "only_ragas" / "eval"
    ragas_only.mkdir(parents=True)
    (ragas_only / "dev_base.ragas.jsonl").write_text("{}\n", encoding="utf-8")
    assert find_run_dirs(tmp_path / "wrap", "dev") == [run]
    assert find_run_dirs(run, "dev") == [run]
    assert find_run_dirs(run, "final") == []
    (run / "eval" / "final_contexts.jsonl").write_text("{}\n", encoding="utf-8")
    assert find_run_dirs(run, "final") == []  # 검색 결과 파일은 실행 결과가 아니다


def test_find_run_dirs_skips_hidden_folders_and_copies_with_the_same_name(tmp_path):
    run = _run_dir(tmp_path / "20261205_sft_yps_e3of3")
    _run_dir(tmp_path / "eval-20261205T1213Z-1-001" / "20261205_sft_yps_e3of3")  # 남은 Drive 겉 폴더 안 사본
    _run_dir(tmp_path / ".unzip-old" / "20261205_sft_yps_e1of3")  # 풀다 남은 임시 폴더
    assert find_run_dirs(tmp_path, "dev") == [run]


def test_unzip_runs_drops_the_drive_wrapper_and_keeps_an_existing_folder_with_the_same_runs(tmp_path):
    root = tmp_path / "eval_root"
    root.mkdir()
    zip_path = _drive_zip(
        tmp_path / "run-20261205T1213Z-1-001.zip", "20261205_sft_yps_e3of3", "run-20261205T1213Z-1-001"
    )
    (run,) = unzip_runs(zip_path, root, "dev")
    assert run == root / "20261205_sft_yps_e3of3"
    assert sorted(p.name for p in (run / "eval").iterdir()) == ["dev_base.jsonl", "dev_sft.jsonl"]
    assert sorted(p.name for p in root.iterdir()) == [run.name]  # 풀 때 쓴 임시 폴더는 지운다

    (run / "eval" / "judge_dev_llm.jsonl").write_text("이어서 쓸 판정\n", encoding="utf-8")
    assert unzip_runs(zip_path, root, "dev") == [run]
    assert (run / "eval" / "judge_dev_llm.jsonl").exists()  # 이미 있는 폴더는 덮어쓰지 않는다

    changed = _drive_zip(
        tmp_path / "run-20261206T0900Z-1-001.zip", run.name, "run-20261206T0900Z-1-001", sft='{"다시 생성": 1}\n'
    )
    with pytest.raises(DataValidationError, match="다릅니다"):
        unzip_runs(changed, root, "dev")  # 실행 결과가 다르면 예전 폴더를 조용히 쓰지 않는다
    assert (run / "eval" / "dev_sft.jsonl").read_text(encoding="utf-8") == "{}\n"
    assert sorted(p.name for p in root.iterdir()) == [run.name]


def test_unzip_runs_rejects_paths_outside_and_zips_without_runs(tmp_path):
    root = tmp_path / "eval_root"
    root.mkdir()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../escape/eval/dev_base.jsonl", "{}\n")
    with pytest.raises(DataValidationError, match="밖을"):
        unzip_runs(bad, root, "dev")
    assert not (tmp_path / "escape").exists()
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("wrap/readme.txt", "x")
    with pytest.raises(DataValidationError, match="실행 결과"):
        unzip_runs(empty, root, "dev")


def test_resolve_inputs_keeps_order_and_drops_duplicates(tmp_path):
    a = _run_dir(tmp_path / "a")
    b = _run_dir(tmp_path / "b")
    assert resolve_inputs([b, a, b], tmp_path / "root", "dev") == [b, a]
    upper = _drive_zip(tmp_path / "RUN.ZIP", "20261205_sft_yps_e2of3", "wrap")
    assert resolve_inputs([upper], tmp_path / "root", "dev") == [tmp_path / "root" / "20261205_sft_yps_e2of3"]
    with pytest.raises(DataValidationError, match="zip 도 폴더도"):
        resolve_inputs([tmp_path / "none.zip"], tmp_path / "root", "dev")
    (tmp_path / "no_runs").mkdir()
    with pytest.raises(DataValidationError, match="아래에 dev 실행 결과"):
        resolve_inputs([tmp_path / "no_runs"], tmp_path / "root", "dev")


def test_process_writes_the_report_into_the_run_folder_without_judges(fakes, h, tmp_path, monkeypatch):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    run_dir = tmp_path  # conftest 가 ARTIFACTS_DIR 을 tmp_path 로 둔다
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "elsewhere"))
    result = process(run_dir, "dev", client=None, ragas=False, qa_dir=None)
    assert os.environ["ARTIFACTS_DIR"] == str(tmp_path / "elsewhere")  # 끝나면 되돌린다
    assert result.judge is None and result.ragas is None
    assert result.report == run_dir.resolve() / "eval" / "report_dev.md" and result.report.exists()
    assert result.html.exists()


def test_process_all_keeps_going_after_a_failed_folder(fakes, h, tmp_path):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    broken = tmp_path / "broken"
    (broken / "eval").mkdir(parents=True)
    (broken / "eval" / "dev_base.jsonl").write_text("읽을 수 없는 줄\n", encoding="utf-8")
    results, failed = process_all([broken, tmp_path], "dev", client=None, ragas=False, qa_dir=None)
    assert failed == [broken]
    assert [r.run_dir for r in results] == [tmp_path] and results[0].report.exists()


class _FakeJudge:
    """해당 기준은 c2 만 Y, 답변 판정은 모든 기준을 verdict 로 돌려주는 심판."""

    def __init__(self, verdict="Y"):
        self.verdict = verdict
        self.requests = 0

    def key(self):
        return {"model": "fake-judge", "base_url": "http://fake"}

    def complete(self, messages):
        self.requests += 1
        if "[답]" not in messages[-1]["content"]:
            return json.dumps({c: "Y" if c == "c2_conditions" else "N" for c in CRITERIA} | {"reason": "원문"})
        return json.dumps(dict.fromkeys(CRITERIA, self.verdict) | {"reason": "이유", "evidence_sentence": "원문"})


def _copy_eval(src, dest):
    (dest / "eval").mkdir(parents=True)
    for p in (src / "eval").glob("dev_*"):
        shutil.copy2(p, dest / "eval" / p.name)


def test_process_all_uses_the_standard_file_and_stops_only_the_folder_judged_without_it(
    fakes, h, tmp_path, monkeypatch
):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    judge_stage("dev", _FakeJudge("N"))
    standard = tmp_path / "standard" / "judge_dev_standard.jsonl"
    export_standard([tmp_path], "dev", standard)
    clean, solo = tmp_path / "clean", tmp_path / "solo"
    _copy_eval(tmp_path, clean)
    _copy_eval(tmp_path, solo)
    monkeypatch.setenv("ARTIFACTS_DIR", str(solo))
    judge_stage("dev", _FakeJudge("Y"))  # 기준 없이 따로 판정한 폴더
    judge = _FakeJudge("Y")
    results, failed = process_all(
        [clean, solo], "dev", client=judge, ragas=False, standard=standard, qa_dir=None
    )
    assert failed == [solo]
    assert results[0].judge.from_standard == 9 and results[0].judge.called == 0 and judge.requests == 0
