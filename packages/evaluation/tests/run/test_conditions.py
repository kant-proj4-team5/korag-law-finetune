"""버전 간 비교 조건: 실행 환경 기록이 같아야 판정 시트 · 비교표를 만든다."""

import json
import re

import pytest

from common.errors import DataValidationError

ENV = {
    "base_model": "qwen@rev",
    "gpu": "NVIDIA L4",
    "packages": {"torch": "2.14.1", "transformers": "5.17.0"},
    "generation": {"max_new_tokens": 256, "do_sample": False, "enable_thinking": False},
}


def _write_env(artifacts, version, **changes):
    artifacts.mkdir(parents=True, exist_ok=True)
    env = {**ENV, "model_name": f"{version}-model", **changes}
    (artifacts / f"dev_{version}.env.json").write_text(json.dumps(env), encoding="utf-8")


def _run_both(fakes, h):
    ev = h.evaluator(fakes, overlap_count=0)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    return ev


def test_same_environment_is_written_in_the_report(fakes, artifacts, h):
    ev = _run_both(fakes, h)
    _write_env(artifacts, "base")
    _write_env(artifacts, "sft")  # 모델명(어댑터)은 달라도 된다
    report = ev.compare("dev")
    assert "실행 환경 (모든 실행 같음): GPU NVIDIA L4 · torch 2.14.1, transformers 5.17.0" in report


def test_report_marks_environment_unknown_without_records(fakes, artifacts, h):
    report = _run_both(fakes, h).compare("dev")
    assert "실행 환경: 확인 안 됨 (기록 없음)" in report


def test_different_gpu_stops_sheet_and_report(fakes, artifacts, h):
    ev = _run_both(fakes, h)
    _write_env(artifacts, "base")
    _write_env(artifacts, "sft", gpu="Tesla T4")
    with pytest.raises(DataValidationError, match="gpu: base=NVIDIA L4 / sft=Tesla T4"):
        ev.make_sheet("dev")
    with pytest.raises(DataValidationError, match="실행 환경이 다릅니다"):
        ev.compare("dev")


def test_different_package_version_stops_report(fakes, artifacts, h):
    ev = _run_both(fakes, h)
    _write_env(artifacts, "base")
    _write_env(artifacts, "sft", packages={"torch": "2.15.0", "transformers": "5.17.0"})
    with pytest.raises(DataValidationError, match=re.escape("packages: base=torch=2.14.1")):
        ev.compare("dev")


def test_record_on_one_version_only_stops_report(fakes, artifacts, h):
    ev = _run_both(fakes, h)
    _write_env(artifacts, "base")
    with pytest.raises(DataValidationError, match=r"\['sft'\] 에 없습니다"):
        ev.compare("dev")


def test_leftover_mock_run_is_not_checked(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=0)
    for v in ("mock", "base", "sft"):
        ev.run("dev", v)
    _write_env(artifacts, "base")
    _write_env(artifacts, "sft")  # mock 에는 환경 기록이 없다
    ev.make_sheet("dev")
    assert "실행 환경 (모든 실행 같음)" in ev.compare("dev")
