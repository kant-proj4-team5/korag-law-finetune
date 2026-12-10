"""발제문 결과물 점검 (7장 산출물, 8장 평가표).  uv run python -m app.cli check-deliverables

목업 상태에서는 대부분 '미완료'로 나온다. 각 파트가 채워지면 하나씩 '완료'로 바뀐다 (팀 진행 상황표).
자동으로 확인할 수 없는 것(발표자료, 원문 대조의 질)은 '사람 확인'으로 표시한다.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import re
from dataclasses import dataclass
from pathlib import Path

from common.constants import MIN_CRITERIA, MIN_FINAL_JUDGED, MIN_PREFERENCE_PAIRS
from common.io import artifacts_dir

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Check:
    area: str  # 평가표 항목
    item: str
    ok: bool | None  # None = 사람이 확인
    detail: str


def _try(fn):
    try:
        return fn(), None
    except Exception as e:  # 점검 도구라 실패 이유를 결과에 그대로 적는다
        return None, f"{type(e).__name__}: {e}"


def eval_items_hash(dp) -> dict[str, str]:
    """평가 문항 목록(qid 순서)의 해시. SFT 기록에 남겨 두고, 나중에 같은지 대조해 '학습 전 고정'을 확인한다."""
    return {s: hashlib.sha256("\n".join(i.qid for i in dp.load_eval_items(s)).encode()).hexdigest() for s in ("dev", "final")}


def _run(stage: str, version: str) -> list[dict] | None:
    p = artifacts_dir("eval", f"{stage}_{version}.jsonl")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else None


def _run_check(area: str, item: str, stage: str, version: str, hint: str) -> Check:
    rows = _run(stage, version)
    if rows is None:
        return Check(area, item, False, f"{stage}_{version}.jsonl 없음 → {hint}")
    ok = sum(r.get("status") == "ok" for r in rows)
    return Check(area, item, ok > 0, f"전체 {len(rows)} · 성공 {ok} · 실패 {len(rows) - ok}")


def _same_inputs(stage: str) -> tuple[bool, str]:
    a, b = _run(stage, "base"), _run(stage, "sft")
    if a is None or b is None:
        return False, f"{stage}_base / {stage}_sft 결과가 모두 있어야 함"
    if [r["qid"] for r in a] != [r["qid"] for r in b]:
        return False, "두 버전의 문항 목록이 다름"
    diff = [x["qid"] for x, y in zip(a, b) if x.get("retrieved_ids") != y.get("retrieved_ids")]
    return (not diff), ("같은 지문·순서" if not diff else f"지문이 다른 문항 {len(diff)}개: {diff[:3]}")


def _judged_final() -> tuple[int, str]:
    path = artifacts_dir("eval", "judge_final.csv")
    if not path.exists():
        return 0, "judge_final.csv 없음"
    from evaluation import CRITERIA

    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # 평가 모듈은 그 문항에 해당하지 않는 기준(applies=N)을 '-' 로 적는다. 빈칸(판정 전)만 판정하지 않은 것으로 본다
    done = lambda r, v, c: (r.get(f"{v}_{c}") or "").strip().upper() in ("Y", "N", "-")  # noqa: E731
    n = sum(all(done(r, v, c) for v in ("base", "sft") for c in CRITERIA) for r in rows)
    return n, f"base·sft 모두 판정을 끝낸 문항 {n}개 (해당 없는 기준 '-' 포함)"


def check_all() -> list[Check]:
    import data
    import evaluation
    import generation.endpoint as endpoint
    import retrieval
    import service

    out: list[Check] = []
    provider, err = _try(data.create_data_provider)
    is_mock = (provider is None) or type(provider).__name__.startswith("Mock")

    # 1. 문제 정의와 기본 모델
    out.append(Check("1 문제 정의", f"판정 기준 {MIN_CRITERIA}개 이상", len(evaluation.CRITERIA) >= MIN_CRITERIA,
                     f"지금 {len(evaluation.CRITERIA)}개 (evaluation/criteria.py)"))
    out.append(_run_check("1 문제 정의", "개발 문항 기본 모델 답변", "dev", "base", "eval-run --stage dev --version base"))

    # 2. 학습·평가 자료 분리
    out.append(Check("2 자료 분리", "실제 데이터 사용 (목업 아님)", not is_mock, err or type(provider).__name__))
    if not is_mock:
        from common.checks import validate_split

        _, e = _try(lambda: validate_split({s: provider.load_items(s) for s in ("train", "dev", "final")}))
        out.append(Check("2 자료 분리", "문서 단위 분할·qid 유일", e is None, e or "통과"))

    # 3. SFT (+ 평가 문항이 학습 때와 같은지)
    comps = sorted(artifacts_dir("finetune").glob("sft_run/comparison-*.json"))
    rec = json.loads(comps[-1].read_text(encoding="utf-8")) if comps else {}
    out.append(Check("3 SFT", "SFT 1회 완료 (스텝·학습 전후 답변 기록)", bool(rec.get("global_step")) and "sft" in rec,
                     comps[-1].name if comps else "sft_colab.ipynb 실행 결과 없음"))
    if rec and not is_mock:
        now, e = _try(lambda: eval_items_hash(provider))
        same = e is None and rec.get("eval_items_sha256") == now
        out.append(Check("2 자료 분리", "평가 문항이 SFT 학습 때와 같음 (학습 전 고정)", same,
                         e or ("같음" if same else "SFT 이후 평가 문항이 바뀌었거나 기록이 없음")))

    # 4. 선호쌍
    pairs, e = (None, "목업 데이터") if is_mock else _try(provider.load_preference_pairs)
    out.append(Check("4 선호쌍", f"{MIN_PREFERENCE_PAIRS}쌍 이상 + 원문 근거·선호 이유",
                     bool(pairs) and len(pairs) >= MIN_PREFERENCE_PAIRS, e or f"{len(pairs)}쌍"))

    # 5. 지정 원문 학습 전후 비교
    out.append(_run_check("5 학습 효과 비교", "개발 문항 SFT 답변", "dev", "sft", "eval-run --stage dev --version sft"))
    ok, d = _same_inputs("dev")
    out.append(Check("5 학습 효과 비교", "base·sft 같은 입력", ok, d))

    # 6. 제출 모델 복원
    sub = artifacts_dir("finetune", "submission.json")
    sha = json.loads(sub.read_text(encoding="utf-8")).get("sha", "") if sub.exists() else ""
    out.append(Check("6 제출·복원", "제출 커밋 40자리 SHA", bool(re.fullmatch(r"[0-9a-f]{40}", sha)), sha or "submission.json 없음"))
    rr_path = artifacts_dir("finetune", "restore_record.json")
    rr = json.loads(rr_path.read_text(encoding="utf-8")) if rr_path.exists() else {}
    ok = rr.get("match") is True and bool(sha) and rr.get("sha") == sha
    out.append(Check("6 제출·복원", "새 Colab 에서 제출 SHA 로 복원, 답변 일치", ok,
                     "없음" if not rr else ("일치" if ok else f"복원 SHA {rr.get('sha')} ≠ 제출 SHA {sha} 또는 답변 불일치")))

    # 7. 서비스 탑재
    retr, e = (None, err) if provider is None else _try(lambda: retrieval.create_retriever(provider.load_corpus()))
    impl = {
        "검색 실제 구현": (e is None and retr is not None and not type(retr).__name__.startswith("Mock"), e),
        "Endpoint 호출 구현": ("NotImplementedError" not in inspect.getsource(endpoint.call_endpoint), None),
        "Langfuse 기록 구현": ("NotImplementedError" not in inspect.getsource(service.LangfuseTracer.__init__), None),
    }
    for k, (v, e) in impl.items():
        out.append(Check("7 서비스", k, v, e or ("구현됨" if v else "목업·TODO")))

    # 8·9. 최종 평가
    ok, d = _same_inputs("final")
    out.append(Check("8 검색 환경 비교", "최종 평가 base·sft 같은 검색 지문·순서", ok, d))
    n, d = _judged_final()
    out.append(Check("9 최종 평가", f"서로 다른 {MIN_FINAL_JUDGED}문항 이상 원문 대조", n >= MIN_FINAL_JUDGED, d))

    # 10. README·발표
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for key, pat in {"서비스 대상": r"서비스 대상\s*:\s*(?!TODO)\S",
                     "Hub 제출 커밋 링크": r"huggingface\.co/aicampusLLM/team\d\d/(tree|commit)/[0-9a-f]{40}",
                     "Langfuse trace 링크": r"langfuse\.com/\S*trace"}.items():
        out.append(Check("10 README", key, bool(re.search(pat, readme)), "README.md"))
    out.append(Check("10 발표", "발표자료(PPT/PDF)·구성원별 기여", None, "사람 확인"))
    return out


def print_report(checks: list[Check]) -> bool:
    mark = {True: "완료  ", False: "미완료", None: "사람 확인"}
    for c in checks:
        print(f"[{mark[c.ok]}] {c.area:12} {c.item} — {c.detail}")
    done = sum(c.ok is True for c in checks)
    todo = sum(c.ok is False for c in checks)
    print(f"\n완료 {done} / 미완료 {todo} / 사람 확인 {sum(c.ok is None for c in checks)}")
    return todo == 0
