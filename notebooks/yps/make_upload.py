"""Colab 노트북용 Drive 업로드 폴더를 만든다 (컨텍스트 비교 · 파인튜닝 비교 노트북 공용).

만드는 것 (출력 폴더를 Drive 의 DATA_DIR 에 그대로 올린다):
  data/dev_items.jsonl     개발 문항 (common.types.QAItem 모양: qid · split=dev · sources · question · answer · gold_chunks)
  data/train_items.jsonl   (--with-train) 학습에 쓰는 train 골든데이터셋을 이어 붙인 것 (SFT 학습 문항 후보, 기본 train 파일은 뺀다).
                           dev_items 와 달리 골든데이터셋 행을 그대로 둔다 (id · contexts · question_type 등). 원본 파일은 prepare_info 의 train_files
  data/prepare_info.json   만든 시각 · 코드 커밋 · 데이터 파일 해시 · 문항 id (팀원끼리 같은 업로드인지 맞춰 볼 때)
                           val_qids: 개발 문항 중 기본 파일이 아닌 dev 파일(_hard) 출신. 파인튜닝 노트북이 val loss(진단용)에 쓴다
  pdfs/<doc>               개발 문서 PDF (컨텍스트 노트북의 A 형식 지문. B 형식 · 학습은 gold_chunks 를 쓴다)
  code.zip                 작업 트리의 common · generation · evaluation 소스 + 이 폴더의 colab_data.py · colab_eval.py

골든데이터셋은 저장소에 올리지 않고 따로 받아 둔 폴더에서 읽는다 (팀 결정 2026-12-07). PDF 는 git 에 없으므로 데이터 모듈 README 대로 먼저 내려받는다.
  골든데이터셋  artifacts/golden_dataset/qa/<split>/law_golden_dataset_<split>*.jsonl (기본 파일 + _hard 처럼 이름을 붙인 추가 파일)
  PDF          packages/data/raw/pdf/<split>/<doc>
dev 는 모든 파일의 문항을 넣는다. 근거 문서가 없는 예외 문항(question_type '예외:', 범위 밖 · 인젝션 등)도 넣는다:
지문 없이(또는 일부러 넣은 오답 청크만으로) 모델을 불러 거절 · 되묻기를 본다 (2026-12-07 결정).
train 은 기본 파일(law_golden_dataset_train.jsonl)을 학습에 쓰지 않는다 (데이터 팀 결정 2026-12-05, TRAIN_INCLUDE_BASE).

이 파일과 colab_data.py · colab_eval.py 는 같은 폴더에 둔다. 저장소 안이면 어느 폴더에서 실행해도 된다 (저장소 루트는 git 으로 찾는다).
출력 기본값은 artifacts/evaluation/colab_evaluation/ (git 에 올라가지 않는 곳).

  uv run python <이 파일> --all --with-train              # 개발 문항 전체 + SFT (팀 공유본)
  uv run python <이 파일> --ids 3363,5870                 # 일부 문항만 (시험용)
  uv run python <이 파일> --all --with-train --out D:/upload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 두 노트북이 같이 쓰는 입력 형식 · 생성 코드. code.zip 맨 위에 넣는다
SHARED = (HERE / "colab_data.py", HERE / "colab_eval.py")
CODE_DIRS = ("packages/common/src/common", "packages/generation/src/generation", "packages/evaluation/src/evaluation")
RAW = "packages/data/raw"  # PDF (raw/pdf/<split>/<doc>)
GOLDEN = "artifacts/golden_dataset/qa"  # 따로 받은 골든데이터셋 (git 밖). 저장소 루트 기준
DEFAULT_OUT = "artifacts/evaluation/colab_evaluation"
TRAIN_INCLUDE_BASE = False
"""기본 골든 train 을 학습 후보에 넣을지. 데이터 모듈 korag.py 의 같은 이름 설정을 따른다 (기본 train 답은 서비스 프롬프트 형식이 아니다)."""
DATA_SUBDIR = "data"  # 입력 데이터(dev_items · train_items · prepare_info)를 모으는 하위 폴더. 노트북의 INPUT_DIR
# 예전에 출력 폴더 바로 아래 두던 파일 (train/ 폴더와 함께 지운다)
OLD_LAYOUT = ("dev_items.jsonl", "prepare_info.json", "chunks.jsonl")
# 골든 contexts → QAItem.gold_chunks
GOLD_CHUNK_FIELDS = ("doc_id", "doc", "pages", "chunk_id", "chunk_text", "evidence")
EXCEPTION_PREFIX = "예외:"  # 근거 문서가 없어도 되는 예외 문항의 question_type 머리 (데이터 모듈 korag.py 와 같다)


def git_text(repo: Path, *args: str) -> str:
    """저장소(repo)에서 git 명령을 실행한 출력."""
    run = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)  # noqa: S603, S607
    return run.stdout.strip()


def find_repo() -> Path:
    """이 파일이 든 저장소의 루트."""
    try:
        repo = Path(git_text(HERE, "rev-parse", "--show-toplevel"))
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"저장소 안에서 실행해야 합니다 (git 루트를 찾지 못함: {e})") from e
    if not all((repo / d).is_dir() for d in CODE_DIRS):
        raise SystemExit(f"팀 저장소가 아닙니다 (패키지 소스가 없음): {repo}")
    return repo


def golden_files(repo: Path, split: str) -> list[Path]:
    """따로 받은 골든데이터셋 파일 (기본 파일 먼저, 이름순). train 은 TRAIN_INCLUDE_BASE 가 False 면 기본 파일을 뺀다."""
    paths = sorted((repo / GOLDEN / split).glob(f"law_golden_dataset_{split}*.jsonl"))
    if split == "train" and not TRAIN_INCLUDE_BASE:
        paths = [p for p in paths if p.stem != f"law_golden_dataset_{split}"]
    if not paths:
        raise SystemExit(f"골든데이터셋이 없습니다: {repo / GOLDEN / split} (따로 받은 골든데이터셋을 여기에 둔다)")
    return paths


def sha256(path: Path) -> str:
    """파일 내용의 SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_golden(paths: Iterable[Path]) -> dict[str, dict]:
    """골든데이터셋 문항 (id → 행, 파일 · 줄 순서 유지). 같은 id 가 두 번 나오면 멈춘다."""
    out: dict[str, dict] = {}
    for path in paths:
        for r in map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").splitlines())):
            if r["id"] in out:
                raise SystemExit(f"같은 문항 id 가 두 번 있습니다: {r['id']} ({path.name})")
            out[r["id"]] = r
    return out


def read_ids(ids: str | None, ids_file: Path | None) -> list[str]:
    """--ids 또는 --ids-file 의 문항 id (적은 순서 그대로, 중복 제거)."""
    if not ids and not ids_file:
        raise SystemExit("문항을 고르세요: --all · --ids · --ids-file")
    raw = ids.split(",") if ids else ids_file.read_text(encoding="utf-8").split()
    out: list[str] = []
    for i in (x.strip() for x in raw):
        if i and i not in out:
            out.append(i)
    if not out:
        raise SystemExit("문항 id 가 비어 있습니다")
    return out


def build_items(ids: list[str], golden: dict[str, dict]) -> list[dict]:
    """골든데이터셋에서 id 순서대로 문항을 뽑아 QAItem 모양으로 바꾼다 (contexts 는 gold_chunks 로, 그 밖의 칸은 버린다)."""
    missing = [i for i in ids if i not in golden]
    if missing:
        raise SystemExit(f"dev 골든데이터셋에 없는 id: {missing}")
    wrong = [i for i in ids if golden[i]["split"] != "dev"]
    if wrong:
        raise SystemExit(f"split 이 dev 가 아닌 문항: {wrong}")
    not_exception = [
        i for i in ids if not golden[i]["sources"] and not str(golden[i]["question_type"]).startswith(EXCEPTION_PREFIX)
    ]
    if not_exception:
        raise SystemExit(f"근거 문서가 없는데 예외 문항('{EXCEPTION_PREFIX}')이 아닌 문항: {not_exception[:5]}")
    # 근거 문서가 없는 예외 문항은 contexts 가 없어도 된다 (지문 없이 모델을 부른다)
    no_chunks = [i for i in ids if golden[i]["sources"] and not golden[i].get("contexts")]
    if no_chunks:
        raise SystemExit(
            f"contexts(gold_chunks)가 없는 문항 {len(no_chunks)}개: {no_chunks[:5]} (B 형식 지문을 만들 수 없다)"
        )
    return [
        {
            "qid": r["id"],
            "split": "dev",
            "sources": r["sources"],
            "question": r["question"],
            "answer": r["answer"],
            "gold_chunks": [{k: c.get(k, []) for k in GOLD_CHUNK_FIELDS} for c in r.get("contexts") or []],
        }
        for r in (golden[i] for i in ids)
    ]


def _question_key(text: str) -> str:
    """같은 질문인지 볼 때 쓰는 키: 공백을 모두 뺀다."""
    return "".join(text.split())


def check_train_split(train_rows: list[dict], dev_rows: list[dict], val_rows: list[dict]) -> None:
    """학습 문항이 개발 · 최종 문항과 문서 · 질문을 나눠 쓰는지 본다. 겹치면 멈춘다 (문서 단위 분할, 평가 데이터 유출 방지).

    학습 문서는 근거 문서와 contexts 문서를 모두 센다. 개발 · 최종은 근거 문서만 센다 (검색 지문은 학습 대상이 아니다).
    """
    train_docs = {c["doc"] for r in train_rows for c in [*r["sources"], *(r.get("contexts") or [])]}
    train_questions = {_question_key(r["question"]) for r in train_rows}
    for split, rows in (("dev", dev_rows), ("val", val_rows)):
        if overlap := train_docs & {s["doc"] for r in rows for s in r["sources"]}:
            raise SystemExit(f"train 과 {split} 에 같은 문서가 있습니다 (문서 단위 분할 위반): {sorted(overlap)}")
        same = [r["id"] for r in rows if _question_key(r["question"]) in train_questions]
        if same:
            raise SystemExit(f"train 에 {split} 문항과 같은 질문이 있습니다: {same[:5]} (전체 {len(same)}개)")


def docs_of(rows: Iterable[dict], split: str) -> dict[str, str]:
    """문항들의 근거 문서 이름 → 분할 (PDF 폴더 이름)."""
    return {s["doc"]: split for r in rows for s in r["sources"]}


def write_pdfs(repo: Path, docs: dict[str, str], out: Path) -> list[str]:
    """PDF 를 out/pdfs 에 새로 쓴다 (예전 파일은 지운다). 쓴 파일 이름 목록."""
    missing = [f"{split}/{name}" for name, split in docs.items() if not (repo / RAW / "pdf" / split / name).is_file()]
    if missing:
        raise SystemExit(
            f"PDF {len(missing)}개가 {RAW}/pdf 에 없습니다 (packages/data/src/data/README.md 대로 내려받는다). "
            f"예: {missing[:3]}"
        )
    shutil.rmtree(out / "pdfs", ignore_errors=True)
    (out / "pdfs").mkdir(parents=True)
    for name, split in sorted(docs.items()):
        shutil.copyfile(repo / RAW / "pdf" / split / name, out / "pdfs" / name)
    return sorted(docs)


def write_code_zip(repo: Path, out: Path) -> None:
    """작업 트리의 패키지 소스 + colab_data.py · colab_eval.py 를 zip 하나로 (Colab 에서 풀어 sys.path 에 넣는다)."""
    if missing := [f.name for f in SHARED if not f.is_file()]:
        raise SystemExit(f"{missing} 가 이 스크립트 옆에 없습니다: {HERE}")
    with zipfile.ZipFile(out / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in SHARED:
            z.write(f, f.name)
        for d in CODE_DIRS:
            src = repo / d
            for f in sorted(src.rglob("*.py")):
                if "__pycache__" not in f.parts:
                    z.write(f, f.relative_to(src.parent).as_posix())


def main() -> None:
    """커맨드라인 진입점."""
    sys.stdout.reconfigure(encoding="utf-8")  # 한글 Windows 콘솔
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--all", action="store_true", help="dev 골든데이터셋 문항 전체 (근거 문서가 없는 예외 문항 포함, 파일 순서)"
    )
    p.add_argument("--ids", help="문항 id, 쉼표로 구분 (예: 3363,5870)")
    p.add_argument("--ids-file", type=Path, help="문항 id 를 한 줄에 하나씩 적은 파일")
    p.add_argument(
        "--with-train", action="store_true", help="SFT 용 train 골든데이터셋도 넣는다 (기본 train 파일은 뺀다)"
    )
    p.add_argument("--out", type=Path, help=f"출력 폴더 (기본: <저장소>/{DEFAULT_OUT})")
    args = p.parse_args()

    repo = find_repo()
    out = (args.out or repo / DEFAULT_OUT).resolve()
    dev_files = golden_files(repo, "dev")
    golden = read_golden(dev_files)
    ids = list(golden) if args.all else read_ids(args.ids, args.ids_file)
    items = build_items(ids, golden)
    no_sources = [it["qid"] for it in items if not it["sources"]]  # 근거 문서가 없는 예외 문항
    # val loss 용: 학습 답(train hard 파일)과 같은 형식인 dev 추가 파일 문항. 기본 dev 파일은 답 형식이 달라 손실에 형식 차이가 섞인다
    extra_ids = set(read_golden(f for f in dev_files if f.stem != "law_golden_dataset_dev"))
    val_qids = [i for i in ids if i in extra_ids]

    docs = docs_of(items, "dev")
    data_files = {f.relative_to(repo).as_posix(): sha256(f) for f in dev_files}
    train_files: list[Path] = []
    if args.with_train:
        train_files = golden_files(repo, "train")
        train_rows = list(read_golden(train_files).values())
        # 개발 문항은 전체(--all 이 아니어도)와, 최종 평가 문항은 val 골든데이터셋 전체와 비교한다
        check_train_split(train_rows, list(golden.values()), list(read_golden(golden_files(repo, "val")).values()))
        data_files |= {f.relative_to(repo).as_posix(): sha256(f) for f in train_files}

    data_dir = out / DATA_SUBDIR
    data_dir.mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(exist_ok=True)  # Drive 와 같은 자리: 내려받은 실행 폴더(eval/<STAMP>_...)를 여기에 푼다
    for name in OLD_LAYOUT:
        (out / name).unlink(missing_ok=True)
    shutil.rmtree(out / "train", ignore_errors=True)
    with (data_dir / "dev_items.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    (data_dir / "train_items.jsonl").unlink(missing_ok=True)
    if train_files:
        with (data_dir / "train_items.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows)
    pdfs = write_pdfs(repo, docs, out)
    write_code_zip(repo, out)

    info = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": git_text(repo, "rev-parse", "HEAD"),
        "code_dirty": bool(
            git_text(repo, "status", "--porcelain", "--", *CODE_DIRS, *(f.relative_to(repo).as_posix() for f in SHARED))
        ),
        "code_zip_sha256": sha256(out / "code.zip"),
        "data_files": data_files,
        "qids": ids,
        "val_qids": val_qids,
        "dev_no_sources": no_sources,
        "dev_docs": sorted(docs_of(items, "dev")),
        "with_train": args.with_train,
        "train_files": [f.name for f in train_files],
        "train_include_base": TRAIN_INCLUDE_BASE,
        "pdfs": pdfs,
    }
    (data_dir / "prepare_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    n_train = len(train_rows) if train_files else 0
    print(
        f"개발 {len(items)}문항 (근거 문서 없는 예외 {len(no_sources)}개 포함) · PDF {len(pdfs)}개"
        f"{f' · train {n_train}문항 ({len(train_files)}개 파일)' if train_files else ''} → {out}"
    )
    print(
        f"코드 {info['code_commit'][:12]}{' (커밋 안 된 변경 포함)' if info['code_dirty'] else ''}"
    )
    print("이 폴더의 내용을 Drive 의 DATA_DIR 에 올린다 (eval/ · sft/ 결과 폴더는 그대로 둔다)")
    print(
        "Drive 의 DATA_DIR 바로 아래에 예전 dev_items.jsonl · prepare_info.json · train/ 이 있으면 지운다 (지금은 data/ 아래)"
    )


if __name__ == "__main__":
    main()
