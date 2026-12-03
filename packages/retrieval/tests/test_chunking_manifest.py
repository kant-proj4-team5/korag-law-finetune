"""chunking.py 입력 PDF 찾기: 매니페스트의 split(새 형식, 프로젝트 나눔 train · dev · val)과 split_origin(이전 형식)을 읽는다."""

import json
from hashlib import sha256

import pytest

from retrieval import chunking
from retrieval.chunking import input_documents, manifest_split, read_pdf, rows_by_file

DOCS = {"가 문서.pdf": b"%PDF-train", "나 문서.pdf": b"%PDF-dev", "다 문서.pdf": b"%PDF-val"}


def make_pdfs(tmp_path, folders=None):
    folder = tmp_path / "pdf"
    for name, data in DOCS.items():
        sub = folder / (folders[name] if folders else "a")  # 폴더 이름이 split 이 아니어도 매니페스트 값을 쓴다
        sub.mkdir(parents=True, exist_ok=True)
        (sub / name).write_bytes(data)
    return folder


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def manifest_row(number, name, **split):
    return {"doc_id": f"d_0000000{number}", "doc": name, **split, "sha256": sha256(DOCS[name]).hexdigest()}


def test_manifest_project_split_includes_dev(tmp_path):
    # 2026-12-02 데이터 파트 형식: split 이 프로젝트 나눔이고 split_origin 은 없다
    rows = [manifest_row(1, "가 문서.pdf", split="train"), manifest_row(2, "나 문서.pdf", split="dev"),
            manifest_row(3, "다 문서.pdf", split="val")]
    documents = input_documents(make_pdfs(tmp_path), write_manifest(tmp_path / "m.jsonl", rows))
    assert [(d.doc_id, d.doc, d.split) for d in documents] == [("d_00000002", "나 문서.pdf", "dev"),
                                                              ("d_00000001", "가 문서.pdf", "train"),
                                                              ("d_00000003", "다 문서.pdf", "val")]


def test_manifest_old_split_origin(tmp_path):
    rows = [manifest_row(1, "가 문서.pdf", split_origin="train"), manifest_row(2, "나 문서.pdf", split_origin="train"),
            manifest_row(3, "다 문서.pdf", split_origin="val")]
    documents = input_documents(make_pdfs(tmp_path), write_manifest(tmp_path / "m.jsonl", rows))
    assert [d.split for d in documents] == ["train", "train", "val"]


def test_manifest_split_prefers_project_split():
    # dev 문서는 KoRAG 원본으로는 train 이어서 두 값이 다를 수 있다
    assert manifest_split({"doc": "a.pdf", "split": "dev", "split_origin": "train"}) == "dev"
    assert manifest_split({"doc": "a.pdf", "split": None, "split_origin": "val"}) == "val"
    with pytest.raises(ValueError, match="없습니다"):
        manifest_split({"doc": "a.pdf"})
    with pytest.raises(ValueError, match="가 아닙니다"):
        manifest_split({"doc": "a.pdf", "split": "validation"})


def test_folder_split_without_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(chunking, "DEFAULT_MANIFESTS", ())
    folders = {"가 문서.pdf": "train", "나 문서.pdf": "dev", "다 문서.pdf": "val"}
    documents = input_documents(make_pdfs(tmp_path, folders))
    assert sorted((d.doc, d.split) for d in documents) == sorted(folders.items())


def test_dev_chunks_go_to_train_file():
    # 청크 파일은 train · val 두 개다. dev 청크가 어느 파일에도 안 쓰이고 빠지면 안 된다
    rows = [{"chunk_id": "t#0001", "split": "train"}, {"chunk_id": "d#0001", "split": "dev"},
            {"chunk_id": "v#0001", "split": "val"}]
    files = rows_by_file(rows)
    assert {name: [row["chunk_id"] for row in rows] for name, rows in files.items()} == {
        "train": ["t#0001", "d#0001"], "val": ["v#0001"]}
    assert [row["split"] for row in files["train"]] == ["train", "dev"]  # 청크의 split 값은 그대로


def test_read_pdf_rejects_unknown_split(tmp_path):
    with pytest.raises(ValueError, match="split 을 알 수 없습니다"):
        read_pdf(tmp_path / "a.pdf", "d_00000001", "a.pdf", "validation")
