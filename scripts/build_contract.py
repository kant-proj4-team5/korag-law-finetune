"""인터페이스 계약 추출 → contracts/contract.json (저장소에 올림) + contracts/viewer.html (올리지 않음)

  uv run python scripts/build_contract.py

코드가 원본이다. 타입·인터페이스·오류·수업 상수·진입점 시그니처·HTTP 경로는 코드에서 읽고,
모듈 설명·흐름·규칙(MODULES, FLOWS, FILES)만 여기 손으로 적는다.
각 모듈의 실험 설정 값은 넣지 않는다 (계약 파일이 매번 바뀌어 머지 충돌이 나지 않게).
app/tests/test_contract_file.py 가 contract.json 이 코드와 같은지 확인한다.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
import typing
from pathlib import Path

from pydantic import BaseModel

from common.constants import MAX_INPUT_TOKENS, MAX_NEW_TOKENS, MAX_TOTAL_TOKENS  # 아래 문장의 숫자가 상수와 어긋나지 않게

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "contracts" / "contract.json"
OUT_HTML = ROOT / "contracts" / "viewer.html"
TEMPLATE = Path(__file__).with_name("viewer_template.html")

MODULES = [
    {"id": "data", "name": "데이터", "folder": "packages/data/", "owner": "1. 데이터 파이프라인", "iface": "DataProvider",
     "entry": "data.create_data_provider",
     "scope": "다운로드, PDF 추출, 정제, 문서 단위 분할, 검색 코퍼스, 선호쌍 3쌍 이상 작성",
     "cli": ["uv run python -m app.cli prepare-data"], "types": ["Page", "DocMetadata", "QAItem", "GoldChunk", "Evidence", "PreferencePair", "Passage", "Split", "Stage"],
     "rules": ["같은 문서의 문항은 한 split 에만. gold_chunks 의 청크 문서(오답 청크 포함)도 센다 (common.checks.validate_split)",
               "평가 문항(dev·final)은 학습 전에 고정하고 매번 같은 목록·순서로 돌려준다",
               "선호쌍은 common.checks.validate_preference_pairs 를 통과해야 한다 (3쌍 이상, 학습 문항, 근거 문장이 학습 입력(gold_chunks, 없으면 근거 쪽)에 있음)",
               "코퍼스에는 질문·정답을 넣지 않는다. 버린 문항은 이유와 함께 남긴다",
               "Page 의 doc_type·metadata 는 문서 목록(law_doc_manifest.jsonl)과 같은 구조. 같은 문서의 쪽은 같은 값, 모르면 None (빈 문자열 금지)",
               "QAItem.gold_chunks 는 골든데이터셋 contexts 를 옮긴다. evidence 가 있으면 근거 청크(문서는 sources 안, 근거 문장은 청크 본문에 그대로), 비면 일부러 넣은 오답 청크",
               "sources 빈 목록은 근거 문서가 없는 train 예외 문항만 (dev · final 은 sources 필수)"]},
    {"id": "retrieval", "name": "검색", "folder": "packages/retrieval/", "owner": "2. 검색", "iface": "Retriever",
     "entry": "retrieval.create_retriever",
     "scope": "청크, 인덱스, 리트리버(BM25) + (벡터 검색, 리랭킹)", "cli": [], "types": ["Page", "Passage", "DocMetadata"],
     "rules": ["점수 내림차순, rank 1부터, 최대 k개. 같은 입력이면 같은 chunk_id",
               "근거가 없으면 빈 리스트(실패 아님), 빈 질문은 RetrievalError, 코퍼스가 비면 IndexNotReadyError",
               "as_langchain(k) 는 같은 검색을 LangChain 검색기로 (Document.metadata = Passage 필드)",
               "Page 의 doc_type·metadata 가 있으면 Passage 에 그대로 옮긴다. 단 metadata.parquet 은 검색 인덱스·프롬프트에 쓰지 않는다 (규칙 3)",
               "Passage.pages 에 지문이 걸친 쪽을 모두 넣는다. 이웃 청크를 합친 지문은 조각들의 쪽을 합친다 (page 는 첫 쪽)"]},
    {"id": "generation", "name": "답변 생성", "folder": "packages/generation/", "owner": "3. 답변 생성", "iface": "Generator",
     "entry": "generation.create_generator",
     "scope": "컨텍스트 조립, 프롬프트 템플릿, Endpoint 호출", "cli": [], "types": ["Passage", "GenerationResult"],
     "rules": [f"지문 순서를 바꾸지 않는다. 실제 입력(채팅 템플릿 포함) ≤ {MAX_INPUT_TOKENS:,}토큰",
               "학습(SFT·DPO)과 추론이 같은 build_messages() 를 쓴다",
               "프롬프트 A(지정 원문)/B(검색 지문 · gold_chunks)는 gold 인자로만 고른다 (기본 B). 지문의 score·rank 로 추측하지 않는다",
               "모든 버전(base·sft·dpo)에 같은 생성 설정. 정답(answer)은 입력에 넣지 않는다",
               "빈 답·<think> 남은 답·끊긴 답은 OutputInvalidError. 빈 passages 는 ValueError"]},
    {"id": "service", "name": "백엔드 서비스", "folder": "packages/service/", "owner": "4. 백엔드 서비스", "iface": "QAService",
     "entry": "service.create_qa_service",
     "scope": "FastAPI, 체인, Langfuse, 오류 처리", "cli": ["uv run uvicorn app.api:create_app --factory --reload"],
     "types": ["QueryRequest", "QueryResponse", "Source"],
     "rules": ["사용자는 질문만 보낸다. 검색·생성·응답이 하나의 Langfuse trace 에",
               "sources 는 실제로 모델 입력에 들어간 지문 기준. 쪽은 Passage 의 page 와 all_pages(→ Source.pages)",
               "예상한 실패는 status=error + error_code + HTTP 상태, 예상 못 한 예외는 app 이 500 QueryResponse 로",
               "검색 결과가 없으면 모델을 부르지 않고 status=no_context"]},
    {"id": "evaluation", "name": "평가", "folder": "packages/evaluation/", "owner": "5. 평가", "iface": "Evaluator",
     "entry": "evaluation.create_evaluator",
     "scope": "판정 기준, 평가 실행기, 비교표, 버전 선택",
     "cli": ["uv run python -m app.cli eval-run --stage dev|final --version base|sft|dpo|mock",
             "uv run python -m app.cli eval-sheet --stage dev|final", "uv run python -m app.cli eval-compare --stage dev|final",
             "uv run python -m app.cli eval-search --name <이름>", "uv run python -m app.cli eval-search-compare"],
     "types": ["QAItem", "Passage", "GenerationResult", "Stage"],
     "rules": ["고정 평가 문항 전체를 실행, 실패 문항도 status=error 로 남긴다",
               "final 은 검색을 한 번만 해 저장하고 모든 버전이 같은 지문·순서를 받는다",
               "버전 간 입력이 다르면 비교표를 만들지 않는다. 판정 기준 2개 이상, 최종 20문항 이상 직접 대조",
               "근거 쪽이 지문에 들었는지는 Passage.all_pages 로 본다 (첫 쪽 page 만 보지 않는다)"]},
    {"id": "finetuning", "name": "파인튜닝", "folder": "notebooks/", "owner": "3. 답변 생성 (+ DPO 희망자)",
     "iface": None, "entry": None,
     "scope": "Colab L4 노트북: SFT(필수, QLoRA r≤16), DPO(선택), 팀 브랜치 제출, 새 Colab 복원 확인",
     "cli": ["uv run python -m app.cli build-sft-data", "notebooks/sft_colab.ipynb",
             "notebooks/dpo_colab.ipynb (선택)"],
     "types": ["QAItem", "PreferencePair"],
     "rules": ["기본 모델·리비전·채팅 템플릿·r>16 변경은 학습 전에 튜터 확인",
               f"길이를 자르지 않는다 (입력+{MAX_NEW_TOKENS} > {MAX_TOTAL_TOKENS:,}, 답변 > {MAX_NEW_TOKENS} 이면 에러). 답변 토큰에만 손실",
               "손실 NaN/inf·스텝 미달·제출 파일 4종 누락이면 멈춘다 (generation.finetune.checks)",
               "main 브랜치 금지. 새 Colab 에서 같은 SHA 로 입력·답변이 학습 직후와 같아야 한다"]},
]

FLOWS = [
    {"id": "f-corpus", "from": "data", "to": "retrieval", "label": "corpus", "types": ["Page"],
     "via": "app 이 data.load_corpus() 를 retrieval.create_retriever(corpus) 에 넘김", "rules": ["질문·정답은 코퍼스에 없다"]},
    {"id": "f-passage", "from": "retrieval", "to": "generation", "label": "Passage", "types": ["Passage"],
     "via": "service·evaluation 이 retrieve() 결과를 generate() 에 넘김", "rules": ["순서 = 우선순위, 바꾸지 않는다", "빈 리스트면 생성하지 않는다"]},
    {"id": "f-gen", "from": "generation", "to": "service", "label": "GenerationResult", "types": ["GenerationResult"],
     "via": "generate(question, passages, version)", "rules": ["used_passages 로 출처를 만든다", "실패는 common.errors 예외"]},
    {"id": "f-http", "from": "service", "to": "user", "label": "HTTP", "types": ["QueryRequest", "QueryResponse"],
     "via": "POST /query · GET /health", "rules": ["질문 1~500자(앞뒤 공백 제거), 모르는 필드는 422", "오류도 QueryResponse 형식"]},
    {"id": "f-train", "from": "data", "to": "finetuning", "label": "build-sft-data", "types": ["QAItem", "GoldChunk", "PreferencePair"],
     "via": "app.cli build-sft-data → artifacts/finetune/", "rules": ["train 문서만", "SFT · DPO 입력은 generation.build_messages(질문, gold_chunks 지문). 쪽 전체로 대신하지 않는다",
                                                                  "gold_chunks 가 없는 문항은 학습에서 빼고 sft_excluded.jsonl 에 이유(no_gold_chunks)를 남긴다. 선호쌍 문항에 없으면 그 쌍만 dpo_pairs.jsonl 에서 빼고 경고 (SFT 는 계속)"]},
    {"id": "f-hub", "from": "finetuning", "to": "endpoint", "label": "40자리 SHA", "types": [],
     "via": "aicampusLLM/teamNN 개인 브랜치 → 튜터 배포 요청", "rules": ["제출 파일 4종", "튜터 회신의 주소·모델명을 .env 에"]},
    {"id": "f-call", "from": "endpoint", "to": "generation", "label": "/v1/chat/completions", "types": [],
     "via": "Bearer HF_TOKEN (팀 호출 토큰), vLLM", "rules": [f"입력+출력 {MAX_TOTAL_TOKENS:,}토큰, max_tokens {MAX_NEW_TOKENS}, enable_thinking False", "첫 요청 503 = 잠든 Endpoint, 409 = 팀 모델 미배포"]},
    {"id": "f-eval", "from": "generation", "to": "evaluation", "label": "generate()", "types": ["GenerationResult", "QAItem"],
     "via": "app 이 data·retrieval·generation 을 evaluation.create_evaluator 에 넘김", "rules": ["정답은 판정용 결과 파일에만", "base·sft 같은 입력"]},
]

FILES = [
    ("artifacts/processed/ (데이터 담당이 정함)", "data.prepare()", "data 의 load_* 함수", "Page, QAItem"),
    ("packages/data/preference_pairs.jsonl", "데이터 담당 (직접 작성)", "data.load_preference_pairs()", "PreferencePair"),
    ("packages/data/preference_pairs.example.jsonl", "목업 (가상 형식 예시)", "사람", "PreferencePair"),
    ("artifacts/finetune/sft_train.jsonl", "app.cli build-sft-data", "sft_colab.ipynb", "{id, group_id, messages[3]}"),
    ("artifacts/finetune/sft_excluded.jsonl", "app.cli build-sft-data", "사람 (학습에서 뺀 문항 확인)", "{qid, reason: no_gold_chunks | token_limit, input_tokens?, answer_tokens?}"),
    ("artifacts/finetune/dpo_pairs.jsonl", "app.cli build-sft-data", "dpo_colab.ipynb", "{id, prompt[2], chosen, rejected, reason}"),
    ("artifacts/finetune/comparison_item.json", "app.cli build-sft-data", "sft_colab.ipynb", "{qid, question, messages}"),
    ("artifacts/finetune/sft_run/comparison-<qid>.json", "sft_colab.ipynb", "새 Colab 복원, check-deliverables", "{messages, input_ids, base, sft, ...}"),
    ("artifacts/finetune/submission.json, restore_record.json", "sft_colab.ipynb", "check-deliverables", "{sha, ...}, {match, ...}"),
    ("artifacts/eval/final_contexts.jsonl", "evaluation (처음 한 번)", "evaluation (모든 버전)", "{qid, top_k, passages[]}"),
    ("artifacts/eval/{stage}_{version}.jsonl", "evaluation.run", "evaluation.make_sheet, compare", "{qid, status, retrieved_ids, ...}"),
    ("artifacts/eval/judge_{stage}.csv", "evaluation.compare (판정자 시트 · 합의를 합쳐 가림을 푼 판정)", "check-deliverables", "{qid, ..., {version}_{기준}: Y · N · -(해당 없음)}"),
]

ENV = [
    ("MODEL_VERSION", "mock", "str", "mock | base | sft | dpo (app 이 읽음)"),
    ("LANGFUSE_ENABLED", "0", "str", "1 | 0 (시연 때 1)"),
    ("HF_TOKEN", "(팀 호출 토큰)", "str", "teamNN-call. Endpoint 호출"),
    ("BASE_ENDPOINT_URL / BASE_MODEL_NAME", "https://…endpoints.huggingface.cloud / qwen3-14b-base", "str", "튜터 안내"),
    ("SFT_ENDPOINT_URL / SFT_MODEL_NAME", "(튜터 배포 회신)", "str", "팀 모델"),
    ("LANGFUSE_PUBLIC_KEY / SECRET_KEY / BASE_URL", "(Langfuse 프로젝트)", "str", "Langfuse SDK v4 이름 (예전 LANGFUSE_HOST 는 deprecated)"),
    ("ARTIFACTS_DIR", "artifacts", "path", "Colab 에서는 Drive 경로"),
    ("HF_UPLOAD_TOKEN", "(Colab 보안 비밀)", "str", "teamNN-upload. 노트북에서만"),
]

EXAMPLES = {
    "request": {"question": "미수교국가의 국민에게 상륙허가를 했을 때 출입국관리공무원은 어떻게 해야 하나요?"},
    "answered": {"request_id": "ac82187d5297", "status": "answered", "answer": "(모델 답변)",
                 "sources": [{"source": "출입국관리법_시행규칙.pdf", "page": 22, "pages": [22], "chunk_id": "(검색 청크 id)"}],
                 "model_version": "sft", "model_name": "(튜터 회신의 모델명)", "latency_ms": 2550.0,
                 "trace_id": "(Langfuse trace id)", "error_code": None},
    "no_context": {"request_id": "1f0c9a2b7d11", "status": "no_context",
                   "answer": "제공된 문서에서 관련 근거를 찾지 못했습니다. 질문을 더 구체적으로 입력해 주세요.", "sources": [],
                   "model_version": "sft", "model_name": None, "latency_ms": 12.4, "trace_id": "(Langfuse trace id)", "error_code": None},
    "error": {"request_id": "9b3e5c0d4a22", "status": "error", "answer": "요청을 처리하지 못했습니다.", "sources": [],
              "model_version": "sft", "model_name": None, "latency_ms": 180004.1, "trace_id": "(Langfuse trace id)",
              "error_code": "model_timeout"},
    "health": {"status": "ok", "model_version": "sft", "tracing": True},
}


def type_str(t) -> str:
    if t is type(None):
        return "None"
    origin = typing.get_origin(t)
    if origin is typing.Literal:
        return " | ".join(repr(a) for a in typing.get_args(t))
    if origin in (typing.Union, __import__("types").UnionType):
        return " | ".join(type_str(a) for a in typing.get_args(t))
    if origin is not None:
        return f"{getattr(origin, '__name__', str(origin))}[{', '.join(type_str(a) for a in typing.get_args(t))}]"
    return getattr(t, "__name__", str(t))


def field_comments(cls) -> dict[str, str]:
    out = {}
    for line in inspect.getsource(cls).splitlines():
        m = re.match(r"\s+(\w+)\s*:\s*[^#]+#\s*(.+)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def constraints(f) -> list[str]:
    names = {"min_length": "최소 길이", "max_length": "최대 길이", "ge": "≥", "gt": ">", "le": "≤", "lt": "<"}
    return [f"{label} {getattr(m, k)}" for m in f.metadata for k, label in names.items() if getattr(m, k, None) is not None]


def clean_sig(obj) -> str:
    return re.sub(r"\b(?:[a-z_]+\.)+([A-Z]\w*)", r"\1", str(inspect.signature(obj)).replace("'", ""))


def build() -> dict:
    sys.path.insert(0, str(ROOT))
    import common.constants as C
    import common.errors as errors
    import common.interfaces as interfaces
    import common.types as T

    types = {}
    group = {"Page": "데이터", "QAItem": "데이터", "PreferencePair": "데이터", "Passage": "검색", "GenerationResult": "생성",
             "DocMetadata": "데이터", "ParquetInfo": "데이터", "PdfInfo": "데이터", "GoldChunk": "데이터", "Evidence": "데이터",
             "QueryRequest": "HTTP", "Source": "HTTP", "QueryResponse": "HTTP"}
    for name, cls in vars(T).items():
        if inspect.isclass(cls) and issubclass(cls, BaseModel) and cls.__module__ == T.__name__ and not name.startswith("_"):
            com = field_comments(cls)
            types[name] = {"kind": "model", "group": group.get(name, "기타"), "doc": inspect.cleandoc(cls.__doc__ or ""),
                           "extra": "forbid" if cls.model_config.get("extra") == "forbid" else "allow",
                           "fields": [{"name": n, "type": type_str(f.annotation), "required": f.is_required(),
                                       "default": None if f.is_required() else repr(f.default), "constraints": constraints(f),
                                       "doc": com.get(n, "")} for n, f in cls.model_fields.items()]}
    for name in ("Split", "Stage", "ModelVersion"):
        types[name] = {"kind": "enum", "group": "데이터" if name != "ModelVersion" else "생성", "doc": "", "values": list(typing.get_args(getattr(T, name)))}

    errs = sorted(({"name": n, "code": c.code, "http": c.http_status, "doc": inspect.cleandoc(c.__doc__ or "").split("\n")[0]}
                   for n, c in vars(errors).items() if inspect.isclass(c) and issubclass(c, errors.ProjectError)),
                  key=lambda e: (e["http"], e["code"]))

    import importlib

    modules = []
    for m in MODULES:
        m = dict(m)
        api = []
        if m["entry"]:
            mod_name, fn = m["entry"].split(".")
            f = getattr(importlib.import_module(mod_name), fn)
            api.append({"path": f"{m['entry']}  (app 이 부르는 진입점)", "sig": f"{fn}{clean_sig(f)}", "doc": ""})
        if m["iface"]:
            proto = getattr(interfaces, m["iface"])
            for meth, obj in proto.__dict__.items():
                if callable(obj) and not meth.startswith("_"):
                    api.append({"path": f"common.interfaces.{m['iface']}", "sig": f"{meth}{clean_sig(obj)}",
                                "doc": inspect.cleandoc(obj.__doc__ or "")})
        m["api_detail"] = api
        modules.append(m)

    config = [{"key": f"constants.{k}", "type": type(v).__name__, "value": v, "constraints": []}
              for k, v in vars(C).items() if k.isupper()]
    config += [{"key": f"env.{k}", "type": t, "value": v, "constraints": [d]} for k, v, t, d in ENV]

    from fastapi import FastAPI

    from common.types import QueryResponse
    from service import create_router

    class _Dummy:
        def answer(self, req):
            raise NotImplementedError

    api = FastAPI()
    api.include_router(create_router(_Dummy(), {}))
    spec = api.openapi()

    def ref(s):
        return (s or {}).get("$ref", "").split("/")[-1] or None

    http = []
    for p, ops in spec["paths"].items():
        for meth, op in ops.items():
            body = (op.get("requestBody") or {}).get("content", {}).get("application/json", {}).get("schema")
            http.append({"method": meth.upper(), "path": p, "request": ref(body),
                         "responses": [{"status": s, "description": r.get("description", ""),
                                        "model": ref(r.get("content", {}).get("application/json", {}).get("schema")) or (QueryResponse.__name__ if p == "/query" else None)}
                                       for s, r in sorted(op.get("responses", {}).items())]})

    return {"title": "KoRAG 파인튜닝 RAG 인터페이스 계약",
            "model": {"base_id": C.BASE_MODEL_ID, "base_revision": C.BASE_MODEL_REVISION, "max_total_tokens": C.MAX_TOTAL_TOKENS,
                      "max_new_tokens": C.MAX_NEW_TOKENS, "max_input_tokens": C.MAX_INPUT_TOKENS},
            "modules": modules, "flows": FLOWS, "types": types, "errors": errs, "config": config,
            "files": [dict(zip(("path", "producer", "consumer", "schema"), f)) for f in FILES], "http": http, "examples": EXAMPLES}


def render(data: dict) -> tuple[str, str]:
    text = json.dumps(data, ensure_ascii=False, indent=1, default=str) + "\n"
    embedded = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    return text, TEMPLATE.read_text(encoding="utf-8").replace("__CONTRACT_JSON__", embedded)


if __name__ == "__main__":
    text, html = render(build())
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(text, encoding="utf-8", newline="\n")
    OUT_HTML.write_text(html, encoding="utf-8", newline="\n")
    print(f"생성: {OUT_JSON.relative_to(ROOT)} (저장소에 올림), {OUT_HTML.relative_to(ROOT)} (올리지 않음)")
