# convert_sources_pdfs.py
# 실행할 때 옵션으로 작업을 고른다. (옵션 없이 실행하면 사용법만 보여 주고 끝난다)
#
#   --all   전부 다시 만든다.  sources(PDF 저장 + 결과 json + 문서 목록) → qa(골든데이터셋 + PDF 확인) 순서.
#           PDF 와 골든데이터셋은 이미 있어도 덮어쓴다.
#   --qa    골든데이터셋만. 새로 만든 내용이 기존 jsonl 과 같으면 그대로 두고, 다르면 기존 파일을 지우고 새로 만든다.
#           결과 json(law_qa_pdf_check.json)은 기존 파일에 _날짜를 붙여 보관하고 새로 만든다.
#   --pdf   PDF 만. PDF 104개의 파일명만 확인해서 없으면 만들고 있으면 넘어간다(내용은 비교하지 않는다).
#           결과 json(sources_law_pdfs.json)과 문서 목록(law_doc_manifest.jsonl)은 만든다.
#
# 폴더 (모두 <프로젝트 루트> 기준. 경로는 현재 폴더가 아니라 이 파일의 위치로 정해진다)
#   packages\data\raw\pdf\   sources parquet 2개 + 꺼낸 PDF (train\, dev\, val\)  ※ dev 는 원본 train 에서 뗀 문서, val 은 마지막 시험용
#   packages\data\raw\qa\    qa parquet 2개 + 골든데이터셋 jsonl (train\, dev\, val\)
#   artifacts\processed\     결과 json 과 문서 목록(law_doc_manifest.jsonl)
#                            (환경변수 ARTIFACTS_DIR 가 있으면 <ARTIFACTS_DIR>\processed 에 만든다)
#
# parquet 이 위 폴더에 없으면 허깅페이스(LDCC/korag)에서 받는다. 이미 있으면 받지 않는다.
#   - 파일 4개: sources/train-00008-of-00009, sources/validation-00001-of-00002,
#               qa/train-00000-of-00001-…, qa/validation-00000-of-00001-…
#   - 임시 파일(.part)로 받고, 크기와 행 수가 정상 파일과 같을 때만 이름을 바꾼다. 다르면 버리고 알려 준다.
#   - 받는 주소는 HF_REVISION(기본 main)으로 정한다. 같은 결과가 필요하면 커밋 해시로 고정한다.
#   - 받지 못하면 직접 받을 주소와 놓을 위치를 알려 주고 멈춘다.
#
# --qa → 골든데이터셋(qa) jsonl 변환 및 PDF 확인
#   - raw\qa 의 parquet 에서 law 문항만 꺼내
#       packages\data\raw\qa\train\law_golden_dataset_train.jsonl
#       packages\data\raw\qa\val\law_golden_dataset_val.jsonl     로 저장한다. (문항 한 개당 한 줄)
#       (이건 데이터 본체라 jsonl 이다. 날짜 없는 고정 이름이다.
#        --qa 는 내용이 같으면 그대로 두고 다르면 지우고 새로 만든다. --all 은 항상 새로 만든다)
#       항목: id, split, category, source, pages, sources, question, question_type, noised_questions, answer
#       · source, pages : 기존 그대로(문서 1개). 공통 계약(QAItem)과 기존 코드용.
#       · sources       : [{doc_id, doc, pages}, ...] 문서가 여러 개, 문서마다 쪽이 여러 개일 수 있는 형식.
#                         지금 데이터는 전부 문서 1개라 원소가 1개다. (키 설명은 README 의 '키 설명')
#   - qa 의 source(PDF 파일명)가 같은 분할의 PDF 폴더에 있는지 확인한다.
#       train 문항의 source 는 raw\pdf\train, dev 문항은 raw\pdf\dev, val 문항은 raw\pdf\val 에 있어야 확인완료다. (분할 규칙: 이 파일의 dev_docs)
#       다른 분할 폴더에만 있으면 "분할 불일치"로 따로 알려 준다. (없는 파일과 구분한다)
#       같은 이름의 PDF 가 train, val 양쪽 폴더에 있는 경우도 알려 준다.
#       화면 맨 위에 "문항 N개 중 M개 확인완료 / 파일 A개 중 B개 확인완료" 를 보여 주고,
#       artifacts\processed\law_qa_pdf_check.json 에 source 별 결과를 저장한다. (맨 위 summary)
#
# --pdf / --all 의 sources 부분 → PDF 변환 및 결과 json 생성
#   - raw\pdf 의 parquet 에서 law PDF 를 꺼내
#       packages\data\raw\pdf\{train,dev,val}\<원래 파일명>.pdf  로 저장한다. (이미 train 폴더에 있던 dev 문서는 dev 폴더로 옮긴다)
#       (qa 의 source 와 같은 이름. doc_id 는 파일명이 아니라 json 안의 키로만 쓴다)
#   - 예전에 d_xxxxxxxx.pdf 로 저장해 둔 파일이 있으면 새 이름으로 바꿔 준다(내용은 그대로).
#   - 이미 있는 PDF 는 --pdf 이면 건너뛰고(없는 것만 저장), --all 이면 덮어쓴다. 묻지 않는다.
#   - 점검 결과를 artifacts\processed\sources_law_pdfs.json 에 들여쓰기로 보기 좋게 저장한다.
#   - 항목: doc_id, name, split, total_pages, pdf_path
#       + 있을 때만: embedded_files(첨부파일 수·이름), pdf_signatures('%PDF-' 2회 이상일 때 횟수),
#                    cases(사례집의 질의제목 수), error(열기 실패)
#   - artifacts\processed\law_doc_manifest.jsonl 은 실행할 때마다 새로 계산해서 기존 내용과 비교한다.
#       · 달라졌을 때만(새 PDF, 덮어쓰기, 이름·위치 변경으로 pdf_path 가 바뀐 경우 등) 다시 만들고 기존 파일은 보관한다.
#       · 내용이 같으면 그대로 둔다.
#       · dup_rows 는 넣지 않는다(전부 1 이었음). use, comment 는 그대로 둔다.
#       · doc_type 은 법령 PDF 표지(앞 3쪽)의 "[기획재정부령 제1041호, …]" 같은 표기에서 공식 법령 구분을 읽어 정한다.
#         (법률 / 대통령령 / 부령 / 대법원규칙. 파일명에 '사례집'이 있으면 '사례집')
#         표지에서 못 읽으면 파일명 끝 글자로 정하고, 실행 요약에 그 개수를 보여 준다.
#       · metadata 항목: parquet 에서 온 정보(parquet 파일 경로·크기·행 수·이 PDF 의 행 번호)와
#         PDF 안의 정보(producer, creator, 생성·수정일, 문서 정보에 저작권 항목이 없음)를 묶어 넣는다.
#         생성·수정일은 ISO 8601(2024-06-29T00:27:23+09:00)로 적고, PDF 에 값이 없으면 빈 문자열이 아니라 null 이다.
#       · 기존 매니페스트가 있으면 같은 doc_id 의 값(use, comment, n_chars_total, empty_pages, toc_pages,
#         tokens_total, tokens_max_page)을 이어받는다. 새 문서의 이 값들은 null (05번이 계산하던 값이라 이 스크립트는 계산하지 않는다).
#   - 결과의 pdf_path 는 <프로젝트 루트> 기준 상대경로다. 예) packages/data/raw/pdf/train/법인세법_시행규칙.pdf
#
# 결과 파일 버전 관리 (artifacts\processed 바로 아래: sources_law_pdfs.json, law_qa_pdf_check.json, law_doc_manifest.jsonl)
#   - 최신 파일은 날짜 없는 이름으로 만든다.
#   - 같은 이름이 이미 있으면, 기존 파일은 이름 뒤에 _현재시간(YYYYMMDDHHMMSS, 초까지)을 붙여 보관하고 새 파일을 만든다.
#     예) sources_law_pdfs.json → sources_law_pdfs_20261130185712.json
#   - 결과 파일의 jsonl 은 지금 만들지 않는다. 다시 만들려면 아래 WRITE_RESULT_JSONL 을 True 로 바꾼다.
#
# 실행:  프로젝트 루트(pyproject.toml 이 있는 폴더)에서
#          uv run python packages\data\src\data\convert_sources_pdfs.py --all
#          uv run python packages\data\src\data\convert_sources_pdfs.py --qa
#          uv run python packages\data\src\data\convert_sources_pdfs.py --pdf
#        다른 폴더에서 돌려도 같다. 프로젝트 루트는 이 파일의 위치에서 위로 올라가며
#        packages\data 가 있는 폴더를 찾아 정한다. (packages 아래 어디로 옮겨도 그대로 동작한다)
from pathlib import Path
from datetime import datetime, timedelta, timezone
import argparse, os, sys, re, json, hashlib, collections, unicodedata, time
import urllib.request, urllib.error
import pandas as pd
import pyarrow.parquet as pq

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 경로는 이 파일의 위치로 정한다. (현재 폴더나 컴퓨터가 달라도 같다)
#   이 파일 : <프로젝트 루트>\packages\data\src\data\convert_sources_pdfs.py
#   ROOT    : 이 파일에서 위로 올라가며 packages\data 가 있는 첫 폴더 (= 프로젝트 루트)
#   SRC     : <ROOT>\packages\data\raw\pdf   sources parquet 과 PDF(train, val)
#   QA_SRC  : <ROOT>\packages\data\raw\qa    qa parquet 과 골든데이터셋 jsonl(train, val)
#   OUT     : <ROOT>\artifacts\processed     결과 json 과 문서 목록. 환경변수 ARTIFACTS_DIR 가 있으면 <ARTIFACTS_DIR>\processed
def _find_root():
    for p in Path(__file__).resolve().parents:
        if (p / "packages" / "data").is_dir():
            return p
    raise RuntimeError("프로젝트 루트를 찾지 못했습니다. 이 파일 위쪽 폴더 중에 packages\\data 가 있어야 합니다.")


ROOT = _find_root()
RAW = ROOT / "packages" / "data" / "raw"
SRC = RAW / "pdf"
QA_SRC = RAW / "qa"
PDF_DIR = SRC              # PDF 저장: raw\pdf\train, raw\pdf\val
QA_OUT = QA_SRC            # 골든데이터셋 저장: raw\qa\train, raw\qa\val
ARTIFACTS = Path(os.environ["ARTIFACTS_DIR"]).resolve() if os.environ.get("ARTIFACTS_DIR") else ROOT / "artifacts"
OUT = ARTIFACTS / "processed"
MANIFEST = OUT / "law_doc_manifest.jsonl"
CATEGORY = "law"

WRITE_RESULT_JSONL = False      # True 로 바꾸면 결과 파일(sources_law_pdfs, law_qa_pdf_check)의 .jsonl 도 함께 만든다

# 매니페스트 항목 순서 (기존 파일과 같게, dup_rows 만 뺀 것)
MANIFEST_KEYS = ["doc_id", "doc", "doc_type", "category", "split", "n_pages", "n_chars_total",
                 "empty_pages", "toc_pages", "tokens_total", "tokens_max_page", "pdf_bytes", "sha256",
                 "pdf_path", "use", "comment", "metadata"]
MANIFEST_KEEP = ["n_chars_total", "empty_pages", "toc_pages", "tokens_total", "tokens_max_page", "use", "comment"]

# 법령 구분(doc_type) 라벨: 표지에서 읽은 공식 구분 → 매니페스트에 적는 이름. 라벨을 바꾸고 싶으면 오른쪽 값만 고친다.
KIND_LABEL = {"법률": "법률", "대통령령": "대통령령", "부령": "부령", "대법원규칙": "대법원규칙"}
# 표지의 "[법률 제19999호, …]", "[기획재정부령 제1041호, …]" 에서 종류 부분을 잡는 패턴
RE_KIND = re.compile(r"\[\s*([가-힣0-9·ㆍ\s]{1,30}?)\s*제\s*[\d\-]+\s*호")

norm = lambda s: " ".join(str(s).split())

# PDF 날짜 표기: D:YYYYMMDDHHmmSS+HH'mm' (뒤쪽 항목과 시간대는 생략될 수 있다)
RE_PDF_DATE = re.compile(r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:(Z)|([+-])(\d{2})'?(\d{2})?'?)?")


def pdf_date_to_iso(s):
    """PDF 날짜(D:20240629002723+09'00')를 ISO 8601(2024-06-29T00:27:23+09:00)로 바꾼다.
    시간대는 PDF 에 적힌 그대로 두고, 시간대가 없으면 붙이지 않는다. 비었거나 읽지 못하면 None."""
    m = RE_PDF_DATE.match(s or "")
    if not m:
        return None
    y, mo, d, h, mi, se, z, sg, th, tm = m.groups()
    try:
        dt = datetime(int(y), int(mo or 1), int(d or 1), int(h or 0), int(mi or 0), int(se or 0))
    except ValueError:
        return None
    if z:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    if sg:
        off = timedelta(hours=int(th), minutes=int(tm or 0))
        return dt.replace(tzinfo=timezone(off if sg == "+" else -off)).isoformat()
    return dt.isoformat()

# 허깅페이스 원본: parquet 이 없을 때만 받는다.
HF_BASE = "https://huggingface.co"
HF_REPO = "LDCC/korag"
HF_REVISION = "main"        # 다시 돌려도 같은 결과가 나오게 하려면 커밋 해시로 고정한다
# 종류별로 (HF 안의 경로, 정상 파일의 크기(바이트), 정상 파일의 행 수). 받은 파일이 이 값과 다르면 버린다.
PARQUET_FILES = {
    "sources": [("sources/train-00008-of-00009.parquet", 42691243, 181),
                ("sources/validation-00001-of-00002.parquet", 45923315, 167)],
    "qa": [("qa/train-00000-of-00001-ff527d7302819553.parquet", 3318995, 10000),
           ("qa/validation-00000-of-00001-9ae4c13eb9fc68ad.parquet", 325232, 1000)],
}


def rel(p):
    """<프로젝트 루트> 기준 상대경로 (/ 구분). 결과 파일의 pdf_path 에 쓴다."""
    return Path(p).resolve().relative_to(ROOT).as_posix()


def _download(url, dest, size, rows):
    """url 을 dest 로 받는다. 임시 파일(.part)에 받고, 크기와 행 수를 확인한 뒤에만 이름을 바꾼다.
    실패하면 임시 파일을 지우고 RuntimeError 를 낸다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    err = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "korag-law-finetune"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                done, shown = 0, 0
                while True:
                    blk = r.read(1 << 20)
                    if not blk:
                        break
                    f.write(blk)
                    done += len(blk)
                    if done - shown >= 10 << 20:
                        shown = done
                        print(f"      {done / 1048576:.0f}MB 받음")
            err = None
            break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = e
            print(f"    받기 실패({attempt}/3): {e}")
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429:
                break                                  # 주소나 권한 문제라 다시 해도 소용없다
            time.sleep(2 * attempt)
    if err is not None:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"받지 못했습니다 ({err})")
    got = tmp.stat().st_size
    if size and got != size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"크기가 정상 파일과 다릅니다: 받은 {got:,}B / 기대 {size:,}B (받다가 끊겼거나 원본이 바뀐 경우)")
    try:
        n = pq.ParquetFile(tmp).metadata.num_rows
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"parquet 으로 열 수 없습니다: {e}")
    if rows and n != rows:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"행 수가 정상 파일과 다릅니다: 받은 {n}행 / 기대 {rows}행")
    tmp.replace(dest)


def ensure_parquet(kind):
    """kind('sources' 또는 'qa')의 parquet 이 없으면 허깅페이스에서 받는다. 이미 있으면 그대로 쓴다.
    모두 갖춰졌으면 True, 받지 못한 것이 있으면 False."""
    dest = SRC if kind == "sources" else QA_SRC
    ok = True
    for hf_path, size, rows in PARQUET_FILES[kind]:
        p = dest / Path(hf_path).name
        if p.exists():
            if size and p.stat().st_size != size:
                print(f"  ※ {p.name}: 크기가 정상 파일과 다릅니다({p.stat().st_size:,}B / 기대 {size:,}B). 그대로 사용합니다.")
            continue
        url = f"{HF_BASE}/datasets/{HF_REPO}/resolve/{HF_REVISION}/{hf_path}"
        print(f"  받는 중: {hf_path} ({size / 1048576:.1f}MB) → {p}")
        try:
            _download(url, p, size, rows)
            print("    완료")
        except RuntimeError as e:
            print(f"  ※ {e}")
            print(f"     직접 받아서 이 위치에 두세요: {p}")
            print(f"     주소: {url}")
            ok = False
    return ok


# train / dev 문서 분할 규칙 (제공받은 val 은 학습·개발에 쓰지 않고 마지막 시험(final)으로만 쓴다)
#  - 원본 train 문서 중 골든데이터셋(train)에 문항이 있는 문서를 문서 id 해시 순으로 DEV_EVERY 개마다 1개씩 dev 로 뗀다.
#  - 한 문서가 train 문항의 DEV_BIG_SHARE 이상이면 dev 에 넣지 않는다 (사례집 한 문서가 dev 를 차지하는 것을 막는다).
#  - 같은 입력이면 항상 같은 결과다. 규칙을 바꾸면 dev 목록이 달라지므로 학습 전에만 바꾼다.
DEV_EVERY = 5
DEV_BIG_SHARE = 0.2


def dev_docs(train_doc_ids):
    """train 문항의 doc_id 목록(문항마다 하나, 중복 포함)을 받아 dev 로 뗄 doc_id 집합을 돌려준다."""
    count = {}
    for d in train_doc_ids:
        count[d] = count.get(d, 0) + 1
    total = len(train_doc_ids)
    docs = sorted(count, key=lambda d: hashlib.sha1(d.encode()).hexdigest())
    return {d for i, d in enumerate(docs) if i % DEV_EVERY == 0 and count[d] < DEV_BIG_SHARE * total}


SPLITS = ("train", "dev", "val")            # 폴더·골든데이터셋 분할. dev 는 원본 train 에서 뗀 것, val 은 마지막 시험(final)용


def dev_names():
    """원본 train 문서 중 dev 로 뗄 PDF 파일명 집합 (골든데이터셋 train 에 문항이 있는 문서만 대상)."""
    names = []
    for p in sorted(QA_SRC.glob("*.parquet")):
        if split_of(p.name) == "train":
            names += [norm(x) for x in read_law(p)["source"]]
    ids = dev_docs([make_doc_id(n) for n in names])
    return {n for n in set(names) if make_doc_id(n) in ids}


def split_of(fname):
    if fname.startswith("train"):
        return "train"
    if fname.startswith("validation"):
        return "val"
    return "etc"


def make_doc_id(name):
    return "d_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]


def cover_kind(head_text):
    """표지(앞 3쪽 글)의 '[기획재정부령 제1041호, …]' 표기에서 공식 법령 구분을 읽는다. 못 읽으면 None.
    돌려주는 값: 법률 / 대통령령 / 부령(○○부령 전체) / 대법원규칙, 그 밖의 종류(총리령 등)는 표기 그대로."""
    ks = [k.strip() for k in RE_KIND.findall(head_text)]
    if not ks:
        return None
    k = collections.Counter(ks).most_common(1)[0][0]      # 표지에 여러 번 나오면 가장 많이 나온 것
    if k.endswith("부령"):
        return "부령"
    return k if k.endswith(("법률", "령", "규칙")) else None


def doc_type(name, kind=None):
    """문서 유형. 사례집은 파일명으로, 나머지는 표지에서 읽은 공식 구분(kind)으로 정한다.
    kind 를 못 읽었을 때만 파일명 끝 글자로 정한다. (이름만으로는 법원감사규칙 같은 대법원규칙을 못 맞춘다)"""
    stem = name.removesuffix(".pdf")
    if "사례집" in stem:
        return "사례집"
    if kind is None:
        if stem.endswith("규칙"):
            kind = "부령"
        elif stem.endswith(("령", "규정")):
            kind = "대통령령"
        elif stem.endswith(("법", "법률")):
            kind = "법률"
        else:
            return "기타"
    return KIND_LABEL.get(kind, kind)


def safe_name(name):
    """윈도우 파일명에 못 쓰는 글자만 _ 로 바꾼다. .pdf 가 없으면 붙인다."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "unnamed"
    return s if s.lower().endswith(".pdf") else s + ".pdf"


def name_key(name):
    """파일명 비교용 키: 글자 조합 방식(NFC/NFD)과 대소문자 차이를 없앤다."""
    return unicodedata.normalize("NFC", safe_name(name)).lower()


def read_law(path):
    try:
        return pd.read_parquet(path, filters=[("category", "==", CATEGORY)])
    except Exception:
        df = pd.read_parquet(path)
        return df[df["category"] == CATEGORY]


def now_ts():
    return datetime.now().strftime("%Y%m%d%H%M%S")


def archive_existing(path, ts):
    """path 가 이미 있으면 '이름_ts.확장자' 로 옮겨 보관한다. 보관한 경로(없으면 None)를 돌려준다."""
    if not path.exists():
        return None
    dst = path.with_name(f"{path.stem}_{ts}{path.suffix}")
    n = 2
    while dst.exists():                      # 같은 초 안에 또 돌린 극히 드문 경우
        dst = path.with_name(f"{path.stem}_{ts}-{n}{path.suffix}")
        n += 1
    path.replace(dst)
    return dst


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def save_versioned(f_json, obj_json, f_jsonl=None, recs_jsonl=None):
    """결과 json(필요하면 jsonl 도)을 최신본 이름으로 저장하고, 기존 파일은 _시분초까지의 시각을 붙여 보관한다."""
    ts = now_ts()
    targets = [f_json]
    if WRITE_RESULT_JSONL and f_jsonl is not None:
        targets.append(f_jsonl)
    archived = [a for a in (archive_existing(t, ts) for t in targets) if a]
    write_json(f_json, obj_json)
    if WRITE_RESULT_JSONL and f_jsonl is not None:
        write_jsonl(f_jsonl, recs_jsonl)
    return archived


# ======================= 1. qa =======================
def write_if_changed(path, records, force=False):
    """골든데이터셋 jsonl 저장. 돌려주는 값: '새로 만듦' / '바뀜(기존 삭제 후 새로 만듦)' / '같음(그대로)' / '덮어씀'.
    force=False 이면 새 내용과 기존 파일을 비교해서 같으면 아무것도 하지 않는다."""
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    if not path.exists():
        write_jsonl(path, records)
        return "새로 만듦"
    if not force and path.read_bytes() == text.encode("utf-8"):
        return "같음(그대로 둠)"
    path.unlink()                          # 기존 파일을 지우고 새로 만든다
    write_jsonl(path, records)
    return "덮어씀" if force else "바뀜(기존 삭제 후 새로 만듦)"


def convert_qa(force=False):
    if not ensure_parquet("qa"):
        return 1
    files = sorted(QA_SRC.glob("*.parquet"))
    if not files:
        print(f"parquet 파일이 없습니다: {QA_SRC}")
        return 1

    # 1) 읽기 (law 만) + 한 줄씩 정리
    per = collections.defaultdict(list)
    for p in files:
        sp = split_of(p.name)
        df = read_law(p)
        print(f"읽는 중: {p.name} ({sp}) {CATEGORY} {len(df)}개")
        for r in df.to_dict("records"):
            q = r["question"]
            name = norm(r["source"])
            pages = [int(x) for x in r["pages"]]
            per[sp].append({
                "id": str(r["id"]),
                "split": sp,
                "category": r["category"],
                "sources": [{"doc_id": make_doc_id(name), "doc": name, "pages": pages}],   # 근거 문서 목록 (문서·쪽 여러 개 가능)
                "question": q["content"],
                "question_type": q["type"],
                "noised_questions": [str(x) for x in q["noised_questions"]],
                "answer": r["answer"],
            })
    dev_ids = dev_docs([r["sources"][0]["doc_id"] for r in per["train"]])     # train 문서 중 dev 로 뗄 문서 (문항의 첫 근거 문서 기준)
    for r in [r for r in per["train"] if r["sources"][0]["doc_id"] in dev_ids]:
        r["split"] = "dev"
        per["dev"].append(r)
    per["train"] = [r for r in per["train"] if r["split"] == "train"]
    allrows = [r for sp in per for r in per[sp]]
    if not allrows:
        print(f"{CATEGORY} 문항이 없습니다.")
        return 1

    # 2) jsonl 저장 (qa_processed\train, qa_processed\val) — 데이터 본체라 jsonl 유지
    stamp = datetime.now().strftime("%Y%m%d%H%M")
    qa_files = []
    for sp, recs in per.items():
        f = QA_OUT / sp / f"law_golden_dataset_{sp}.jsonl"
        qa_files.append((sp, len(recs), f, write_if_changed(f, recs, force)))

    # 3) 같은 분할의 PDF 폴더에 source 파일이 있는지 확인 (train 문항 → raw\pdf\train, val 문항 → raw\pdf\val)
    index = {sp: {} for sp in SPLITS}
    for sp in SPLITS:
        d = PDF_DIR / sp
        if d.exists():
            for pdf in d.glob("*.pdf"):
                index[sp].setdefault(name_key(pdf.name), rel(pdf))
    in_both = sorted({Path(index[a][k]).name for a in SPLITS for b in SPLITS if a < b for k in index[a] if k in index[b]})
    by_src = collections.OrderedDict()
    for r in sorted(allrows, key=lambda x: x["sources"][0]["doc"]):
        for sc in r["sources"]:                                   # 문항이 가리키는 모든 문서
            s = by_src.setdefault(sc["doc"], {"source": sc["doc"], **{f"qa_{sp}_rows": 0 for sp in SPLITS}})
            s[f"qa_{r['split']}_rows"] += 1
    checks = []
    for s in by_src.values():
        key = name_key(s["source"])
        want = [sp for sp in SPLITS if s[f"qa_{sp}_rows"]]     # 이 source 의 문항이 속한 분할
        hit = {sp: index[sp].get(key) for sp in SPLITS}         # 분할별 폴더에서 찾은 경로
        ok = all(hit[sp] for sp in want)
        rec = {**s, "pdf_found": ok, "pdf_path": hit[want[0]] if ok else None}
        if not ok:
            other = [p for p in hit.values() if p]
            if other:                                                      # 파일은 있는데 qa 분할과 다른 폴더에 있다
                rec["split_mismatch"] = True
                rec["pdf_path_found"] = other[0]
        checks.append(rec)

    rows_total = len(allrows)
    ok_src = {c["source"] for c in checks if c["pdf_found"]}
    rows_ok = sum(1 for r in allrows if all(sc["doc"] in ok_src for sc in r["sources"]))
    summary = {
        "rows_total": rows_total, "rows_ok": rows_ok,
        "files_total": len(checks), "files_ok": len(ok_src),
        "missing_files": [c["source"] for c in checks if not c["pdf_found"] and not c.get("split_mismatch")],
        "split_mismatch_files": [c["source"] for c in checks if c.get("split_mismatch")],
        "pdf_in_both_folders": in_both,
        "checked_at": stamp,
    }
    f_jsonl = OUT / "law_qa_pdf_check.jsonl"
    f_json = OUT / "law_qa_pdf_check.json"
    archived = save_versioned(f_json, {"summary": summary, "files": checks}, f_jsonl, checks)

    # 4) 화면 출력 (확인 결과가 맨 위)
    print("\n" + "=" * 60)
    print(f"PDF 확인: 문항 {rows_total}개 중 {rows_ok}개 확인완료"
          f" / 파일 {len(checks)}개 중 {len(ok_src)}개 확인완료")
    print("=" * 60)
    print("확인 기준: " + " , ".join(f"{sp} 문항 → {rel(PDF_DIR / sp)}" for sp in SPLITS))
    if not any(index.values()):
        print(f"※ {rel(PDF_DIR)} 아래 train, dev, val 폴더에서 PDF 를 하나도 찾지 못했습니다. --pdf (또는 --all) 로 먼저 PDF 를 저장하세요.")
    else:
        miss = summary["missing_files"]
        if miss:
            print(f"없는 PDF {len(miss)}개:")
            for n in miss[:30]:
                print("  -", n)
            if len(miss) > 30:
                print(f"  ... 외 {len(miss) - 30}개 (json 파일에 전체 목록)")
        mism = [c for c in checks if c.get("split_mismatch")]
        if mism:
            print(f"분할 불일치 {len(mism)}개 (qa 분할과 다른 폴더에 PDF 가 있음):")
            for c in mism[:30]:
                print(f"  - {c['source']}  (qa: train {c['qa_train_rows']} / dev {c['qa_dev_rows']} / val {c['qa_val_rows']}문항, PDF 위치: {c['pdf_path_found']})")
            if len(mism) > 30:
                print(f"  ... 외 {len(mism) - 30}개 (json 파일에 전체 목록)")
        if in_both:
            print(f"※ 같은 이름의 PDF 가 train·dev·val 폴더 중 두 곳 이상에 있음 {len(in_both)}개:")
            for n in in_both[:30]:
                print("  -", n)
        if not (miss or mism or in_both):
            print("문제 없음: 모든 source 의 PDF 가 같은 분할 폴더에 있습니다.")
    print("\nqa 변환:")
    for sp, n, f, how in qa_files:
        print(f"  {sp}: {n}문항 → {f}  [{how}]")
    print(f"\nPDF 확인 결과 json  : {f_json}  (맨 위 summary)")
    if WRITE_RESULT_JSONL:
        print(f"PDF 확인 결과 jsonl : {f_jsonl}")
    for a in archived:
        print(f"  (기존 파일 보관: {a.name})")
    return 0


# ======================= 2. sources =======================
def inspect(name, data):
    """PDF 한 개를 열어서 쪽수·첨부·'%PDF-' 개수·사안 수를 세고, 표지의 법령 구분을 읽는다."""
    info = {"total_pages": None, "emb": 0, "emb_names": [], "sig": data.count(b"%PDF-"),
            "cases": None, "kind": None, "err": None, "pdf_meta": None}
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
        info["total_pages"] = len(pdf)
        md = pdf.metadata or {}
        info["pdf_meta"] = {"producer": md.get("producer") or None, "creator": md.get("creator") or None,
                            "creation_date": pdf_date_to_iso(md.get("creationDate")),
                            "mod_date": pdf_date_to_iso(md.get("modDate"))}
        info["emb"] = pdf.embfile_count()
        if info["emb"]:
            info["emb_names"] = list(pdf.embfile_names())
        if "사례집" in name:
            info["cases"] = sum(len(re.findall(r"질의제목\s*\d+", pg.get_text())) for pg in pdf)
        else:
            info["kind"] = cover_kind("\n".join(pdf[i].get_text() for i in range(min(3, len(pdf)))))
        pdf.close()
    except Exception as e:
        info["err"] = f"{type(e).__name__}: {e}"
    return info


def write_manifest(items):
    """law_doc_manifest.jsonl 을 새로 계산하고, 기존 내용과 다를 때만 다시 만든다.
    기존 파일은 law_doc_manifest_시분초까지.jsonl 로 보관한다. 내용이 같으면 아무것도 하지 않는다.
    기존 매니페스트의 같은 doc_id 값(use, comment, 글자수·토큰 통계)은 이어받고, dup_rows 는 넣지 않는다.
    돌려주는 값: (줄 수, 새 문서 수, 보관한 기존 파일 또는 None, 다시 만들었는지)"""
    old = {}
    if MANIFEST.exists():
        for l in open(MANIFEST, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                old[r.get("doc_id")] = r
    rows = []
    for it in sorted(items, key=lambda x: x["name"]):
        prev = old.get(it["doc_id"], {})
        row = {
            "doc_id": it["doc_id"], "doc": it["name"], "doc_type": it["doc_type"],
            "category": CATEGORY, "split": it["split"], "n_pages": it["n_pages"],
            "pdf_bytes": len(it["data"]), "sha256": hashlib.sha256(it["data"]).hexdigest(),
            "pdf_path": rel(it["new_path"]),
            "metadata": {"parquet": it["parquet"], "pdf": it["pdf_meta"]},
        }
        for k in MANIFEST_KEEP:
            row[k] = prev.get(k, "" if k == "comment" else None)
        rows.append({k: row[k] for k in MANIFEST_KEYS})
    new_docs = sum(1 for it in items if it["doc_id"] not in old)
    if old and {r["doc_id"]: r for r in rows} == old:    # 내용이 같으면 그대로 둔다
        return len(rows), new_docs, None, False
    tmp = MANIFEST.with_name(MANIFEST.name + ".tmp")
    write_jsonl(tmp, rows)                       # 먼저 새 내용을 임시 파일에 쓰고
    arch = archive_existing(MANIFEST, now_ts())  # 기존 파일을 보관한 다음
    tmp.replace(MANIFEST)                        # 최신본을 원래 이름으로 올린다
    return len(rows), new_docs, arch, True


def convert_sources(overwrite=False):
    """overwrite=True(--all): 이미 있는 PDF 도 덮어쓴다. False(--pdf): 파일명만 확인해서 없는 것만 저장한다."""
    if not ensure_parquet("sources"):
        return 1
    files = sorted(SRC.glob("*.parquet"))
    if not files:
        print(f"parquet 파일이 없습니다: {SRC}")
        return 1

    # 1) 읽기 (law 만)
    rows = []
    for p in files:
        sp = split_of(p.name)
        df = read_law(p)
        print(f"읽는 중: {p.name} ({sp}) {CATEGORY} {len(df)}개")
        # parquet 안에서 이 PDF 가 몇 번째 행인지(0부터) 알기 위해 name 열만 따로 읽는다
        pos = {}
        for i, n in enumerate(pd.read_parquet(p, columns=["name"])["name"]):
            pos.setdefault(norm(n), i)
        pf_meta = pq.ParquetFile(p).metadata
        hf_path = next((h for h, _, _ in PARQUET_FILES["sources"] if Path(h).name == p.name), f"sources/{p.name}")
        for r in df.to_dict("records"):
            nm = norm(r["name"])
            rows.append({"name": nm, "split": sp, "data": bytes(r["content"]),
                         "parquet": {"repo": HF_REPO, "file": hf_path, "file_size": p.stat().st_size,
                                     "file_rows": pf_meta.num_rows, "row_index": pos.get(nm),
                                     "category": r["category"]}})

    # 2) 이름 기준 중복 제거 (이름 같고 내용 다르면 경고만 하고 먼저 나온 것 사용)
    seen, dup = {}, 0
    for r in rows:
        if r["name"] in seen:
            dup += 1
            if hashlib.sha256(seen[r["name"]]["data"]).digest() != hashlib.sha256(r["data"]).digest():
                print(f"  ※ 이름은 같은데 내용이 다름: {r['name']} (먼저 읽은 것을 사용)")
            continue
        seen[r["name"]] = r
    if not ensure_parquet("qa"):
        print("골든데이터셋 parquet 이 있어야 train/dev 를 나눌 수 있습니다.")
        return 1
    dev = dev_names()
    items = sorted(seen.values(), key=lambda x: (x["split"], x["name"]))
    used = collections.Counter()
    for it in items:
        it["doc_id"] = make_doc_id(it["name"])
        it["pdf_file"] = safe_name(it["name"])
        it["origin"] = it["split"]                                         # parquet 파일 기준 원본 분할 (train / val)
        it["split"] = "dev" if it["origin"] == "train" and it["name"] in dev else it["origin"]   # 우리가 쓰는 분할 (train / dev / val)
        used[(it["split"], it["pdf_file"].lower())] += 1
        it["new_path"] = PDF_DIR / it["split"] / it["pdf_file"]
        it["old_path"] = PDF_DIR / it["split"] / f"{it['doc_id']}.pdf"
        it["prev_path"] = PDF_DIR / it["origin"] / it["pdf_file"]         # 분할을 나누기 전(원본 분할 폴더) 위치
    clash = [k for k, v in used.items() if v > 1]
    if clash:
        print(f"\n※ 저장 파일명이 겹치는 것이 있어 중단합니다: {clash[:5]}")
        return 1
    print(f"\n{CATEGORY} PDF {len(rows)}행 → 고유 {len(items)}개 (이름 중복 {dup}개 제외)")

    # 3) 이미 있는 파일 확인 (묻지 않는다. 덮어쓸지는 overwrite 로 정해진다)
    exist = [it for it in items if it["new_path"].exists()]
    renam = [it for it in items if not it["new_path"].exists() and it["old_path"].exists()]
    print(f"\n저장할 PDF {len(items)}개 중 새 이름으로 이미 있음 {len(exist)}개, 예전 d_ 이름으로 있음(새 이름으로 바꿈) {len(renam)}개"
          f" → {'있어도 덮어씀' if overwrite else '있으면 건너뜀, 없는 것만 저장'}")

    # 4) 변환: PDF 저장(필요하면 d_ 이름 변경) + 점검 결과 수집
    OUT.mkdir(parents=True, exist_ok=True)
    records, saved = [], collections.Counter()
    for i, it in enumerate(items, 1):
        path = it["new_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() and it["old_path"].exists():
            it["old_path"].replace(path)
            saved["이름 변경"] += 1
            if overwrite:
                path.write_bytes(it["data"])
        elif not path.exists() and it["prev_path"] != path and it["prev_path"].exists():
            it["prev_path"].replace(path)                                   # train 폴더 → dev 폴더로 옮김
            saved["폴더 이동"] += 1
            if overwrite:
                path.write_bytes(it["data"])
        elif path.exists() and not overwrite:
            saved["건너뜀"] += 1
        else:
            saved["덮어씀" if path.exists() else "새로 저장"] += 1
            path.write_bytes(it["data"])
        if it["prev_path"] != path and it["prev_path"].exists() and path.exists():
            it["prev_path"].unlink()                                        # 옛 위치에 남은 같은 파일 정리
            saved["옛 위치 삭제"] += 1
        info = inspect(it["name"], it["data"])
        it["n_pages"] = info["total_pages"]
        it["kind"] = info["kind"]
        it["pdf_meta"] = info["pdf_meta"] or {"producer": None, "creator": None, "creation_date": None, "mod_date": None}
        it["doc_type"] = doc_type(it["name"], info["kind"])

        rec = {"doc_id": it["doc_id"], "name": it["name"], "split": it["split"],
               "total_pages": info["total_pages"],
               "pdf_path": rel(it["new_path"])}
        if info["emb"]:
            rec["embedded_files"] = {"count": info["emb"], "names": info["emb_names"]}
        if info["sig"] > 1:
            rec["pdf_signatures"] = info["sig"]
        if info["cases"] is not None:
            rec["cases"] = info["cases"]
        if info["err"]:
            rec["error"] = info["err"]
        records.append(rec)
        if i % 20 == 0 or i == len(items):
            print(f"  처리 {i}/{len(items)}")

    # 5) 결과 저장 (최신본은 날짜 없는 이름, 기존 파일은 _현재시간을 붙여 보관)
    f_jsonl = OUT / "sources_law_pdfs.jsonl"
    f_json = OUT / "sources_law_pdfs.json"
    archived = save_versioned(f_json, records, f_jsonl, records)

    # 6) 매니페스트: 새로 계산해서 기존과 비교하고, 달라졌을 때만 다시 만든다 (이름만 바꾼 경우도 포함)
    man = write_manifest(items)

    # 7) 요약
    print("\n" + "=" * 60)
    print("완료")
    for sp in SPLITS:
        g = [r for r in records if r["split"] == sp]
        if g:
            print(f"  {sp}: PDF {len(g)}개 / 전체 {sum(r['total_pages'] or 0 for r in g)}쪽")
    print("  PDF 저장: " + " / ".join(f"{k} {v}" for k, v in saved.items()))
    print(f"  첨부파일 있는 PDF: {sum(1 for r in records if 'embedded_files' in r)}개")
    print(f"  '%PDF-' 2회 이상(이어 붙인 파일): {sum(1 for r in records if 'pdf_signatures' in r)}개")
    print(f"  열기 실패: {sum(1 for r in records if 'error' in r)}개")
    tc = collections.Counter(it["doc_type"] for it in items)
    print("  문서 유형   : " + " / ".join(f"{k} {v}" for k, v in sorted(tc.items(), key=lambda x: -x[1])))
    nokind = [it["name"] for it in items if "사례집" not in it["name"] and it["kind"] is None]
    if nokind:
        print(f"  ※ 표지에서 법령 구분을 읽지 못해 파일명으로 정한 문서 {len(nokind)}개: {nokind[:3]}")
    print(f"  PDF 위치    : {PDF_DIR}\\train , {PDF_DIR}\\dev , {PDF_DIR}\\val")
    print(f"  결과 json   : {f_json}")
    if WRITE_RESULT_JSONL:
        print(f"  결과 jsonl  : {f_jsonl}")
    for a in archived:
        print(f"  (기존 파일 보관: {a.name})")
    n, new_docs, arch, changed = man
    if changed:
        print(f"  매니페스트  : {MANIFEST}  ({n}줄, 새 문서 {new_docs}개)")
        if arch:
            print(f"  (기존 파일 보관: {arch.name})")
        if new_docs:
            print("  ※ 새 문서의 n_chars_total, empty_pages, toc_pages, tokens_* 는 null 입니다(05번이 계산하던 값).")
    else:
        print(f"  매니페스트  : 내용이 이전과 같아 그대로 두었습니다. ({MANIFEST.name}, {n}줄)")
    return 0


# ======================= 실행 옵션 =======================
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="korag law: parquet → PDF · 골든데이터셋 · 결과 파일",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="예) uv run python packages\\data\\src\\data\\convert_sources_pdfs.py --all")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="전부: sources(PDF·결과 json·문서 목록) → qa(골든데이터셋·PDF 확인). 있는 PDF·골든데이터셋도 덮어쓴다")
    g.add_argument("--qa", action="store_true", help="골든데이터셋만: 내용이 같으면 그대로, 다르면 기존 파일을 지우고 새로 만든다. 결과 json 은 _날짜로 보관")
    g.add_argument("--pdf", action="store_true", help="PDF 만: 파일명만 확인해서 없으면 만들고 있으면 넘어간다. 결과 json·문서 목록은 만든다")
    args = ap.parse_args(argv)

    print(f"프로젝트 루트   : {ROOT}")
    print(f"parquet · PDF   : {SRC}")
    print(f"qa · 골든데이터셋: {QA_SRC}")
    print(f"결과 폴더       : {OUT}")
    if args.all:
        print("\n[--all] sources → qa 순서로 전부 다시 만듭니다.")
        r = convert_sources(overwrite=True)
        if r:
            return r
        return convert_qa(force=True)
    if args.qa:
        print("\n[--qa] 골든데이터셋만 확인합니다.")
        return convert_qa(force=False)
    print("\n[--pdf] PDF 파일명을 확인하고 없는 것만 만듭니다.")
    return convert_sources(overwrite=False)


if __name__ == "__main__":
    sys.exit(main())
