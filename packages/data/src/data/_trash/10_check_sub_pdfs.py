# 10_check_sub_pdfs.py
# docs\origin\sources 의 law PDF 를 train / val 별로 하나씩 열어서 보여 준다.
#  - 쪽수, 용량
#  - 첨부파일 수(PDF 안에 다른 파일이 들어 있는지)
#  - '%PDF-' 표시 개수 (1이면 PDF 한 개, 2 이상이면 여러 PDF 를 이어 붙인 파일)
#  - 사례집은 책 한 권 안의 사안(질의제목) 수도 함께 센다
# 아무것도 저장하지 않고 화면에만 출력한다.
#
# 실행:  uv run python 10_check_sub_pdfs.py
from pathlib import Path
import sys, re, collections
import pandas as pd

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SRC = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin\sources")
CATEGORY = "law"


def split_of(fname):
    if fname.startswith("train"):
        return "train"
    if fname.startswith("validation"):
        return "val"
    return "기타"


def inspect(name, data, shard):
    info = {"name": name, "bytes": len(data), "sig": data.count(b"%PDF-"), "shard": shard,
            "pages": None, "emb": None, "emb_names": [], "cases": None, "err": None}
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
        info["pages"] = len(pdf)
        info["emb"] = pdf.embfile_count()
        if info["emb"]:
            info["emb_names"] = list(pdf.embfile_names())
        if "사례집" in name:
            info["cases"] = sum(len(re.findall(r"질의제목\s*\d+", pg.get_text())) for pg in pdf)
        pdf.close()
    except Exception as e:
        info["err"] = f"{type(e).__name__}: {e}"
    return info


def main():
    files = sorted(SRC.glob("*.parquet"))
    if not files:
        print(f"parquet 파일이 없습니다: {SRC}")
        return 1
    per = collections.defaultdict(list)
    for p in files:
        sp = split_of(p.name)
        try:
            df = pd.read_parquet(p, filters=[("category", "==", CATEGORY)])
        except Exception:
            df = pd.read_parquet(p)
            df = df[df["category"] == CATEGORY]
        print(f"읽는 중: {p.name} ({sp}) law {len(df)}개")
        for r in df.to_dict("records"):
            per[sp].append(inspect(" ".join(str(r["name"]).split()), bytes(r["content"]), p.name))

    total = collections.Counter()
    for sp in ("train", "val", "기타"):
        items = sorted(per.get(sp, []), key=lambda x: x["name"])
        if not items:
            continue
        print("\n" + "=" * 70)
        print(f"[{sp}] {CATEGORY} PDF {len(items)}개  (한 줄이 PDF 파일 하나)")
        print("=" * 70)
        for i, it in enumerate(items, 1):
            if it["err"]:
                print(f"{i:>3}. {it['name']}  ※ 열기 실패: {it['err']}")
                continue
            print(f"{i:>3}. {it['name']}")
            print(f"       쪽 {it['pages']} / {it['bytes']:,}B / 첨부파일 {it['emb']}개 / '%PDF-' {it['sig']}회")
            if it["emb_names"]:
                print(f"       ★ 첨부된 파일: {it['emb_names']}")
            if it["cases"] is not None:
                print(f"       └ 책 한 권 안의 사안(질의제목) {it['cases']}건 (PDF 파일이 아니라 책 내용)")
        total[f"{sp}_pdf"] = len(items)
        total[f"{sp}_pages"] = sum(x["pages"] or 0 for x in items)
        total["attach"] += sum(1 for x in items if x["emb"])
        total["multi_sig"] += sum(1 for x in items if x["sig"] > 1)
        total["fail"] += sum(1 for x in items if x["err"])

    print("\n" + "=" * 70)
    print("합계")
    for sp in ("train", "val", "기타"):
        if f"{sp}_pdf" in total:
            print(f"  {sp}: PDF {total[sp + '_pdf']}개 / {total[sp + '_pages']}쪽")
    print(f"  첨부파일이 있는 PDF: {total['attach']}개")
    print(f"  여러 PDF 를 이어 붙인 것으로 보이는 파일 (%PDF- 가 2회 이상): {total['multi_sig']}개")
    print(f"  열기 실패: {total['fail']}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())