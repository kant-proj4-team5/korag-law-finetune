# 09_count_sources.py
# docs\origin\sources 안의 parquet 마다 분야(category)별 PDF 개수를 센다.
# content(PDF 본문)는 읽지 않아서 빠르다. 아무것도 저장하지 않고 화면에만 출력한다.
#
# 실행:  uv run python 09_count_sources.py            (개수만)
#        uv run python 09_count_sources.py --names    (law PDF 이름 목록까지)
from pathlib import Path
import sys, collections
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SRC = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin\sources")
CATEGORY = "law"
SHOW_NAMES = "--names" in sys.argv


def split_of(fname):
    if fname.startswith("train"):
        return "train"
    if fname.startswith("validation"):
        return "val"
    return "기타"


def main():
    files = sorted(SRC.glob("*.parquet"))
    if not files:
        print(f"parquet 파일이 없습니다: {SRC}")
        return 1
    print(f"폴더: {SRC}")
    print(f"parquet 파일 {len(files)}개\n")

    per_split = collections.defaultdict(lambda: {"files": 0, "rows": 0, "law": 0, "law_names": set()})
    for p in files:
        df = pd.read_parquet(p, columns=["name", "category"])
        df["name"] = df["name"].map(lambda s: " ".join(str(s).split()))
        cnt = df["category"].value_counts().to_dict()
        law = df[df["category"] == CATEGORY]
        sp = split_of(p.name)
        print("=" * 60)
        print(f"{p.name}   [{sp}]")
        print(f"  전체 행 {len(df)} / 고유 파일명 {df['name'].nunique()}")
        print("  분야별:", ", ".join(f"{k}={v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])))
        print(f"  {CATEGORY} PDF: {len(law)}개 (고유 파일명 {law['name'].nunique()}개)")
        if SHOW_NAMES and len(law):
            for i, n in enumerate(sorted(law["name"]), 1):
                print(f"    {i:>3}. {n}")
        s = per_split[sp]
        s["files"] += 1
        s["rows"] += len(df)
        s["law"] += len(law)
        s["law_names"] |= set(law["name"])

    print("\n" + "=" * 60)
    print(f"분할별 합계 ({CATEGORY})")
    tot = 0
    for sp in ("train", "val", "기타"):
        if sp in per_split:
            s = per_split[sp]
            print(f"  {sp}: parquet {s['files']}개, 전체 {s['rows']}행 중 {CATEGORY} {s['law']}개 (고유 {len(s['law_names'])}개)")
            tot += len(s["law_names"])
    print(f"  합계: {tot}개")
    both = per_split["train"]["law_names"] & per_split["val"]["law_names"] if "train" in per_split and "val" in per_split else set()
    print(f"  train 과 val 에 모두 있는 파일명: {len(both)}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())