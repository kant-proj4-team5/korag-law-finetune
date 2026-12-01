from pathlib import Path
import pandas as pd

BASE = Path(r"C:\Users\piglo\OneDrive\Desktop\KANT LLM\페이지 PDF\98. 프로젝트\pjoject3 Fine_tuning\docs\origin")
norm = lambda s: " ".join(str(s).split())

qa = pd.concat([pd.read_parquet(p) for p in sorted((BASE / "qa").glob("*.parquet"))])
law_src = set(qa[qa.category == "law"]["source"].map(norm))
adm_src = set(qa[qa.category == "administration"]["source"].map(norm))
print("qa 기준 law 문서:", len(law_src), "/ administration 문서:", len(adm_src))

for p in sorted((BASE / "sources").glob("*.parquet")):
    d = pd.read_parquet(p, columns=["category", "name"])   # content는 읽지 않음
    names = set(d["name"].map(norm))
    print("=" * 50)
    print(p.name, "행:", len(d), "고유 이름:", len(names))
    print("category 분포:", d["category"].value_counts().to_dict())
    print("law 문서 매칭:", len(names & law_src), "/", len(law_src))
    print("행정 문서 매칭:", len(names & adm_src), "/", len(adm_src))