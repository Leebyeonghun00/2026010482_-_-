"""입력 파일을 사용해 공고 비교, 논문 추천, 캘린더 생성을 재현한다."""
from pathlib import Path
import sys

examples = Path(__file__).resolve().parent
sys.path.insert(0, str(examples.parent))
from grants import manual, read_folder, suggest, score_conditions, prepare, with_papers, export

keywords = "신호주기, 보행시간, 교차로, 통행량, 도로설계"
notices, _ = manual((examples / "notices.txt").read_text(encoding="utf-8"))
pages, _ = read_folder(str(examples / "papers"))
print(f"공고 {len(notices)}건 · 연구실 논문 {len(set(p[0] for p in pages))}편")
rules = suggest(pages, keywords)
rows = with_papers(score_conditions(prepare(notices), rules, 10, 5), pages, rules)
for row in rows:
    print(f"{row['grade']:2} {row['score']:2}점  {row['title']}")
    print("  " + row["reason"])
    for paper in row["papers"]:
        print(f"  근거 · {paper['name']} p.{paper['page']}  {paper['quote']}")
out = Path("results")
events = export(rows, out)
print(f"내보내기 · {out}/opportunities.csv · {out}/deadlines.ics ({events}개 일정)")
