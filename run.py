"""python run.py  ->  outputs/results.json + outputs/report.html (single self-contained page)."""
import json
from pathlib import Path
import analyze

res = analyze.main()
html = Path("template.html").read_text(encoding="utf-8").replace(
    "__DATA__", json.dumps(res, ensure_ascii=False).replace("</", "<\\/"))
Path("outputs/report.html").write_text(html, encoding="utf-8")
print("Saved outputs/report.html", round(len(html) / 1024), "kB")
