"""final_report.md → final_report.html → final_report.pdf (Chrome/Edge 헤드리스 인쇄).

WSL(python-markdown 설치된 venv)에서:  python docs/report/build_report_pdf.py
Windows 브라우저를 WSL interop으로 호출한다. --browser 로 경로를 바꿀 수 있다.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
BROWSERS = (
    "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
)
CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Malgun Gothic", "Noto Sans KR", sans-serif; font-size: 9.5pt; line-height: 1.5; color: #111; }
h1 { font-size: 16pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 13pt; margin-top: 18px; border-bottom: 1px solid #999; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 11pt; margin-top: 14px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8.5pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 3px 5px; vertical-align: top; }
th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 8.5pt; background: #f3f3f3; padding: 0 2px; }
pre { background: #f3f3f3; padding: 6px; font-size: 8pt; white-space: pre-wrap; }
pre code { background: none; }
blockquote { margin: 4px 0; padding: 2px 10px; border-left: 3px solid #999; color: #333; }
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE / "final_report.md"))
    ap.add_argument("--out", default=str(HERE / "final_report.pdf"))
    ap.add_argument("--browser", default=None)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    body = markdown.markdown(src.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    title = "임베디드 시스템 텀프로젝트 최종 보고서"
    html = out.with_suffix(".html")
    html.write_text(
        f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{CSS}</style></head><body>{body}</body></html>",
        encoding="utf-8",
    )

    browser = args.browser or next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        raise SystemExit("Chrome/Edge를 찾지 못함: --browser 로 지정")

    def winpath(p: Path) -> str:
        return subprocess.run(["wslpath", "-w", str(p.resolve())], capture_output=True, text=True, check=True).stdout.strip()

    out.unlink(missing_ok=True)
    subprocess.run(
        [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={winpath(out.parent)}\\{out.name}", "file:///" + winpath(html).replace("\\", "/")],
        check=True,
    )
    if not out.is_file():
        raise SystemExit("PDF 생성 실패")
    html.unlink()
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
