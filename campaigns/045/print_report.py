"""Local typesetting only, no remote assets or external uploads."""

import csv
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

P = Path(__file__).parent


def figure():
    with (P / "tables/blocks.csv").open() as f:
        data = list(csv.DictReader(f))
    svg = [
        '<svg viewBox="0 0 680 168" width="100%" style="font:12px Arial;fill:#214057">'
    ]
    for t in range(-3, 7):
        x = 92.0 + (t + 3) * 60
        svg.append(
            f'<path d="M{x} 9v129" stroke="{("#547386" if t == 0 else "#dce6ec")}"/><text x="{x}" y="154" text-anchor="middle">{t}</text>'
        )
    for h in range(4):
        y = 24 + 32 * h
        svg.append(f'<text x="18" y="{y + 4}">H{h + 1}</text>')
        for i, row in enumerate(data):
            x = 272 + 60 * float(row[f"H{h + 1}"])
            svg.append(
                f'<circle cx="{x}" cy="{y + (i % 5 - 2) * 3}" r="2.6" fill="{("#a93d1e" if x < 272 else "#006b5a")}" opacity=".75"/>'
            )
    return (
        "".join(svg)
        + "</svg><aside>Figure 1. Each mark represents one paired block difference in hits per 16. Vertical offsets reduce overlap. Values left of zero favor the comparator.</aside>"
    )


def render(md):
    return subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "html5", "--wrap=none"],
        input=md,
        text=True,
        capture_output=True,
        check=True,
    ).stdout


css = """@page{size:A4;margin:0}body{margin:0;color:#1b3042;font-family:Georgia,serif}section{box-sizing:border-box;position:relative;padding:55px 64px;width:210mm;height:297mm;break-after:page}header,footer,aside{font:12px/1.4 Arial;color:#476577}header,footer{display:flex;justify-content:space-between;letter-spacing:1px}header{border-bottom:1px solid #88a8b2;padding-bottom:10px;margin-bottom:22px}footer{position:absolute;left:64px;right:64px;bottom:35px;border-top:1px solid #88a8b2;padding-top:9px}h1,h2,h3{font-family:Arial;color:#122f49;line-height:1.14;margin:0 0 12px}h1{font-size:1.9em}h2{font-size:1.4em}h3{font-size:1.13em}p{margin:0 0 .86em}strong{color:#005a51}main{font-size:16px;line-height:1.4}table{width:100%;border-collapse:collapse;font: .87em/1.32 Arial;margin:14px 0}th,td{padding:6px 5px;text-align:left;border-bottom:1px solid #c8d9de;vertical-align:top}th{background:#dceeee;color:#0c4748}tr:nth-child(even){background:#f6f9fa}a{color:#006559;text-decoration:none}aside{margin:7px 0 16px}section:nth-child(7) td:first-child{width:6%}section:nth-child(7) td:nth-child(2){width:24%}section:nth-child(7) td{padding:4px}"""
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        args=[
            "--disable-background-networking",
            "--disable-sync",
            "--disable-component-update",
        ],
    )
    for name in ["report", "revision"]:
        sections = (P / (name + ".md")).read_text().split("\n## ")
        blocks = [render(("## " if i else "") + s) for i, s in enumerate(sections)]
        if name == "report":
            blocks = [
                blocks[0] + blocks[1],
                blocks[2] + figure(),
                *blocks[3:8],
                blocks[8] + blocks[9],
            ]
        else:
            blocks = ["".join(blocks[:4]), blocks[4], blocks[5] + blocks[6]]
        html = (
            "<style>"
            + css
            + "</style>"
            + "".join(
                f"<section><header>REASONFORGE &nbsp; / &nbsp; 045 <span>INTERNAL · {name.upper()}</span></header><main>{s}</main><footer>Adversarial validation<span>{i + 1} / {len(blocks)}</span></footer></section>"
                for i, s in enumerate(blocks)
            )
        )
        page = browser.new_page(offline=True)
        page.set_content(html)
        sizes = page.evaluate(
            """Array.from(document.querySelectorAll('section'),s=>{let m=s.querySelector('main'),f=s.querySelector('footer'),n=17;for(;n>=10;n-=.2){m.style.fontSize=n+'px';if(m.getBoundingClientRect().bottom <f.getBoundingClientRect().top-14)break}return n})"""
        )
        print(name, sizes)
        assert min(sizes) > 10
        page.pdf(
            path=str(P / (name + ".pdf")),
            print_background=True,
            prefer_css_page_size=True,
            tagged=True,
            outline=True,
        )
    browser.close()
