"""Local typesetting only, no remote assets or external uploads."""

import base64
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

P = Path(__file__).parent


def render(md):
    return subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "html5", "--wrap=none"],
        input=md,
        text=True,
        capture_output=True,
        check=True,
    ).stdout


css = """@page{size:A4;margin:0}body{margin:0;color:#1b3042;font-family:Georgia,serif}section{box-sizing:border-box;position:relative;padding:55px 64px;width:210mm;height:297mm;break-after:page}header,footer,aside{font:12px/1.4 Arial;color:#476577}header,footer{display:flex;justify-content:space-between;letter-spacing:1px}header{border-bottom:1px solid #88a8b2;padding-bottom:10px;margin-bottom:22px}footer{position:absolute;left:64px;right:64px;bottom:35px;border-top:1px solid #88a8b2;padding-top:9px}h1,h2,h3{font-family:Arial;color:#122f49;line-height:1.14;margin:0 0 12px}h1{font-size:1.9em}h2{font-size:1.4em}h3{font-size:1.13em}p{margin:0 0 .86em}strong{color:#005a51}main{font-size:16px;line-height:1.4}table{width:100%;border-collapse:collapse;font: .87em/1.32 Arial;margin:14px 0}th,td{padding:6px 5px;text-align:left;border-bottom:1px solid #c8d9de;vertical-align:top}th{background:#dceeee;color:#0c4748}tr:nth-child(even){background:#f6f9fa}a{color:#006559;text-decoration:none}aside{margin:7px 0 16px}section:nth-child(99) td:first-child{width:6%}section:nth-child(99) td:nth-child(2){width:24%}section:nth-child(99) td{padding:4px}"""
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        args=[
            "--disable-background-networking",
            "--disable-sync",
            "--disable-component-update",
        ],
    )
    for name in ["report", "discussion"]:
        sections = (P / (name + ".md")).read_text().split("\n## ")
        blocks = [render(("## " if i else "") + s) for i, s in enumerate(sections)]
        for pic in ["examples.png", "curves.png", "frontier.png"]:
            url = (
                "data:image/png;base64,"
                + base64.b64encode((P / pic).read_bytes()).decode()
            )
            blocks = [s.replace(f'src="{pic}"', f'src="{url}"') for s in blocks]
        style = "img{display:block;max-width:85%;margin:auto}"
        if name == "discussion":
            style += "@page{size: 1200px 675px}section{width:1200px;height:675px;padding:40px 65px;font-family:Arial}h1,h2{font-size:39px}main{max-width:1040px}img{max-height:334px}footer{bottom:24px}p{line-height:1.35}"
        html = (
            "<style>"
            + css
            + style
            + "</style>"
            + "".join(
                f"<section><header>REASONFORGE &nbsp; / &nbsp; LR-18 <span>INTERNAL · {name.upper()}</span></header><main>{s}</main><footer>Independent image evaluation<span>{i + 1} / {len(blocks)}</span></footer></section>"
                for i, s in enumerate(blocks)
            )
        )
        page = browser.new_page(offline=True)
        page.set_content(html)
        sizes = page.evaluate(
            """Array.from(document.querySelectorAll('section'),s=>{let m=s.querySelector('main'),f=s.querySelector('footer'),n=(document.querySelector('section').offsetWidth>950?26:17);for(;n>=10;n-=.2){m.style.fontSize=n+'px';if(m.getBoundingClientRect().bottom <f.getBoundingClientRect().top-14)break}return n})"""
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
