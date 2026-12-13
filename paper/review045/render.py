import csv
import subprocess
import zipfile
from pathlib import Path
from statistics import mean

from playwright.sync_api import sync_playwright

P = Path(__file__).parent


def plot():
    with (P / "prefixes.csv").open() as f:
        rows = list(csv.DictReader(f))
    svg = [
        '<svg viewBox="0 0 660 208" width="100%" style="font:13px Arial;fill:#163950">'
    ]
    for t in range(0, 101, 25):
        y = 172 - 1.45 * t
        svg.append(
            f'<text x="36" y="{y + 4}" text-anchor="end">{t}%</text><path d="M42 {y}H636" stroke="#cbd6df"/>'
        )
    for j, color in enumerate(["#08685b", "#ad491a"]):
        points = []
        for ix, k in enumerate([16, 64, 128, 256, 696]):
            data = [
                (int(r["valid"]), int(r["pool"])) for r in rows if int(r["budget"]) == k
            ]
            v = mean(
                [g > 0 for g, n in data] if j == 0 else [g / max(n, 1) for g, n in data]
            )
            x = 62 + ix * 138
            y = 172 - v * 145
            points.append(f"{x},{y}")
            if not j:
                svg.append(f'<text x="{x}" y="192" text-anchor="middle">{k}</text>')
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/><text x="{x}" y="{y + (-10 if j == 0 else 18)}" text-anchor="middle">{v:.1%}</text>'
            )
        svg.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
    svg.append(
        '<text x="56" y="13" fill="#08685b">Coverage of valid minima</text><text x="345" y="13" fill="#ad491a">Single-nomination yield</text></svg>'
    )
    return "".join(svg)


css = """@page {size:A4;margin:0}body{margin:0;color:#192e40;font-family:Georgia}section{box-sizing:border-box;position:relative;padding:54px 68px;width:210mm;height:297mm;break-after:page}
header,footer{display:flex;justify-content:space-between;font:12px Arial;letter-spacing:.8px;color:#456274}header{border-bottom:1px solid #a4b6c3;padding-bottom:10px;margin-bottom:24px}footer{position:absolute;left:68px;right:68px;bottom:38px;border-top:1px solid #a4b6c3;padding-top:10px}
h1,h2,h3{font-family:Arial;line-height:1.12;margin:0 0 14px}h1{font-size:2em}h2{font-size:1.5em}h3{font-size:1.13em;color:#006752}strong,a{color:#005d51;text-decoration:none}main{line-height:1.45}p,li{margin:0 0 .8em}table{border-collapse:collapse;width:100%;font:.9em/1.3 Arial;margin:15px 0}td,th{padding:6px;border-bottom:1px solid #cdd8dd}th{background:#e1f0ed}table+p,.formula{font-size:.94em}.formula{margin:18px 0;text-align:center;font-style:italic}section:last-child h3:last-of-type~p{font-size:.89em}"""
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        args=["--disable-background-networking", "--disable-sync"],
    )
    chunks = (P / "manuscript.md").read_text().split("\n---\n")
    body = ""
    for i, chunk in enumerate(chunks, 1):
        html = subprocess.run(
            ["pandoc", "-f", "gfm", "-t", "html5"],
            input=chunk,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.replace("<!--FIGURE-->", plot())
        body += f"<section><header>REASONFORGE / 045<span>INTERNAL MANUSCRIPT</span></header><main>{html}</main><footer>Minimal prediction flips and counterexample discovery<span>{i} / 7</span></footer></section>"
    assert "<svg" in body and len(chunks) == 7
    page = browser.new_page(offline=True)
    page.set_content("<style>" + css + "</style>" + body)
    sizes = page.evaluate(
        """Array.from(document.querySelectorAll('section'),s=>{let m=s.querySelector('main'),f=s.querySelector('footer'),n=17;for(;n>=10;n-=.2){m.style.fontSize=n+'px';if(m.getBoundingClientRect().bottom<f.getBoundingClientRect().top-15)break}return n})"""
    )
    print(sizes)
    assert min(sizes) > 12
    page.pdf(
        path=str(P / "manuscript.pdf"),
        print_background=True,
        prefer_css_page_size=True,
        tagged=True,
        outline=True,
    )
    browser.close()
with zipfile.ZipFile(P / "internal.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(P.iterdir()):
        if path.suffix in (".csv", ".py", ".md", ".pdf"):
            z.write(path, path.name)
