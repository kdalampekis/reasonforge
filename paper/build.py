"""Build the seed figure and a print PDF from local sources."""

import csv
import os
from fractions import Fraction
from pathlib import Path

from playwright.sync_api import sync_playwright

here = Path(__file__).resolve().parent
with (here / "reproduction/seeds.csv").open() as f:
    rows = list(csv.DictReader(f))
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 198" font-family="Arial" font-size="11" fill="#173445"><title>Expected difference per 16 slots by seed</title>'
]
for k in range(5):
    y = 155.0 - 32 * k
    svg.append(
        f'<path d="M27 {y}H635" stroke="#ccd4d9"/><text x="8" y="{y + 4}">{k}</text>'
    )
for i in range(20):
    x = 43 + i * 30
    svg.append(f'<text x="{x}" y="172" text-anchor="middle">{101 + i}</text>')
    for arch, offset in [("deep", -4), ("original", 4)]:
        (r,) = [v for v in rows if v["arch"] == arch and int(v["seed"]) == 101 + i]
        d = Fraction(r["expected"]) - Fraction(r["reference"])
        assert 0 < d < 4
        y = 155 - 32 * float(d)
        if arch == "deep":
            svg.append(f'<circle cx="{x + offset}" cy="{y}" r="4" fill="#006758"/>')
        else:
            svg.append(
                f'<rect x="{x + offset - 3.5}" y="{y - 3.5}" width="7" height="7" stroke-width="1.6" fill="white" stroke="#994000"/>'
            )
svg.append(
    '<text x="28" y="13">Additional expected hits per 16 slots</text><circle cx="442" cy="9" r="4" fill="#006758"/><text x="452" y="13">Deeper</text><rect x="527" y="5" width="7" height="7" stroke-width="1.6" fill="white" stroke="#994000"/><text x="541" y="13">Original</text><text x="330" y="192" text-anchor="middle">Training seed</text></svg>'
)
(here / "seeds.svg").write_text("\n".join(svg) + "\n")
with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.environ.get(
            "CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        ),
        args=[
            "--disable-background-networking",
            "--disable-sync",
            "--disable-component-update",
        ],
    )
    page = browser.new_page(offline=True)
    page.emulate_media(media="print")
    page.goto((here / "manuscript.html").as_uri())
    gaps = page.evaluate(
        """Array.from(document.querySelectorAll('section'),s=>Math.round(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))"""
    )
    assert len(gaps) == 8 and min(gaps) > 12, gaps
    print(gaps)
    page.pdf(
        path=str(here / "discovery.pdf"),
        prefer_css_page_size=True,
        print_background=True,
        tagged=True,
        outline=True,
    )
    browser.close()
