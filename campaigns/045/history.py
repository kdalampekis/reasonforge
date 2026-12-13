"""Build the documentary inventory from Git, without executing research code."""

import csv
import re
import subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def table(text):
    return {
        v[0]: v[1:]
        for line in text.splitlines()
        if line.startswith("|")
        and (v := [t.strip() for t in line.strip("|").split("|")])
        and re.fullmatch("[A-Z]+[0-9]+", v[0])
    }


def save(name, columns, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


def main():
    arch = table(Path("docs/architecture.md").read_text())
    source = "docs/experiment_catalog.md"
    catalog = table(Path(source).read_text())
    commits = git("rev-list", "--reverse", "506c2bf", "--", source).splitlines()
    first: dict[str, str] = {}
    for sha in commits:
        for key in table(git("show", sha + ":" + source)):
            first.setdefault(key, sha[:7])
    assert len(catalog) == 79
    records = []
    for key, item in catalog.items():
        family = key.rstrip("0123456789")
        title, design = arch.get(key, [item[0], item[-1]])
        evidence = {
            "Z": "iteration depth mechanism utility interaction",
            "Y": "integration",
            "X": "discovery",
            "PR": "discovery",
        }.get(family, "pilot p3 next regions")
        role = {
            "Z2": "direct discovery lineage, reused development task",
            "Y1": "earlier discovery signals on shared platform",
            "X1": "precursor blind search, different setup",
            "C5": "earlier size and source controls",
            "A2": "related mask control on D1",
        }.get(key, "distinct question or no comparable test documented")
        records.append(
            [
                key,
                title,
                design,
                first[key],
                item[1],
                " | ".join(item[2:]),
                role,
                " ".join(f"results/{e}/report.md" for e in evidence.split()),
            ]
        )
    save(
        "families.csv",
        [
            "id",
            "scope",
            "design_or_limit",
            "earliest_catalog_commit",
            "execution",
            "evidence_and_exclusions",
            "selection_relation",
            "report_index",
        ],
        records,
    )
    files = (
        sorted(Path("docs/decisions").glob("*.md"))
        + sorted(Path("results").glob("*/report.md"))
        + [
            Path(x)
            for x in [
                "docs/architecture.md",
                "docs/scientific-synthesis.md",
                "docs/publication-assessment.md",
                "campaigns/044/report.md",
                "campaigns/044/closure.md",
                "paper/manuscript.html",
                "proposals/045/README.md",
            ]
        ]
    )
    log = git("log", "--reverse", "--format=@@%h %as", "--name-only", "506c2bf")
    entries = []
    for seg in log.split("@@")[1:]:
        ident, *paths = seg.strip().splitlines()
        for p in files:
            if str(p) in paths:
                entries.append([*ident.split(), str(p)])
    save("chronology.csv", ["commit", "git_date", "file"], entries)
    print(len(records), Counter(row[4] for row in records[:51]), len(entries))


if __name__ == "__main__":
    main()
