"""Build a self-contained development comparison from the replayed run table."""

import csv
import json
from pathlib import Path

root = Path("results/regions")
page = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ReasonForge · Repair tradeoffs</title>
<style>
body{max-width:980px;margin:4% auto;padding:0 16px;background:#f5f5f0;color:#172e37;font:16px system-ui}
h1{letter-spacing:-.04em;margin-bottom:0}small{letter-spacing:.12em;color:#00655c;font-weight:700}
select{padding:8px;background:white;border:1px solid #9cadaa;border-radius:5px;margin:0 16px 10px 4px;font:inherit}
svg,table{width:100%;background:white;border-radius:8px}svg{margin:10px 0}
th,td{text-align:right;border-bottom:1px solid #ddd;padding:7px}th:first-child,td:first-child{text-align:left}
tr.best{color:#00655c;font-weight:bold}tr:hover{background:#fdf0c7}text{fill:#294654;font-size:14px}
</style><small>REASONFORGE / DEVELOPMENT</small><h1>Repair tradeoffs</h1>
<p>Higher accuracy and fewer changed decisions are preferable. Green marks the Pareto frontier within each comparison. Select a point or row to highlight the method.</p>
<label>Comparison <select id=task></select></label><label>Seed <select id=seed></select></label>
<svg viewBox="0 0 840 365" role=img aria-label="Accuracy versus decision drift"></svg>
<table><thead><tr><th>Method<th>Accuracy %<th>Drift %<th>Frontier</tr></thead><tbody></tbody></table>
<p>Digits use reversal accuracy and drift across development codes. Boolean rows use independent accuracy and drift on all assignments. Shapes and admissions use mean development accuracy and finite-domain drift. Digit comparisons include both source budgets. The eight-source controls were added after inspection.</p>
<script>
const data=DATA;
const task=document.querySelector('#task'),seed=document.querySelector('#seed'),svg=document.querySelector('svg');
for(const [el,idx] of [[task,0],[seed,1]])for(const v of new Set(data.map(r=>r[idx])))el.add(new Option(v,v));
function render(active=''){
 const a=data.filter(r=>r[0]==task.value&&r[1]==seed.value).sort((u,v)=>u[3]-v[3]);
 const x0=Math.min(...a.map(r=>r[3])), y0=Math.min(...a.map(r=>r[4]));
 const dx=Math.max(.1,a.at(-1)[3]-x0),dy=Math.max(.1,Math.max(...a.map(r=>r[4]))-y0);
 const x=r=>90+660*(r[3]-x0)/dx,y=r=>300-250*(r[4]-y0)/dy;
 let s='<text x="15" y="21">Accuracy %</text><text x="376" y="355">Decision drift %</text>';
 for(let i=0;i<=5;i++){
 let h=300-i*50,w=90+132*i;
 s+='<path stroke="#e4ebe9" d="M85 '+h+'H765 M'+w+' 43V307"/><text x="20" y="'+(h+5)+'">'+(y0+i*dy/5).toFixed(2)+'</text><text x="'+(w-14)+'" y="328">'+(x0+i*dx/5).toFixed(2)+'</text>';
 }
 s+='<polyline stroke="#008676" fill="none" points="'+a.filter(r=>r[5]).map(r=>x(r)+','+y(r)).join(' ')+'"/>';
 for(const r of a)s+='<circle cx="'+x(r)+'" cy="'+y(r)+'" r="6" fill="'+(r[5]?'#008676':'#8494ae')+'" data-id="'+r[2]+'"><title>'+r[2]+'</title></circle>';
 const r=a.find(r=>r[2]==active);
 if(r)s+='<circle cx="'+x(r)+'" cy="'+y(r)+'" r="10" fill="none" stroke="#b58920" stroke-width="3"/><text x="380" y="21">'+active+'</text>';
 svg.innerHTML=s;
 document.querySelector('tbody').innerHTML=a.map(r=>'<tr data-id="'+r[2]+'" class="'+(r[5]?'best':'')+'" style="'+(r[2]==active?'background:#fdf0c7':'')+'"><td>'+r[2]+'<td>'+r[4].toFixed(2)+'<td>'+r[3].toFixed(2)+'<td>'+(r[5]?'Yes':'—')+'</tr>').join('');
 document.querySelectorAll('[data-id]').forEach(el=>el.onclick=()=>render(el.dataset.id));
}
task.onchange=seed.onchange=()=>render();render();
</script></html>"""
if __name__ == "__main__":
    rows = []
    with (root / "runs.csv").open() as f:
        for r in csv.DictReader(f):
            task = r["task"]
            if task == "boolean" and r["method"] in (
                "mask",
                "refit",
                "skip",
                "formula",
            ):
                task = "constructions"
            rows.append(
                [
                    task,
                    int(r["seed"]),
                    r["method"],
                    float(r["drift"]) * 100,
                    float(r["reverse"] or r["accuracy"]) * 100,
                    int(r["pareto"]),
                ]
            )
    assert len(rows) == 310
    (root / "frontier.html").write_text(
        page.replace("=DATA;", "=" + json.dumps(rows).replace("<", r"\u003c") + ";")
    )
