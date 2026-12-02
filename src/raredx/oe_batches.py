"""OpenEvidence collection in small, prioritised batches (free / rate-limited account).

Each batch = a few complete case triplets (FULL + SEL + RAND of the same cases, same repeat), so every
finished batch is analysable on its own (paired within case). Batches are ordered by priority:

  tier 1  pilot cases, repeat 1      (fallback level C: matches the 30-case API pilot)
  tier 2  other cases, repeat 1      (all 100 cases x 1 repeat)
  tier 3  all cases, repeat 2
  tier 4  all cases, repeat 3

Per batch this writes the standard collection sheet (CSV, ingestible by `04_openevidence.py ingest`) and a
self-contained offline HTML worksheet that helps a human copy prompts, builds the SEL turn-2 prompt from the
letters OE chose (exact frozen wording), checks answer formats, autosaves, and exports the filled CSV.
Nothing here contacts OpenEvidence: a person pastes every prompt by hand (terms of service).
"""
from __future__ import annotations

import csv
import html
import json
import random
from itertools import combinations
from pathlib import Path

from .oe import SHEET_FIELDS
from .prompts import LETTERS, RETRY_DX, RETRY_SEL, full_prompt, rand_prompt, sel_turn1, sel_turn2
from .runner import rand_pair_for


def plan_batches(cases: list[dict], repeats: list[int], cases_per_batch: int, seed: int) -> list[dict]:
    """Return [{batch, tier, repeat, case_ids}] in priority order. Deterministic."""
    pilot = sorted(c["case_id"] for c in cases if c.get("pilot"))
    other = sorted(c["case_id"] for c in cases if not c.get("pilot"))
    tiers: list[tuple[str, int, list[str]]] = []
    for r in repeats:
        if r == 1:
            tiers += [("pilot-r1", 1, pilot), ("nonpilot-r1", 1, other)]
        else:
            tiers.append((f"all-r{r}", r, pilot + other))
    out = []
    for tier, r, ids in tiers:
        ids = list(ids)
        random.Random(f"{seed}|oe-batch|{tier}").shuffle(ids)  # spread organ systems/difficulty across batches
        for i in range(0, len(ids), cases_per_batch):
            out.append({"batch": len(out) + 1, "tier": tier, "repeat": r, "case_ids": sorted(ids[i:i + cases_per_batch])})
    return out


def batch_rows(batch: dict, by_id: dict[str, dict], conditions: list[str], seed: int) -> list[dict]:
    rows = []
    for cid in batch["case_ids"]:
        c, r = by_id[cid], batch["repeat"]
        for cond in conditions:
            if cond == "FULL":
                p1 = full_prompt(c)
            elif cond == "RAND":
                p1 = rand_prompt(c, rand_pair_for(c, r, seed))
            elif cond == "SEL":
                p1 = sel_turn1(c)
            else:
                raise ValueError(cond)
            rows.append({"response_id": f"OpenEvidence|main|{cid}|{cond}|{r}", "case_id": cid, "condition": cond,
                         "repeat": r, "prompt_turn1": p1})
    # interleave conditions within the batch so collection time is not confounded with condition
    random.Random(f"{seed}|oe-batch-order|{batch['batch']}").shuffle(rows)
    for i, row in enumerate(rows, 1):
        row["order"] = i
    return rows


def turn2_options(case: dict) -> dict[str, str]:
    """All possible SEL turn-2 prompts, keyed 'A,C' (sorted letters). Exact frozen wording."""
    return {f"{LETTERS[i]},{LETTERS[j]}": sel_turn2(case, [i, j]) for i, j in combinations(range(len(case["menu"])), 2)}


def write_sheet(rows: list[dict], path: Path, collector: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ({**r, "collector": collector}).get(k, "") for k in SHEET_FIELDS})


def write_worksheet(batch: dict, rows: list[dict], by_id: dict[str, dict], path: Path) -> None:
    data = {
        "batch": batch["batch"], "tier": batch["tier"], "repeat": batch["repeat"], "fields": SHEET_FIELDS,
        "retry_dx": RETRY_DX, "retry_sel": RETRY_SEL,
        "rows": [{**r, "n_menu": len(by_id[r["case_id"]]["menu"]),
                  "turn2": turn2_options(by_id[r["case_id"]]) if r["condition"] == "SEL" else {}} for r in rows],
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    title = f"OE batch {batch['batch']:02d}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload), encoding="utf-8")


def write_batches(cases: list[dict], out_dir: Path, repeats: list[int], cases_per_batch: int,
                  conditions: list[str], seed: int, collector: str = "") -> list[dict]:
    by_id = {c["case_id"]: c for c in cases}
    plan = plan_batches(cases, repeats, cases_per_batch, seed)
    manifest = []
    for b in plan:
        rows = batch_rows(b, by_id, conditions, seed)
        stem = f"oe_batch_{b['batch']:02d}_{b['tier']}"
        write_sheet(rows, out_dir / f"{stem}.csv", collector)
        write_worksheet(b, rows, by_id, out_dir / f"{stem}.html")
        n_sel = sum(r["condition"] == "SEL" for r in rows)
        manifest.append({"batch": b["batch"], "tier": b["tier"], "repeat": b["repeat"],
                         "n_conversations": len(rows), "n_messages_min": len(rows) + n_sel,
                         "case_ids": " ".join(b["case_ids"]), "csv": f"{stem}.csv", "worksheet": f"{stem}.html"})
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    return manifest


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--mute:#57534e;--line:#e7e5e4;--acc:#1d4ed8;--ok:#15803d;--warn:#b45309;--bad:#b91c1c;--code:#f5f5f4}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--card:#292524;--ink:#f5f5f4;--mute:#a8a29e;--line:#44403c;--acc:#93c5fd;--ok:#4ade80;--warn:#fbbf24;--bad:#f87171;--code:#1c1917}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:17px;margin:0 12px 0 0}main{max-width:980px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:0 0 16px}
.card.done{border-left:5px solid var(--ok)}.row-h{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.tag{font-size:12px;padding:2px 8px;border-radius:99px;border:1px solid var(--line);color:var(--mute)}
.tag.cond{font-weight:600;color:var(--acc);border-color:var(--acc)}
pre{white-space:pre-wrap;background:var(--code);border:1px solid var(--line);border-radius:8px;padding:10px;max-height:220px;overflow:auto;font:13px/1.45 ui-monospace,Menlo,monospace;margin:6px 0}
textarea{width:100%;min-height:90px;font:13px/1.4 ui-monospace,Menlo,monospace;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink)}
input[type=text]{font:14px system-ui;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink)}
button{font:14px system-ui;padding:6px 12px;border-radius:8px;border:1px solid var(--acc);background:transparent;color:var(--acc);cursor:pointer}
button.primary{background:var(--acc);color:var(--card)}button:disabled{opacity:.4;cursor:default}
label{display:block;font-size:13px;color:var(--mute);margin:10px 0 2px}.step{font-weight:600;margin-top:12px}
.st{font-size:13px}.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.mute{color:var(--mute);font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}@media (max-width:640px){.grid{grid-template-columns:1fr}}
</style></head><body>
<header><h1 id="h"></h1><span id="prog" class="mute"></span>
<span>Collector initials <input type="text" id="collector" size="5"></span>
<button class="primary" id="dl">Download filled CSV</button><button id="reset">Clear saved answers</button></header>
<main>
<div class="card"><b>How to use</b> (one row at a time, in order):
<ol class="mute" style="margin:6px 0 0;padding-left:20px">
<li>Open a <b>new chat</b> in OpenEvidence for every row. Never continue an old chat; ignore suggested follow-ups.</li>
<li>Click <b>Copy prompt</b>, paste into OE, send.</li>
<li><b>FULL / RAND:</b> paste OE's whole answer (incl. references) into <i>Answer</i>. If the format check fails, click <b>Copy re-ask</b>, send it once in the same chat, tick <i>re-asked</i>, and replace the answer with OE's new reply.</li>
<li><b>SEL:</b> paste OE's first reply into <i>Turn-1 answer</i>; type the two letters it chose (e.g. <code>C, F</code>). Click <b>Copy turn-2 prompt</b>, paste it in the <b>same chat</b>, then paste OE's diagnoses into <i>Answer</i>.</li>
<li>Paste the cited references (one per line, <code>title | url</code>) and note anything odd (refusal, rate limit, OE asked a question).</li>
<li>Answers autosave in this browser. At the end (or any time) click <b>Download filled CSV</b> and give the file to the analysis team.</li></ol></div>
<div id="rows"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const KEY='oe-batch-'+D.batch+'-'+D.tier;
let S={};try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}};
document.getElementById('h').textContent=`OpenEvidence batch ${String(D.batch).padStart(2,'0')} · ${D.tier} · repeat ${D.repeat}`;
const col=document.getElementById('collector');col.value=S._collector||'';col.oninput=()=>{S._collector=col.value.trim();save()};
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function copy(t,b){try{await navigator.clipboard.writeText(t)}catch(e){const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()}const o=b.textContent;b.textContent='Copied ✓';setTimeout(()=>b.textContent=o,1200)}
function dxOk(t){if(!t)return null;const n=[1,2,3].filter(i=>new RegExp('(^|\\n)\\s*(\\*\\*)?'+i+'[.)]\\s*\\S').test(t)).length;return n===3}
function letters(t,n){const m=(t||'').toUpperCase().match(/\b[A-Z]\b/g)||[];if(m.length!==2||m[0]===m[1])return null;const ix=m.map(c=>c.charCodeAt(0)-65);if(ix.some(i=>i>=n))return null;return m.sort().join(',')}
function sync(i){const r=D.rows[i],s=S[r.response_id]||{},card=document.getElementById('c'+i);
 const st=card.querySelector('.fmt');const ok=dxOk(s.raw_response);
 st.innerHTML=ok===null?'<span class="mute">no answer yet</span>':ok?'<span class="ok">✓ 3 ranked diagnoses found</span>':'<span class="warn">⚠ not in 1./2./3. format: re-ask once</span>';
 if(r.condition==='SEL'){const k=letters(s.choices,r.n_menu),t2=card.querySelector('.t2'),b=card.querySelector('.ct2'),ls=card.querySelector('.lst');
  t2.textContent=k?r.turn2[k]:'';b.disabled=!k;ls.innerHTML=!s.choices?'':k?'<span class="ok">✓ '+k+'</span>':'<span class="bad">need two different letters A–'+String.fromCharCode(64+r.n_menu)+'</span>';}
 const done=!!(s.raw_response&&(r.condition!=='SEL'||letters(s.choices,r.n_menu)));card.classList.toggle('done',done);
 const n=D.rows.filter(x=>{const y=S[x.response_id]||{};return y.raw_response&&(x.condition!=='SEL'||letters(y.choices,x.n_menu))}).length;
 document.getElementById('prog').textContent=`${n} / ${D.rows.length} rows done`;}
function field(i,name,lab,ph){return `<label>${lab}</label><textarea data-i="${i}" data-f="${name}" placeholder="${ph||''}"></textarea>`}
const box=document.getElementById('rows');
D.rows.forEach((r,i)=>{const sel=r.condition==='SEL';const c=document.createElement('div');c.className='card';c.id='c'+i;
 c.innerHTML=`<div class="row-h"><b>Row ${r.order} / ${D.rows.length}</b><span class="tag cond">${r.condition}</span><span class="tag">${r.case_id}</span><span class="tag">repeat ${r.repeat}</span><span class="st fmt"></span></div>
 <div class="step">1. New OE chat → copy prompt${sel?' (turn 1)':''}</div><pre>${esc(r.prompt_turn1)}</pre><button class="cp">Copy prompt</button>
 ${sel?`${field(i,'raw_response_turn1','Turn-1 answer (OE\'s letter choice, full text)')}
 <div class="grid"><div><label>Letters OE chose</label><input type="text" data-i="${i}" data-f="choices" placeholder="e.g. C, F" size="10"> <span class="st lst"></span></div>
 <div><label>Turn-1 not in format?</label><button class="rs">Copy re-ask (letters)</button> <label style="display:inline;margin:0"><input type="checkbox" data-i="${i}" data-f="retry_sel"> re-asked once</label></div></div>
 <div class="step">2. Same chat → copy turn-2 prompt</div><pre class="t2"></pre><button class="ct2" disabled>Copy turn-2 prompt</button>`:''}
 ${field(i,'raw_response','Answer: OE\'s full reply with the 3 diagnoses (incl. references)')}
 <div class="row-h" style="margin-top:6px"><button class="rd">Copy re-ask (diagnoses)</button><label style="margin:0"><input type="checkbox" data-i="${i}" data-f="format_retry"> re-asked once</label></div>
 <div class="grid"><div>${field(i,'citations','References (one per line: title | url)')}</div><div>${field(i,'notes','Notes (refusal, rate limit, OE asked a question…)')}</div></div>`;
 box.appendChild(c);
 c.querySelector('.cp').onclick=e=>copy(r.prompt_turn1,e.target);
 c.querySelector('.rd').onclick=e=>copy(D.retry_dx,e.target);
 if(sel){c.querySelector('.rs').onclick=e=>copy(D.retry_sel,e.target);c.querySelector('.ct2').onclick=e=>{const k=letters((S[r.response_id]||{}).choices,r.n_menu);if(k)copy(r.turn2[k],e.target)}}
 c.querySelectorAll('[data-f]').forEach(el=>{const s=S[r.response_id]||{};const f=el.dataset.f;
  if(el.type==='checkbox')el.checked=!!s[f];else el.value=s[f]||'';
  el.addEventListener('input',()=>{const s=S[r.response_id]=S[r.response_id]||{};s[f]=el.type==='checkbox'?(el.checked?1:0):el.value;
   if(!s.collected_at&&(s.raw_response||s.raw_response_turn1))s.collected_at=new Date().toISOString().slice(0,16);save();sync(i)})});
 sync(i);});
function csvCell(v){v=v==null?'':String(v);return /[",\n\r]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
document.getElementById('dl').onclick=()=>{const L=[D.fields.join(',')];
 D.rows.forEach(r=>{const s=S[r.response_id]||{};const k=r.condition==='SEL'?letters(s.choices,r.n_menu):null;
  const o={...r,collector:S._collector||'',choices:k?k.replace(',',', '):(s.choices||''),prompt_turn2:k?r.turn2[k]:'',
   raw_response_turn1:s.raw_response_turn1||'',raw_response:s.raw_response||'',citations:s.citations||'',
   format_retry:(s.format_retry?1:0)+(s.retry_sel?1:0),collected_at:s.collected_at||'',notes:s.notes||'',dx1:'',dx2:'',dx3:''};
  L.push(D.fields.map(f=>csvCell(o[f])).join(','))});
 const b=new Blob([L.join('\r\n')+'\r\n'],{type:'text/csv'});const a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download=`oe_batch_${String(D.batch).padStart(2,'0')}_${D.tier}_filled.csv`;a.click();};
document.getElementById('reset').onclick=()=>{if(confirm('Delete all answers saved for this batch in this browser? Download the CSV first.')){S={};save();location.reload()}};
</script></body></html>
"""
