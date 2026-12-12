"""Minimal web front end (Flask). Run: python app.py"""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict

from flask import Flask, jsonify, request

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Word Finder</title>
<style>
body{font-family:Arial,sans-serif;margin:0;background:#fff;color:#222}
header{background:#1F3F7A;color:#fff;padding:14px 24px;font-size:20px;font-weight:bold}
main{display:flex;gap:24px;padding:24px;flex-wrap:wrap}
.col{flex:1 1 420px}.side{flex:0 0 280px;background:#FFF8E1;border:1px solid #E0B84C;border-radius:8px;padding:14px;display:none}
label{display:block;font-weight:bold;margin:12px 0 4px}
textarea,input{width:100%;box-sizing:border-box;padding:8px;font-size:15px;border:1px solid #999;border-radius:6px}
button{background:#1F3F7A;color:#fff;border:0;padding:10px 18px;border-radius:6px;font-size:15px;margin-top:12px;cursor:pointer}
.opt{background:#fff;color:#222;border:1px solid #E0B84C;display:block;width:100%;margin-top:8px}
.r{border:1px solid #bbb;border-radius:6px;padding:8px 12px;margin-top:8px}.r:first-child{background:#E8EEF8}
.meta{color:#555;font-size:13px}
.warn{background:#FDECEA;border:1px solid #D93025;color:#8A1C14;border-radius:6px;padding:8px 12px;margin-top:12px}
.panel{border:1px solid #bbb;border-radius:6px;padding:8px 12px;margin-top:12px;background:#F7F7F7;font-size:14px}
.panel h4{margin:0 0 6px}.chip{display:inline-block;border-radius:10px;padding:1px 8px;margin:2px;font-size:13px;background:#E8EEF8}
.chip.bad{background:#FBE3E3;text-decoration:line-through}.chip.kept{background:#DDF2DD}
</style></head><body><header>Word Finder</header><main>
<div class="col">
<label for="d">1. Describe the word you're looking for</label>
<input id="d" placeholder="the fear of heights, starts with a-c">
<label for="s">2. Paste the sentence you're writing (use ___ for the blank)</label>
<textarea id="s" rows="3" placeholder="She never looked down from the balcony because of her ___."></textarea>
<button id="go">Find word</button>
<div id="warn"></div><h3>Suggestions</h3><div id="out"></div>
<div class="panel" id="sym" style="display:none"><h4>What the WordNet rules did</h4><div id="symbody"></div></div></div>
<div class="side" id="side"><b>Not it? Quick question</b><p id="q"></p><div id="opts"></div></div>
</main><script>
const $=id=>document.getElementById(id);
let lastId=null;
function show(data){
  lastId=data.request_id;
  $('out').innerHTML=data.results.map((r,i)=>`<div class="r"><b>${i+1}. ${r.word}</b>
   <span class="meta">${r.pos||''} score ${r.score.toFixed(2)} · from ${(r.sources||[]).join(', ')}</span><div>${r.explanation||''}</div>
   <div class="meta">${r.filled||''}</div></div>`).join('')||'<p>No candidates passed the rules.</p>';
  const esc=t=>String(t==null?'':t).replace(/[&<>"]/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[ch]));
  const kept=new Set(data.results.map(r=>r.word.toLowerCase()));
  const rej=new Map((data.rejected||[]).map(r=>[r.word.toLowerCase(),r.reason]));
  const c=data.constraints||{};
  const cons=[c.pos&&'part of speech: '+c.pos,c.form&&c.form!=='base'&&'form: '+c.form,
    c.first_letters&&'starts with: '+c.first_letters].filter(Boolean).join(' · ')||'none detected';
  const llm=(data.llm_raw||[]).map(o=>{const w=o.word.toLowerCase();
    const cls=rej.has(w)?'bad':(kept.has(w)?'kept':'');
    return `<span class="chip ${cls}" title="${esc(rej.get(w)||'')}">${esc(o.word)}</span>`}).join('')||'<i>none (no LLM configured)</i>';
  const why=(data.rejected||[]).map(r=>`<div><b>${esc(r.word)}</b> (${esc((r.sources||[]).join(', '))}): ${esc(r.reason)}</div>`).join('')||'<i>nothing rejected</i>';
  $('symbody').innerHTML=`<div><b>Constraints enforced:</b> ${esc(cons)}</div>
    <div><b>LLM proposed</b> (green = survived, struck-out = rejected):<br>${llm}</div>
    <div style="margin-top:6px"><b>Rejected by rules:</b>${why}</div>`;
  $('sym').style.display='block';
  $('warn').innerHTML=(data.warnings||[]).map(w=>`<div class="warn">${esc(w)}</div>`).join('');
  const side=$('side');
  if(data.question){side.style.display='block';$('q').textContent=data.question.text;
    $('opts').innerHTML='';
    data.question.options.forEach(o=>{const b=document.createElement('button');b.className='opt';b.textContent=o;
      b.onclick=()=>run(o);$('opts').appendChild(b);});
  } else side.style.display='none';
}
async function run(option){
  const url=option?'/api/answer':'/api/find';
  const res=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({description:$('d').value,sentence:$('s').value,option,request_id:lastId})});
  show(await res.json());
}
$('go').onclick=()=>run(null);
</script></body></html>"""


DISPLAY_FRACTION = 0.6  # UI hides results scoring below this fraction of the top score


def serialise(result, request_id=None):
    return {
        "request_id": request_id,
        "results": [
            {"word": c.surface or c.word, "pos": c.sense.pos if c.sense else None,
             "score": c.score, "explanation": c.explanation, "filled": c.filled_sentence,
             "sources": sorted(c.sources)}
            for i, c in enumerate(result.ranked[:5])
            # hide weak tail results in the UI (the ranking itself is unchanged)
            if i < 1 or c.score >= DISPLAY_FRACTION * result.ranked[0].score
        ],
        "warnings": list(getattr(result, "warnings", []) or []),
        # What the symbolic layer did: constraints it enforced, the LLM's raw proposals,
        # and each candidate it rejected with the rule that rejected it.
        "constraints": {"pos": result.constraints.pos, "form": result.constraints.form,
                        "first_letters": result.constraints.first_letters,
                        "category": result.constraints.category},
        "llm_raw": [{"word": w, "confidence": conf} for w, conf in result.llm_raw],
        "rejected": [{"word": c.word, "reason": c.rejected_because, "sources": sorted(c.sources)}
                     for c in result.rejected[:15]],
        "question": ({"text": result.question.text, "options": list(result.question.options)}
                     if result.question else None),
    }


def create_app(finder=None, cache_size=256):
    app = Flask(__name__)
    holder = {"finder": finder}
    # Holds the exact Result from each /api/find so /api/answer can re-rank it
    # instead of re-running the (non-deterministic) pipeline. Oldest entries drop
    # once the cache is full so it can't grow without bound.
    results: "OrderedDict[str, object]" = OrderedDict()
    lock = threading.Lock()  # guards the results cache and the one-time finder build

    def remember(result):
        request_id = uuid.uuid4().hex
        with lock:
            results[request_id] = result
            while len(results) > cache_size:
                results.popitem(last=False)
        return request_id

    def get_finder():
        # Double-checked so concurrent first requests build WordNet and the index only once.
        if holder["finder"] is None:
            with lock:
                if holder["finder"] is None:
                    from wordfinder.factory import build_finder

                    f = build_finder()
                    f.index  # build the definition index now, not inside a user request
                    holder["finder"] = f
        return holder["finder"]

    app.get_finder = get_finder  # lets __main__ warm the finder before serving

    @app.get("/")
    def index():
        return PAGE

    @app.post("/api/find")
    def api_find():
        body = request.get_json(force=True)
        result = get_finder().find(body.get("description", ""), body.get("sentence") or None)
        return jsonify(serialise(result, remember(result)))

    @app.post("/api/answer")
    def api_answer():
        body = request.get_json(force=True)
        request_id = body.get("request_id")
        result = results.get(request_id) if request_id else None
        if result is None:
            # Unknown/expired id: fall back to a fresh run so the user still gets an answer.
            result = get_finder().find(body.get("description", ""), body.get("sentence") or None)
            request_id = remember(result)
        if result.question and body.get("option"):
            result = get_finder().answer(result, body["option"])
        return jsonify(serialise(result, request_id))

    return app


if __name__ == "__main__":
    app = create_app()
    print("Loading WordNet and building the index (one-time warm-up)...")
    app.get_finder()
    app.run(debug=False, port=5000, threaded=True)
