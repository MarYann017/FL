"""
environment_1/server.py
-----------------------
Cloud Environment 1 - Main Model Host | Port 5001
Dashboard: http://localhost:5001

Version tracker: each aggregation increments the global model version.
  Model 1 = main_model (base, trained on S&P 500)
  Model 2 = after first sub-server aggregation
  Model 3 = after second sub-server aggregation
  ...and so on
"""

import sys, os, time, copy, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, request, jsonify, send_file, render_template_string
try:
    from flask_cors import CORS
    HAS_CORS = True
except ImportError:
    HAS_CORS = False
import joblib, numpy as np

app  = Flask(__name__)
if HAS_CORS:
    CORS(app)   # allow sub-server browsers to call this API
PORT = 5001
HERE = os.path.dirname(__file__)
MDIR = os.path.join(HERE, "models")
os.makedirs(MDIR, exist_ok=True)

# ── Version state ─────────────────────────────────────────────────────────────
# Persisted to version.json so it survives server restarts
VERSION_FILE = os.path.join(HERE, "version.json")

def load_version():
    if os.path.exists(VERSION_FILE):
        try:
            with open(VERSION_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {"version": 1, "history": []}

def save_version(state):
    with open(VERSION_FILE, "w") as f:
        json.dump(state, f, indent=2)

ver_state = load_version()

activity_log = []

@app.after_request
def add_cors(response):
    """Manually add CORS headers so sub-server browsers can call this API."""
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

@app.route("/aggregate", methods=["OPTIONS"])
@app.route("/model/<n>", methods=["OPTIONS"])
@app.route("/models", methods=["OPTIONS"])
@app.route("/version", methods=["OPTIONS"])
def handle_options(n=None):
    """Handle CORS preflight requests from the browser."""
    from flask import Response
    r = Response()
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, OPTIONS"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return r, 200

def log(msg, level="info"):
    activity_log.insert(0, {"ts": time.strftime("%H:%M:%S"), "msg": msg, "level": level})
    if len(activity_log) > 60: activity_log.pop()

def mpath(n): return os.path.join(MDIR, f"{n}.pkl")

# ─────────────────────────────────────────────────────────────────────────────
DASHBOARD = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ENV-1 - Main Model Server</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600;700;900&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#060d14;--panel:#0b1520;--border:#0e2a42;
  --acc:#00b4ff;--acc2:#0077cc;
  --green:#00ff9d;--red:#ff4466;--yellow:#ffd54f;--purple:#cc88ff;
  --text:#c8dae8;--muted:#4a6a85;
  --mono:'Share Tech Mono',monospace;--head:'Rajdhani',sans-serif
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--mono);font-size:13px;min-height:100vh}
body::before{content:'';position:fixed;inset:0;z-index:0;pointer-events:none;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.07) 2px,rgba(0,0,0,.07) 4px)}

/* ── Header ── */
.hdr{position:sticky;top:0;z-index:100;background:#04090f;
  border-bottom:1px solid var(--border);
  display:flex;align-items:center;gap:14px;padding:0 24px;height:54px}
.logo{font-family:var(--head);font-size:22px;font-weight:700;color:var(--acc);letter-spacing:3px}
.badge{font-size:10px;padding:2px 9px;border:1px solid var(--acc2);color:var(--acc);border-radius:2px;letter-spacing:1px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--green);
  box-shadow:0 0 8px var(--green);animation:blink 2s infinite;margin-left:auto}
.online{font-size:11px;color:var(--green);letter-spacing:1px}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.35}}

/* ── Version banner ── */
.ver-banner{
  position:relative;z-index:1;
  background:linear-gradient(135deg,#04090f 0%,#0a1830 50%,#04090f 100%);
  border-bottom:1px solid var(--border);
  display:flex;align-items:center;justify-content:center;gap:32px;
  padding:18px 24px;overflow:hidden;
}
.ver-banner::before{
  content:'';position:absolute;inset:0;
  background:radial-gradient(ellipse at 50% 50%,rgba(0,180,255,.06) 0%,transparent 70%);
}
.ver-block{text-align:center;position:relative}
.ver-label{font-size:10px;color:var(--muted);letter-spacing:2px;text-transform:uppercase;margin-bottom:4px}
.ver-num{
  font-family:var(--head);font-weight:900;font-size:72px;line-height:1;
  color:transparent;
  background:linear-gradient(180deg,#fff 0%,var(--acc) 60%,var(--acc2) 100%);
  -webkit-background-clip:text;background-clip:text;
  text-shadow:none;letter-spacing:-2px;
  transition:all .5s cubic-bezier(.4,0,.2,1);
}
.ver-num.updated{animation:verPop .6s ease-out}
@keyframes verPop{
  0%{transform:scale(1.25);filter:brightness(2)}
  100%{transform:scale(1);filter:brightness(1)}
}
.ver-name{font-family:var(--head);font-size:18px;font-weight:600;color:var(--acc);letter-spacing:2px;margin-top:2px}
.ver-sub{font-size:10px;color:var(--muted);margin-top:4px}
.ver-divider{width:1px;height:80px;background:var(--border)}
.ver-hist{text-align:left;max-width:360px}
.ver-hist-title{font-size:10px;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px}
.vh-row{display:flex;align-items:center;gap:10px;padding:4px 0;font-size:11px;border-bottom:1px solid var(--border)}
.vh-row:last-child{border-bottom:none}
.vh-v{font-family:var(--head);font-size:13px;font-weight:700;color:var(--acc);min-width:24px}
.vh-name{color:var(--green);flex:1}
.vh-ts{color:var(--muted);font-size:10px}
.vh-src{font-size:10px;padding:1px 6px;border-radius:2px;background:#0e2a42;color:var(--acc)}
.hist-empty{color:var(--muted);font-size:11px;font-style:italic}

/* ── Layout ── */
.wrap{position:relative;z-index:1;display:grid;
  grid-template-columns:1fr 1fr 360px;gap:14px;padding:18px 24px}
.stats{grid-column:1/-1;display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.sc{background:var(--panel);border:1px solid var(--border);border-radius:4px;
  padding:14px 18px;position:relative;overflow:hidden}
.sc::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,var(--acc),var(--acc2))}
.sl{font-size:10px;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:5px}
.sv{font-family:var(--head);font-size:28px;font-weight:700;color:var(--acc);line-height:1}
.ss{font-size:10px;color:var(--muted);margin-top:4px}

.panel{background:var(--panel);border:1px solid var(--border);border-radius:4px;overflow:hidden}
.ph{display:flex;align-items:center;gap:9px;padding:10px 16px;
  border-bottom:1px solid var(--border);font-family:var(--head);
  font-size:14px;font-weight:600;letter-spacing:1px;color:var(--acc)}
.pb{padding:14px 16px}
.log-panel{grid-row:2/4}

.model-row{display:flex;align-items:center;gap:8px;padding:9px 0;border-bottom:1px solid var(--border)}
.model-row:last-child{border-bottom:none}
.mn{flex:1;color:var(--green);font-size:12px}
.mv-tag{font-size:10px;padding:1px 6px;border-radius:10px;background:#003322;color:var(--green);border:1px solid #00664d}

.btn{padding:5px 12px;border:1px solid;border-radius:2px;font-family:var(--mono);
  font-size:11px;cursor:pointer;background:transparent;transition:all .15s;letter-spacing:.5px}
.bb{border-color:var(--acc2);color:var(--acc)}.bb:hover{background:var(--acc2);color:#fff}
.bg{border-color:#00996b;color:var(--green)}.bg:hover{background:#00996b;color:#000}

.empty{color:var(--muted);font-size:12px;padding:20px 0;text-align:center}
.row{display:flex;gap:8px;margin-bottom:10px}
.inp{flex:1;background:#040b11;border:1px solid var(--border);color:var(--text);
  padding:7px 10px;font-family:var(--mono);font-size:12px;border-radius:2px;outline:none}
.inp:focus{border-color:var(--acc2)}
.mg{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.mi{background:#040b11;border:1px solid var(--border);border-radius:3px;padding:10px 12px}
.mk{font-size:10px;color:var(--muted);letter-spacing:1px;text-transform:uppercase}
.mv2{font-family:var(--head);font-size:22px;font-weight:700;color:var(--yellow);margin-top:2px}

.ll{max-height:460px;overflow-y:auto}
.ll::-webkit-scrollbar{width:3px}.ll::-webkit-scrollbar-thumb{background:var(--border)}
.le{display:flex;gap:8px;padding:5px 0;border-bottom:1px solid #0a1520;font-size:11px}
.lt{color:var(--muted);min-width:56px}.lm{flex:1}
.le.info .lm{color:var(--text)}.le.success .lm{color:var(--green)}
.le.warn .lm{color:var(--yellow)}.le.error .lm{color:var(--red)}.le.agg .lm{color:var(--purple)}

.tag{margin-left:auto;font-size:11px;color:var(--muted)}
.divider{border:none;border-top:1px solid var(--border);margin:14px 0}
.section-label{font-size:10px;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px}

/* Node status */
.node-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:14px}
.node-card{background:#040b11;border:1px solid var(--border);border-radius:3px;padding:10px;text-align:center}
.node-card-name{font-size:10px;color:var(--muted);letter-spacing:1px;margin-bottom:6px}
.node-dot{width:10px;height:10px;border-radius:50%;margin:0 auto 4px;transition:all .3s}
.nd-ready{background:var(--green);box-shadow:0 0 8px var(--green)}
.nd-wait{background:var(--yellow);box-shadow:0 0 6px var(--yellow)}
.nd-none{background:#333}
.node-card-status{font-size:10px;font-family:var(--head);font-weight:600;letter-spacing:.5px}

/* Glow flash on new version */
@keyframes glowFlash{
  0%{box-shadow:0 0 0px var(--acc)}
  50%{box-shadow:0 0 40px var(--acc),0 0 80px var(--acc2)}
  100%{box-shadow:0 0 0px var(--acc)}
}
.ver-banner.flash{animation:glowFlash .8s ease-out}
</style></head><body>

<div class="hdr">
  <div class="logo">FL-SYS</div>
  <div class="badge">ENVIRONMENT 1</div>
  <div class="badge">MAIN MODEL HOST</div>
  <span class="tag">localhost:5001</span>
  <div class="dot"></div><span class="online">ONLINE</span>
</div>

<!-- ── Version Banner ── -->
<div class="ver-banner" id="ver-banner">
  <div class="ver-block">
    <div class="ver-label">Current Global Model</div>
    <div class="ver-num" id="ver-num">1</div>
    <div class="ver-name" id="ver-name">MODEL 1</div>
    <div class="ver-sub" id="ver-sub">Base model - S&P 500</div>
  </div>
  <div class="ver-divider"></div>
  <div class="ver-hist">
    <div class="ver-hist-title">Aggregation History</div>
    <div id="ver-hist-list"><div class="hist-empty">No aggregations yet</div></div>
  </div>
</div>

<div class="wrap">
  <div class="stats">
    <div class="sc"><div class="sl">Models Stored</div><div class="sv" id="sc0">-</div><div class="ss">in /models</div></div>
    <div class="sc"><div class="sl">Current Version</div><div class="sv" id="sc-ver">1</div><div class="ss">global model</div></div>
    <div class="sc"><div class="sl">Dataset</div><div class="sv" style="font-size:18px;padding-top:5px">S&amp;P 500</div><div class="ss">1,334 samples</div></div>
    <div class="sc"><div class="sl">Role</div><div class="sv" style="font-size:16px;padding-top:7px">COORDINATOR</div><div class="ss">FedAvg aggregator</div></div>
  </div>

  <!-- Models -->
  <div class="panel">
    <div class="ph">Stored Models</div>
    <div class="pb">
      <div id="models-list"><div class="empty">Loading...</div></div>
      <hr class="divider">
      <div class="section-label">Upload Model</div>
      <div class="row">
        <input class="inp" id="uname" placeholder="model name"/>
        <input class="inp" id="ufile" type="file" accept=".pkl" style="width:120px"/>
      </div>
      <button class="btn bb" onclick="uploadModel()" style="width:100%;padding:8px">UPLOAD .PKL</button>
    </div>
  </div>

  <!-- Node status + eval -->
  <div class="panel">
    <div class="ph">Node Status &amp; Evaluate</div>
    <div class="pb">
      <div class="section-label">Sub-Server Nodes</div>
      <div class="node-grid">
        <div class="node-card">
          <div class="node-card-name">MAIN MODEL</div>
          <div class="node-dot" id="nd-main"></div>
          <div class="node-card-status" id="ns-main">-</div>
        </div>
        <div class="node-card">
          <div class="node-card-name">SM-1 (DJI)</div>
          <div class="node-dot" id="nd-sm1"></div>
          <div class="node-card-status" id="ns-sm1">-</div>
        </div>
        <div class="node-card">
          <div class="node-card-name">SM-2 (NASDAQ)</div>
          <div class="node-dot" id="nd-sm2"></div>
          <div class="node-card-status" id="ns-sm2">-</div>
        </div>
      </div>
      <div style="font-size:10px;color:var(--muted);margin-bottom:14px;line-height:1.6">
        Sub-servers retrain locally, then click<br>
        "SEND &amp; AGGREGATE" to push here and merge.
      </div>
      <hr class="divider">
      <div class="section-label">Quick Evaluate (Set-1 test data)</div>
      <div class="row">
        <input class="inp" id="ename" placeholder="model name"/>
        <input class="inp" id="esamp" placeholder="n samples" style="width:90px"/>
        <button class="btn bg" onclick="quickEval()">RUN</button>
      </div>
      <div id="eval-out"></div>
    </div>
  </div>

  <!-- Log -->
  <div class="panel log-panel">
    <div class="ph">Activity Log</div>
    <div class="pb"><div class="ll" id="log-list"><div class="empty">No activity yet</div></div></div>
  </div>
</div>

<script>
let lastVersion = 0;

function setNodeStatus(dotId, statusId, status, label){
  const dot = document.getElementById(dotId);
  const lbl = document.getElementById(statusId);
  dot.className = 'node-dot ' + {'READY':'nd-ready','WAITING':'nd-wait'}[status] || 'nd-none';
  lbl.textContent = label;
  lbl.style.color = {'READY':'var(--green)','WAITING':'var(--yellow)'}[status] || 'var(--muted)';
}

async function refreshModels(){
  const d = await fetch('/models').then(r=>r.json());
  document.getElementById('sc0').textContent = d.models.length;

  const el = document.getElementById('models-list');
  if(!d.models.length){el.innerHTML='<div class="empty">No models stored yet</div>';return;}

  el.innerHTML = d.models.map(m => {
    const isLatest = (m === d.latest);
    return `<div class="model-row">
      <span class="mn">${m}.pkl</span>
      ${isLatest ? '<span class="mv-tag">LATEST</span>' : ''}
      <a href="/model/${m}" class="btn bb" style="text-decoration:none">DL</a>
    </div>`;
  }).join('');

  setNodeStatus('nd-main','ns-main', d.models.includes('main_model')?'READY':'WAITING',
                d.models.includes('main_model')?'READY':'NO MODEL');
  setNodeStatus('nd-sm1','ns-sm1', d.models.some(m=>m.includes('stock_market_1'))?'READY':'WAITING',
                d.models.some(m=>m.includes('stock_market_1'))?'RECEIVED':'WAITING');
  setNodeStatus('nd-sm2','ns-sm2', d.models.some(m=>m.includes('stock_market_2'))?'READY':'WAITING',
                d.models.some(m=>m.includes('stock_market_2'))?'RECEIVED':'WAITING');
}

async function refreshVersion(){
  const d = await fetch('/version').then(r=>r.json());
  const v = d.version;

  document.getElementById('sc-ver').textContent = v;

  if(v !== lastVersion){
    const numEl  = document.getElementById('ver-num');
    const nameEl = document.getElementById('ver-name');
    const subEl  = document.getElementById('ver-sub');
    const banner = document.getElementById('ver-banner');

    numEl.textContent  = v;
    nameEl.textContent = 'MODEL ' + v;
    subEl.textContent  = d.history.length > 0
      ? 'Last merged: ' + (d.history[d.history.length-1].source || 'aggregation')
      : 'Base model - S&P 500';

    if(lastVersion > 0){
      numEl.classList.remove('updated');
      void numEl.offsetWidth;
      numEl.classList.add('updated');
      banner.classList.remove('flash');
      void banner.offsetWidth;
      banner.classList.add('flash');
    }
    lastVersion = v;
  }

  // Aggregation history
  const histEl = document.getElementById('ver-hist-list');
  if(!d.history || !d.history.length){
    histEl.innerHTML='<div class="hist-empty">No aggregations yet</div>';
  } else {
    histEl.innerHTML = d.history.slice().reverse().map(h =>
      `<div class="vh-row">
        <span class="vh-v">v${h.version}</span>
        <span class="vh-name">${h.model_name}</span>
        <span class="vh-src">${h.source}</span>
        <span class="vh-ts">${h.ts}</span>
      </div>`
    ).join('');
  }
}

async function refreshLog(){
  const d = await fetch('/log').then(r=>r.json());
  const el = document.getElementById('log-list');
  if(!d.log.length){el.innerHTML='<div class="empty">No activity yet</div>';return;}
  el.innerHTML = d.log.map(e =>
    `<div class="le ${e.level}"><span class="lt">${e.ts}</span><span class="lm">${e.msg}</span></div>`
  ).join('');
}

async function uploadModel(){
  const n = document.getElementById('uname').value.trim();
  const f = document.getElementById('ufile').files[0];
  if(!n||!f){alert('Provide both model name and .pkl file');return;}
  const buf = await f.arrayBuffer();
  const r = await fetch(`/model/${n}`,{method:'PUT',body:buf,headers:{'Content-Type':'application/octet-stream'}});
  const d = await r.json();
  alert(d.status==='stored' ? 'Uploaded: '+n+' ('+d.bytes+' bytes)' : JSON.stringify(d));
  refreshModels(); refreshLog();
}

async function quickEval(){
  const n  = document.getElementById('ename').value.trim();
  const ns = parseInt(document.getElementById('esamp').value)||null;
  const el = document.getElementById('eval-out');
  el.innerHTML='<span style="color:var(--muted);font-size:11px">Running...</span>';
  try{
    const r = await fetch(`/model/${n}/eval_local`,{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify({n_samples:ns})});
    const d = await r.json();
    if(d.error){el.innerHTML=`<span style="color:var(--red);font-size:11px">${d.error}</span>`;return;}
    el.innerHTML=`<div class="mg">
      <div class="mi"><div class="mk">Accuracy</div><div class="mv2">${d.accuracy}</div></div>
      <div class="mi"><div class="mk">F1</div><div class="mv2">${d.f1}</div></div>
      <div class="mi"><div class="mk">Precision</div><div class="mv2">${d.precision}</div></div>
      <div class="mi"><div class="mk">Recall</div><div class="mv2">${d.recall}</div></div>
    </div>`;
  }catch(e){el.innerHTML=`<span style="color:var(--red);font-size:11px">Error: ${e}</span>`;}
  refreshLog();
}

function tick(){refreshModels();refreshVersion();refreshLog();}
setInterval(tick, 2500);
tick();
</script></body></html>"""

# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def dashboard(): return render_template_string(DASHBOARD)

@app.route("/ping")
def ping():
    log("Health check", "info")
    return jsonify({"env": "Environment-1", "port": PORT, "status": "online"})

@app.route("/log")
def get_log(): return jsonify({"log": activity_log})

@app.route("/version")
def get_version():
    return jsonify(ver_state)

@app.route("/models")
def list_models():
    files   = [f[:-4] for f in os.listdir(MDIR) if f.endswith(".pkl")]
    latest  = f"main_model_v{ver_state['version']}" if ver_state["version"] > 1 else "main_model"
    if latest not in files and "main_model" in files:
        latest = "main_model"
    return jsonify({"models": files, "latest": latest})

@app.route("/model/<n>", methods=["GET"])
def get_model(n):
    p = mpath(n)
    if not os.path.exists(p):
        log(f"GET {n} -> not found", "error")
        return jsonify({"error": "not found"}), 404
    log(f"GET {n} -> downloaded", "success")
    return send_file(p, mimetype="application/octet-stream",
                     as_attachment=True, download_name=f"{n}.pkl")

@app.route("/model/<n>", methods=["PUT"])
def put_model(n):
    data = request.data
    if not data:
        log(f"PUT {n} -> no data", "error")
        return jsonify({"error": "no data"}), 400
    with open(mpath(n), "wb") as f: f.write(data)
    log(f"PUT {n} -> stored ({len(data):,} B)", "success")
    return jsonify({"status": "stored", "model": n, "bytes": len(data)})

@app.route("/model/<n>/predict", methods=["POST"])
def predict(n):
    p = mpath(n)
    if not os.path.exists(p): return jsonify({"error": "not found"}), 404
    model = joblib.load(p)
    X = np.array(request.json["X"])
    log(f"PREDICT {n} -> {len(X)} rows", "info")
    return jsonify({"predictions": model.predict(X).tolist(),
                    "probabilities": model.predict_proba(X)[:, 1].tolist()})

@app.route("/model/<n>/eval_local", methods=["POST"])
def eval_local(n):
    p = mpath(n)
    if not os.path.exists(p): return jsonify({"error": f"'{n}' not found"})
    test_path = os.path.join(HERE, "set1_test.pkl")
    if not os.path.exists(test_path): return jsonify({"error": "Run orchestrator.py first"})
    model = joblib.load(p)
    X_te, y_te = joblib.load(test_path)
    ns = (request.json or {}).get("n_samples")
    if ns: X_te, y_te = X_te[:ns], y_te[:ns]
    y_pred = model.predict(X_te)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    res = {
        "accuracy":  round(float(accuracy_score(y_te, y_pred)), 4),
        "precision": round(float(precision_score(y_te, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_te, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_te, y_pred, zero_division=0)), 4),
        "n_tested":  len(y_te)
    }
    log(f"EVAL {n} ({len(y_te)} samp) -> acc={res['accuracy']}", "success")
    return jsonify(res)

@app.route("/aggregate", methods=["POST"])
def aggregate():
    """
    Called by sub-servers after uploading their retrained model.
    Merges incoming node models with the current best model using FedAvg.
    Increments the global version counter each time.

    Payload: {"nodes": [{"model": "stock_market_1_v2", "n_samples": 600}], "n_main": 1000}
    """
    global ver_state

    payload = request.json or {}
    nodes   = payload.get("nodes", [])
    source  = payload.get("source", "unknown")

    # Use current best model as the base
    current_ver  = ver_state["version"]
    if current_ver == 1:
        base_name = "main_model"
    else:
        base_name = f"main_model_v{current_ver}"
        if not os.path.exists(mpath(base_name)):
            base_name = "main_model"

    base_path = mpath(base_name)
    if not os.path.exists(base_path):
        log("AGGREGATE -> base model missing", "error")
        return jsonify({"error": f"Base model '{base_name}' not found — run orchestrator.py first"}), 400

    models_and_sizes = []
    summary = []

    base_model = joblib.load(base_path)
    n_main = payload.get("n_main", 1000)
    models_and_sizes.append((base_model, n_main))
    summary.append(f"Base (n={n_main})")

    for node in nodes:
        model_name = node.get("model")
        n_samples  = node.get("n_samples", 600)
        p = mpath(model_name)
        if not os.path.exists(p):
            log(f"AGGREGATE -> {model_name} not found", "warn")
            continue
        models_and_sizes.append((joblib.load(p), n_samples))
        summary.append(f"{model_name} (n={n_samples})")
        source = model_name   # track which node triggered this

    if len(models_and_sizes) < 2:
        return jsonify({"error": "Need at least 2 models to aggregate"}), 400

    # FedAvg
    total  = sum(n for _, n in models_and_sizes)
    gmodel = copy.deepcopy(models_and_sizes[0][0])
    agg_c  = [np.zeros_like(c) for c in gmodel.coefs_]
    agg_i  = [np.zeros_like(i) for i in gmodel.intercepts_]
    weights = []

    for model, n in models_and_sizes:
        w = n / total
        weights.append(round(w, 4))
        for l in range(len(agg_c)):
            agg_c[l] += w * model.coefs_[l]
            agg_i[l] += w * model.intercepts_[l]

    for l in range(len(agg_c)):
        gmodel.coefs_[l]      = agg_c[l]
        gmodel.intercepts_[l] = agg_i[l]

    # Increment version
    new_ver    = current_ver + 1
    new_name   = f"main_model_v{new_ver}"
    joblib.dump(gmodel, mpath(new_name))

    # Also keep a copy as "main_model_latest" so the orchestrator still works
    joblib.dump(gmodel, mpath("main_model_latest"))

    # Update state
    ver_state["version"] = new_ver
    ver_state["history"].append({
        "version":    new_ver,
        "model_name": new_name,
        "source":     source,
        "nodes":      summary,
        "weights":    weights,
        "ts":         time.strftime("%H:%M:%S"),
    })
    save_version(ver_state)

    msg = f"FedAvg -> v{new_ver} ({new_name}) from {source}"
    log(msg, "agg")

    return jsonify({
        "status":        "aggregated",
        "previous_version": current_ver,
        "new_version":   new_ver,
        "global_model":  new_name,
        "nodes":         summary,
        "weights":       weights,
        "total_samples": total,
    })

@app.route("/version/reset", methods=["POST"])
def reset_version():
    """Reset version counter (useful for fresh demo runs)."""
    global ver_state
    ver_state = {"version": 1, "history": []}
    save_version(ver_state)
    log("Version counter reset to 1", "warn")
    return jsonify({"status": "reset", "version": 1})

if __name__ == "__main__":
    print(f"\n  ENV-1  Main Model Server")
    print(f"  Dashboard -> http://localhost:{PORT}/\n")
    log("Server started", "success")
    log(f"Current model version: {ver_state['version']}", "info")
    app.run(port=PORT, debug=False, use_reloader=False)
