"""
environment_2/stock_market_2/server.py
---------------------------------------
Cloud Environment 2 - Stock Market 2 (NASDAQ) | Port 5003
Dashboard: http://localhost:5003

This node is completely independent. It holds only its own local
NASDAQ data and models. No version tracking. No cross-server state.
Only when the user clicks SEND & AGGREGATE does this node's
retrained model get pushed to ENV-1 for merging.

FIXES:
  1. HERE uses os.path.abspath() — paths never break regardless of CWD
  2. Added flask_cors CORS(app) — required for browser->ENV-1 calls
  3. /evaluate now returns precision + recall — orchestrator needs these
  4. Added try/except on data loads — clear error messages
  5. Added /log/clear endpoint
"""

import sys, os, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from flask import Flask, request, jsonify, send_file, render_template_string
from flask_cors import CORS          # ✅ FIX 2
import joblib

app  = Flask(__name__)
CORS(app)                            # ✅ FIX 2
PORT   = 5003
NODE   = "Stock Market 2"
TICKER = "NASDAQ"
HERE   = os.path.dirname(os.path.abspath(__file__))   # ✅ FIX 1
MDIR   = os.path.join(HERE, "models")
os.makedirs(MDIR, exist_ok=True)

activity_log = []

def log(msg, level="info"):
    activity_log.insert(0, {"ts": time.strftime("%H:%M:%S"), "msg": msg, "level": level})
    if len(activity_log) > 60: activity_log.pop()

def mpath(n): return os.path.join(MDIR, f"{n}.pkl")
def dpath(n): return os.path.join(HERE, f"{n}.pkl")   # ✅ FIX 1: uses abspath HERE

# ─────────────────────────────────────────────────────────────────────────────
DASHBOARD = r"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SM-2 - NASDAQ Node</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700;900&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#04100a;--panel:#071510;--border:#0c2e1a;
  --acc:#00ff9d;--acc2:#00cc6a;
  --blue:#00b4ff;--purple:#cc88ff;--red:#ff4466;--yellow:#ffd54f;
  --text:#b8d8c4;--muted:#3a6650;
  --mono:'Share Tech Mono',monospace;--head:'Rajdhani',sans-serif
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:var(--mono);font-size:13px;min-height:100vh}
body::before{content:'';position:fixed;inset:0;z-index:0;pointer-events:none;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.07) 2px,rgba(0,0,0,.07) 4px)}
.hdr{position:sticky;top:0;z-index:100;background:#020a05;
  border-bottom:1px solid var(--border);
  display:flex;align-items:center;gap:14px;padding:0 24px;height:54px}
.logo{font-family:var(--head);font-size:22px;font-weight:700;color:var(--acc);letter-spacing:3px}
.badge{font-size:10px;padding:2px 9px;border:1px solid var(--acc2);color:var(--acc);border-radius:2px;letter-spacing:1px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--acc);
  box-shadow:0 0 8px var(--acc);animation:blink 2s infinite;margin-left:auto}
.online{font-size:11px;color:var(--acc);letter-spacing:1px}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.35}}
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
.mn{flex:1;color:var(--acc);font-size:12px}
.tag-local{font-size:10px;padding:1px 6px;border-radius:10px;
  background:#003322;color:var(--acc);border:1px solid #005533}
.btn{padding:5px 12px;border:1px solid;border-radius:2px;font-family:var(--mono);
  font-size:11px;cursor:pointer;background:transparent;transition:all .15s}
.bb{border-color:var(--blue);color:var(--blue)}.bb:hover{background:#005588;color:#fff}
.bg{border-color:var(--acc2);color:var(--acc)}.bg:hover{background:var(--acc2);color:#000}
.by{border-color:#aa8800;color:var(--yellow)}.by:hover{background:#aa8800;color:#000}
.empty{color:var(--muted);font-size:12px;padding:20px 0;text-align:center}
.row{display:flex;gap:8px;margin-bottom:10px}
.inp{flex:1;background:#020a05;border:1px solid var(--border);color:var(--text);
  padding:7px 10px;font-family:var(--mono);font-size:12px;border-radius:2px;outline:none}
.inp:focus{border-color:var(--acc2)}
.mg{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.mi{background:#020a05;border:1px solid var(--border);border-radius:3px;padding:10px 12px}
.mk{font-size:10px;color:var(--muted);letter-spacing:1px;text-transform:uppercase}
.mv{font-family:var(--head);font-size:22px;font-weight:700;color:var(--yellow);margin-top:2px}
.ll{max-height:490px;overflow-y:auto}
.ll::-webkit-scrollbar{width:3px}.ll::-webkit-scrollbar-thumb{background:var(--border)}
.le{display:flex;gap:8px;padding:5px 0;border-bottom:1px solid #071510;font-size:11px}
.lt{color:var(--muted);min-width:56px}.lm{flex:1}
.le.info .lm{color:var(--text)}.le.success .lm{color:var(--acc)}
.le.warn .lm{color:var(--yellow)}.le.error .lm{color:var(--red)}.le.agg .lm{color:var(--purple)}
.divider{border:none;border-top:1px solid var(--border);margin:14px 0}
.section-label{font-size:10px;color:var(--muted);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px}
.slider-wrap{margin-bottom:14px}
.slider-row{display:flex;align-items:center;gap:12px;margin-bottom:6px}
.slider-val{font-family:var(--head);font-size:26px;font-weight:700;color:var(--acc);min-width:46px}
.slider-lbl{font-size:10px;color:var(--muted)}
input[type=range]{-webkit-appearance:none;flex:1;height:4px;background:var(--border);
  border-radius:2px;outline:none;cursor:pointer}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;
  border-radius:50%;background:var(--acc);box-shadow:0 0 6px var(--acc);cursor:pointer}
input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;
  background:var(--acc);border:none;cursor:pointer}
.slider-limits{display:flex;justify-content:space-between;font-size:10px;color:var(--muted)}
.agg-box{background:#0d0520;border:1px solid #4400aa;border-radius:4px;padding:14px;margin-bottom:10px}
.agg-title{font-family:var(--head);font-size:13px;color:var(--purple);
  font-weight:700;margin-bottom:8px;letter-spacing:1px}
.agg-desc{font-size:11px;color:var(--text);margin-bottom:12px;line-height:1.6}
.btn-agg{border:1px solid #8800cc;color:var(--purple);background:#0d0520;
  font-family:var(--head);font-size:13px;font-weight:700;letter-spacing:1.5px;
  padding:11px;width:100%;cursor:pointer;border-radius:3px;transition:all .2s;
  text-transform:uppercase}
.btn-agg:hover{background:#8800cc;color:#fff;box-shadow:0 0 18px #8800cc55}
.btn-agg:disabled{opacity:.35;cursor:not-allowed;box-shadow:none}
.agg-note{font-size:10px;color:var(--muted);margin-top:8px;line-height:1.5;text-align:center}
.result-box{background:#020a05;border:1px solid var(--border);
  border-radius:3px;padding:12px;margin-top:10px;font-size:12px;line-height:1.8}
</style></head><body>

<div class="hdr">
  <div class="logo">SM-2</div>
  <div class="badge">ENVIRONMENT 2 / SPACE-2</div>
  <div class="badge">NASDAQ NODE</div>
  <div class="dot"></div>
  <span class="online">ONLINE</span>
</div>

<div class="wrap">
  <div class="stats">
    <div class="sc">
      <div class="sl">Local Models</div>
      <div class="sv" id="sc0">-</div>
      <div class="ss">stored on this node</div>
    </div>
    <div class="sc">
      <div class="sl">Port</div>
      <div class="sv">5003</div>
      <div class="ss">Env-2 / Space-2</div>
    </div>
    <div class="sc">
      <div class="sl">Local Dataset</div>
      <div class="sv" style="font-size:20px;padding-top:5px">NASDAQ</div>
      <div class="ss">Set-3 — private data</div>
    </div>
    <div class="sc">
      <div class="sl">Train / Test</div>
      <div class="sv" style="font-size:18px;padding-top:5px">600 / 200</div>
      <div class="ss">stratified split</div>
    </div>
  </div>

  <!-- Local Models -->
  <div class="panel">
    <div class="ph">Local Models (NASDAQ)</div>
    <div class="pb">
      <div id="models-list"><div class="empty">Loading...</div></div>
      <hr class="divider">
      <div class="section-label">Local Data</div>
      <div style="font-size:11px;color:var(--muted);line-height:2.2">
        Training: <span style="color:var(--acc)">600 samples</span><br>
        Testing:  <span style="color:var(--acc)">200 samples</span><br>
        Down / Up: <span style="color:var(--yellow)">46% / 54%</span>
      </div>
    </div>
  </div>

  <!-- Actions -->
  <div class="panel">
    <div class="ph">Evaluate  /  Retrain  /  Aggregate</div>
    <div class="pb">

      <div class="section-label">Test Sample Count</div>
      <div class="slider-wrap">
        <div class="slider-row">
          <span class="slider-val" id="sval">200</span>
          <span class="slider-lbl">samples</span>
        </div>
        <input type="range" id="nslider" min="50" max="200" value="200"
               oninput="document.getElementById('sval').textContent=this.value">
        <div class="slider-limits"><span>min 50</span><span>max 200</span></div>
      </div>

      <div class="section-label">Evaluate on Local NASDAQ Data</div>
      <div class="row">
        <input class="inp" id="ename" placeholder="model name e.g. main_model"/>
        <button class="btn bg" onclick="doEval()">EVAL</button>
      </div>
      <div id="eval-out"></div>

      <hr class="divider">

      <div class="section-label">Retrain on Local NASDAQ Data</div>
      <div class="row">
        <input class="inp" id="rname" placeholder="model name to retrain"/>
        <button class="btn by" onclick="doRetrain()">RETRAIN</button>
      </div>
      <div id="retrain-out"></div>

      <hr class="divider">

      <div class="agg-box">
        <div class="agg-title">Send & Merge into Main Server</div>
        <div class="agg-desc">
          Pushes <strong>stock_market_2_v2</strong> to ENV-1
          (localhost:5001) and triggers FedAvg.
          ENV-1 merges it into the new global model version.
          <br><br>
          <span style="color:var(--muted)">
            This node's raw data stays here — only the trained
            weights are sent.
          </span>
        </div>
        <button class="btn-agg" id="agg-btn" onclick="doAggregate()" disabled>
          Send to Main Server &amp; Merge
        </button>
        <div class="agg-note">Retrain first to enable this button</div>
      </div>
      <div id="agg-out"></div>

    </div>
  </div>

  <!-- Log -->
  <div class="panel log-panel">
    <div class="ph">
      Activity Log
      <button class="btn" style="margin-left:auto;border-color:var(--muted);color:var(--muted);font-size:10px"
              onclick="fetch('/log/clear',{method:'POST'}).then(()=>refreshLog())">CLEAR</button>
    </div>
    <div class="pb">
      <div class="ll" id="log-list"><div class="empty">No activity yet</div></div>
    </div>
  </div>
</div>

<script>
const ENV1     = 'http://localhost:5001';
const MY_MODEL = 'stock_market_2_v2';
const N_TRAIN  = 600;

function ns(){ return parseInt(document.getElementById('nslider').value); }

async function refreshModels(){
  try{
    const d  = await fetch('/models').then(r=>r.json());
    document.getElementById('sc0').textContent = d.models.length;
    const el = document.getElementById('models-list');
    if(!d.models.length){
      el.innerHTML = '<div class="empty">No models yet.<br>Run orchestrator.py first.</div>';
      document.getElementById('agg-btn').disabled = true;
      return;
    }
    el.innerHTML = d.models.map(m => `
      <div class="model-row">
        <span class="mn">${m}.pkl</span>
        <span class="tag-local">LOCAL</span>
        <a href="/model/${m}" class="btn bb" style="text-decoration:none;margin-left:4px">DL</a>
      </div>`).join('');
    document.getElementById('agg-btn').disabled = !d.models.includes(MY_MODEL);
  }catch(e){ console.error('refreshModels:', e); }
}

async function refreshLog(){
  try{
    const d  = await fetch('/log').then(r=>r.json());
    const el = document.getElementById('log-list');
    if(!d.log.length){ el.innerHTML='<div class="empty">No activity yet</div>'; return; }
    el.innerHTML = d.log.map(e =>
      `<div class="le ${e.level}"><span class="lt">${e.ts}</span><span class="lm">${e.msg}</span></div>`
    ).join('');
  }catch(e){ console.error('refreshLog:', e); }
}

async function doEval(){
  const n  = document.getElementById('ename').value.trim();
  const el = document.getElementById('eval-out');
  if(!n){ el.innerHTML='<span style="color:var(--red);font-size:11px">Enter a model name</span>'; return; }
  el.innerHTML = `<span style="color:var(--muted);font-size:11px">Evaluating on ${ns()} NASDAQ samples...</span>`;
  try{
    const r = await fetch(`/model/${n}/evaluate`,{
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({n_samples: ns()})
    });
    const d = await r.json();
    if(d.error){ el.innerHTML=`<span style="color:var(--red);font-size:11px">${d.error}</span>`; return; }
    el.innerHTML = `<div class="mg">
      <div class="mi"><div class="mk">Accuracy</div><div class="mv">${d.accuracy}</div></div>
      <div class="mi"><div class="mk">F1 Score</div><div class="mv">${d.f1}</div></div>
      <div class="mi"><div class="mk">Precision</div><div class="mv">${d.precision}</div></div>
      <div class="mi"><div class="mk">Recall</div><div class="mv">${d.recall}</div></div>
    </div>
    <div style="font-size:10px;color:var(--muted);margin-top:6px">
      Tested on ${d.n_tested} local NASDAQ samples
    </div>`;
  }catch(e){ el.innerHTML=`<span style="color:var(--red);font-size:11px">Error: ${e}</span>`; }
  refreshLog(); refreshModels();
}

async function doRetrain(){
  const n  = document.getElementById('rname').value.trim();
  const el = document.getElementById('retrain-out');
  if(!n){ el.innerHTML='<span style="color:var(--red);font-size:11px">Enter a model name</span>'; return; }
  el.innerHTML = '<span style="color:var(--muted);font-size:11px">Retraining on local NASDAQ data...</span>';
  try{
    const r = await fetch(`/model/${n}/retrain`,{
      method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'
    });
    const d = await r.json();
    if(d.error){ el.innerHTML=`<span style="color:var(--red);font-size:11px">${d.error}</span>`; return; }
    el.innerHTML = `<div class="result-box">
      <span style="color:var(--acc)">Retrained on ${d.train_samples} NASDAQ samples</span><br>
      <span style="color:var(--muted)">Saved locally as: </span>
      <span style="color:var(--acc)">${d.new_model}.pkl</span>
    </div>`;
  }catch(e){ el.innerHTML=`<span style="color:var(--red);font-size:11px">Error: ${e}</span>`; }
  refreshLog(); refreshModels();
}

async function doAggregate(){
  const el  = document.getElementById('agg-out');
  const btn = document.getElementById('agg-btn');
  btn.disabled = true;
  btn.textContent = 'Sending weights to ENV-1...';
  el.innerHTML = '<span style="color:var(--muted);font-size:11px">Step 1/2: Uploading model weights to ENV-1...</span>';
  try{
    const modelResp = await fetch(`/model/${MY_MODEL}`);
    if(!modelResp.ok) throw new Error(MY_MODEL + ' not found. Retrain first.');
    const modelBuf = await modelResp.arrayBuffer();
    const putResp = await fetch(`${ENV1}/model/${MY_MODEL}`,{
      method:'PUT', body: modelBuf,
      headers:{'Content-Type':'application/octet-stream'}
    });
    if(!putResp.ok) throw new Error('ENV-1 unreachable. Is localhost:5001 running?');
    el.innerHTML = '<span style="color:var(--muted);font-size:11px">Step 2/2: Triggering FedAvg merge on ENV-1...</span>';
    btn.textContent = 'Merging...';
    const aggResp = await fetch(`${ENV1}/aggregate`,{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        nodes: [{model: MY_MODEL, n_samples: N_TRAIN}],
        n_main: 1000,
        source: 'Stock Market 2 (NASDAQ)'
      })
    });
    if(!aggResp.ok) throw new Error('FedAvg failed on ENV-1. Check ENV-1 server logs.');
    const d = await aggResp.json();
    el.innerHTML = `<div class="result-box">
      <span style="color:var(--purple);font-family:var(--head);font-size:16px;font-weight:700;">
        Merged into ENV-1
      </span><br><br>
      <span style="color:var(--muted)">ENV-1 is now on: </span>
      <span style="color:var(--acc);font-family:var(--head);font-size:20px;font-weight:700">
        MODEL ${d.new_version}
      </span><br>
      <span style="color:var(--muted)">Saved as: </span>
      <span style="color:var(--acc)">${d.global_model}.pkl</span><br>
      <span style="color:var(--muted)">Nodes merged: </span>
      <span style="color:var(--text)">${d.nodes.join(' + ')}</span><br>
      <span style="color:var(--muted)">Weights: </span>
      <span style="color:var(--text)">${d.weights.map(w=>(w*100).toFixed(1)+'%').join(' / ')}</span>
    </div>`;
  }catch(err){
    el.innerHTML = `<div class="result-box"><span style="color:var(--red)">${err.message}</span></div>`;
  }
  btn.textContent = 'Send to Main Server & Merge';
  refreshModels(); refreshLog();
}

setInterval(()=>{ refreshModels(); refreshLog(); }, 3000);
refreshModels(); refreshLog();
</script></body></html>"""

# ─────────────────────────────────────────────────────────────────────────────
# Flask routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard(): return render_template_string(DASHBOARD)

@app.route("/ping")
def ping():
    log("Health check", "info")
    return jsonify({"env": f"Environment-2 / {NODE}", "port": PORT, "status": "online"})

@app.route("/log")
def get_log(): return jsonify({"log": activity_log})

@app.route("/log/clear", methods=["POST"])
def clear_log():
    activity_log.clear()
    log("Log cleared", "info")
    return jsonify({"status": "ok"})

@app.route("/models")
def list_models():
    return jsonify({
        "models": [f[:-4] for f in os.listdir(MDIR) if f.endswith(".pkl")],
        "node": NODE
    })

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
    return jsonify({"status": "deployed", "model": n, "node": NODE})

@app.route("/model/<n>/evaluate", methods=["POST"])
def evaluate(n):
    p = mpath(n)
    if not os.path.exists(p):
        log(f"EVAL {n} -> not found", "error")
        return jsonify({"error": f"'{n}' not found"}), 404

    # ✅ FIX 4: clear error if data missing
    test_file = dpath("sm2_test")
    if not os.path.exists(test_file):
        return jsonify({"error": "sm2_test.pkl not found — run orchestrator step 1 first"}), 500

    body      = request.get_json(silent=True) or {}
    n_samples = body.get("n_samples")

    X_test, y_test = joblib.load(test_file)
    if n_samples and n_samples < len(y_test):
        X_test, y_test = X_test[:n_samples], y_test[:n_samples]

    model  = joblib.load(p)
    y_pred = model.predict(X_test)

    from sklearn.metrics import (accuracy_score, f1_score,
                                  precision_score, recall_score)
    res = {
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),  # ✅ FIX 3
        "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),      # ✅ FIX 3
        "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "n_tested":  len(y_test),
        "node":      NODE,
    }
    log(f"EVAL {n} ({len(y_test)} samp) -> acc={res['accuracy']}", "success")
    return jsonify(res)

@app.route("/model/<n>/retrain", methods=["POST"])
def retrain(n):
    p = mpath(n)
    if not os.path.exists(p):
        log(f"RETRAIN {n} -> not found", "error")
        return jsonify({"error": f"'{n}' not found"}), 404

    # ✅ FIX 4: clear error if data missing
    train_file = dpath("sm2_train")
    if not os.path.exists(train_file):
        return jsonify({"error": "sm2_train.pkl not found — run orchestrator step 1 first"}), 500

    model = joblib.load(p)
    X_train, y_train = joblib.load(train_file)
    log(f"RETRAIN {n} on {len(y_train)} local NASDAQ samples...", "warn")
    model.fit(X_train, y_train)

    # ✅ CRITICAL: must be exactly "stock_market_2_v2"
    # orchestrator step 7 calls GET /model/stock_market_2_v2
    nn = "stock_market_2_v2"
    joblib.dump(model, mpath(nn))
    log(f"RETRAIN done -> {nn}.pkl saved locally", "success")

    return jsonify({
        "status":        "retrained",
        "new_model":     nn,
        "train_samples": int(len(y_train)),
        "node":          NODE,
    })

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n  SM-2  {NODE} ({TICKER})  —  localhost:{PORT}")
    print(f"  Dashboard -> http://localhost:{PORT}/\n")
    log("Server started", "success")
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)