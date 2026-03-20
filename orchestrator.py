"""
orchestrator.py
===============
Federated Learning — Stock Market Prediction
Run this file to execute the complete 9-step FL workflow.

  python orchestrator.py

Three Flask servers are started automatically and torn down
at the end. All cross-environment transfers use real HTTP
requests to simulate multi-cloud API communication.

Steps
  1  Dataset splitting   (S&P -> Set-1, DJI -> Set-2, NASDAQ -> Set-3)
  2  Train main model    (Environment 1, S&P 500)
  3  Start servers       (ports 5001 / 5002 / 5003)
  4  Deploy main model   (-> SM-1 and SM-2 via PUT /model/...)
  5  SM-1 evaluation & retraining  (DJI)
  6  SM-2 evaluation & retraining  (NASDAQ)
  7  Retrieve models     (GET /model/... from SM-1 and SM-2)
  8  FedAvg aggregation  (-> main_model_v2)
  9  Deploy v2 & evaluate on both markets
"""

import sys, os, time, json, subprocess

# -- Resolve project root so imports always work regardless of CWD ------------
ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

import requests
import joblib
import numpy as np

from shared.data_utils  import load_and_prepare, stratified_split, class_dist
from shared.model_utils import build_model, train_model, evaluate_model, save_model, load_model
from shared.aggregation import federated_average

# -- Paths --------------------------------------------------------------------
DATA_DIR = os.path.join(ROOT, "data")
ENV1_DIR = os.path.join(ROOT, "environment_1")
SM1_DIR  = os.path.join(ROOT, "environment_2", "stock_market_1")
SM2_DIR  = os.path.join(ROOT, "environment_2", "stock_market_2")
RES_DIR  = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

# -- Server URLs ---------------------------------------------------------------
ENV1_URL = "http://localhost:5001"
SM1_URL  = "http://localhost:5002"
SM2_URL  = "http://localhost:5003"

RESULTS = {}   # collects all metrics


# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------

def banner(step, title):
    bar = "=" * 62
    print(f"\n{bar}")
    print(f"  {step}  {title}")
    print(f"{bar}")


def api_put(url, name, local_path):
    """Upload model bytes via HTTP PUT."""
    with open(local_path, "rb") as f:
        data = f.read()
    r = requests.put(f"{url}/model/{name}", data=data,
                     headers={"Content-Type": "application/octet-stream"},
                     timeout=30)
    r.raise_for_status()
    return r.json()


def api_get(url, name, save_path):
    """Download model bytes via HTTP GET, save and return loaded model."""
    r = requests.get(f"{url}/model/{name}", timeout=30)
    r.raise_for_status()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        f.write(r.content)
    return load_model(save_path)


def api_evaluate(url, name, n_samples=None):
    """Ask server to evaluate one of its models."""
    r = requests.post(f"{url}/model/{name}/evaluate",
                      json={"n_samples": n_samples}, timeout=30)
    r.raise_for_status()
    return r.json()


def api_retrain(url, name):
    """Ask server to retrain a model on its local data."""
    r = requests.post(f"{url}/model/{name}/retrain", json={}, timeout=60)
    r.raise_for_status()
    return r.json()


def wait_for_server(url, retries=60, delay=1.0):
    """Wait up to 60s — Windows Flask startup is slower than Linux."""
    for attempt in range(retries):
        try:
            requests.get(f"{url}/ping", timeout=2)
            return
        except Exception:
            if attempt > 0 and attempt % 5 == 0:
                print(f"    still waiting for {url} ... ({attempt}s)")
            time.sleep(delay)
    raise RuntimeError(
        f"\n  Server at {url} did not start in time.\n"
        f"  Make sure ports 5001/5002/5003 are free.\n"
        f"  Windows tip: run  netstat -ano | findstr :5001  to check."
    )


def start_server(script_path):
    """Start Flask server subprocess. Suppresses extra windows on Windows."""
    import os as _os
    env = _os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"   # force UTF-8 output on Windows
    env["PYTHONUNBUFFERED"] = "1"       # see output immediately
    kwargs = dict(
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        cwd=ROOT,
        env=env,
    )
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.Popen([sys.executable, script_path], **kwargs)


# -----------------------------------------------------------------------------
# Step 1 — Data Splitting
# -----------------------------------------------------------------------------

def step1_split():
    banner("STEP 1", "Dataset Splitting")

    # -- Set-1: S&P 500 — Main Model ------------------------------------------
    print("\n  [Set-1]  S&P 500  ->  Main Model")
    X_sp, y_sp, scaler, _ = load_and_prepare(
        os.path.join(DATA_DIR, "Processed_SP.csv"), fit_scaler=True
    )
    joblib.dump(scaler, os.path.join(ENV1_DIR, "scaler.pkl"))

    X1_tr, X1_te, y1_tr, y1_te = stratified_split(X_sp, y_sp, 1000, 334)
    joblib.dump((X1_tr, y1_tr), os.path.join(ENV1_DIR, "set1_train.pkl"))
    joblib.dump((X1_te, y1_te), os.path.join(ENV1_DIR, "set1_test.pkl"))
    print(f"  Train: {len(y1_tr)}  Test: {len(y1_te)}")
    class_dist(y1_tr, "Train"); class_dist(y1_te, "Test ")

    # -- Set-2: DJI — Stock Market 1 ------------------------------------------
    print("\n  [Set-2]  DJI  ->  Stock Market 1")
    X_dji, y_dji, _, _ = load_and_prepare(
        os.path.join(DATA_DIR, "Processed_DJI.csv"), scaler=scaler, fit_scaler=False
    )
    X2_tr, X2_te, y2_tr, y2_te = stratified_split(X_dji, y_dji, 600, 200)
    joblib.dump((X2_tr, y2_tr), os.path.join(SM1_DIR, "sm1_train.pkl"))
    joblib.dump((X2_te, y2_te), os.path.join(SM1_DIR, "sm1_test.pkl"))
    print(f"  Train: {len(y2_tr)}  Test: {len(y2_te)}")
    class_dist(y2_tr, "Train"); class_dist(y2_te, "Test ")

    # -- Set-3: NASDAQ — Stock Market 2 ---------------------------------------
    print("\n  [Set-3]  NASDAQ  ->  Stock Market 2")
    X_nas, y_nas, _, _ = load_and_prepare(
        os.path.join(DATA_DIR, "Processed_NASDAQ.csv"), scaler=scaler, fit_scaler=False
    )
    X3_tr, X3_te, y3_tr, y3_te = stratified_split(X_nas, y_nas, 600, 200)
    joblib.dump((X3_tr, y3_tr), os.path.join(SM2_DIR, "sm2_train.pkl"))
    joblib.dump((X3_te, y3_te), os.path.join(SM2_DIR, "sm2_test.pkl"))
    print(f"  Train: {len(y3_tr)}  Test: {len(y3_te)}")
    class_dist(y3_tr, "Train"); class_dist(y3_te, "Test ")

    print("\n  ┌------------------┬----------┬---------┬--------┐")
    print(  "  | Dataset          | Training | Testing | Total  |")
    print(  "  ├------------------┼----------┼---------┼--------┤")
    print(f"  | S&P 500 (Set-1)  | {len(y1_tr):<8} | {len(y1_te):<7} | {len(y1_tr)+len(y1_te):<6} |")
    print(f"  | DJI     (Set-2)  | {len(y2_tr):<8} | {len(y2_te):<7} | {len(y2_tr)+len(y2_te):<6} |")
    print(f"  | NASDAQ  (Set-3)  | {len(y3_tr):<8} | {len(y3_te):<7} | {len(y3_tr)+len(y3_te):<6} |")
    print(  "  └------------------┴----------┴---------┴--------┘")


# -----------------------------------------------------------------------------
# Step 2 — Train Main Model
# -----------------------------------------------------------------------------

def step2_train():
    banner("STEP 2", "Train Main Model  (Environment 1  —  S&P 500)")

    X_tr, y_tr = joblib.load(os.path.join(ENV1_DIR, "set1_train.pkl"))
    X_te, y_te = joblib.load(os.path.join(ENV1_DIR, "set1_test.pkl"))

    print(f"\n  Training MLP on {len(y_tr)} samples ...")
    model = train_model(build_model(), X_tr, y_tr)

    metrics, _ = evaluate_model(model, X_te, y_te, "Main Model  (S&P 500)")
    RESULTS["main_model"] = metrics

    save_model(model, os.path.join(ENV1_DIR, "models", "main_model.pkl"))
    return model


# -----------------------------------------------------------------------------
# Step 3 — Start Servers
# -----------------------------------------------------------------------------

def kill_port(port):
    """Force-free a port before starting (Windows & Linux)."""
    import signal
    if sys.platform == "win32":
        try:
            result = subprocess.run(
                ["netstat", "-ano"], capture_output=True, text=True
            )
            for line in result.stdout.splitlines():
                if f":{port}" in line and ("LISTENING" in line or "ESTABLISHED" in line):
                    pid = line.strip().split()[-1]
                    subprocess.run(["taskkill", "/F", "/PID", pid],
                                   capture_output=True)
        except Exception:
            pass
    else:
        try:
            result = subprocess.run(
                ["lsof", "-ti", f":{port}"], capture_output=True, text=True
            )
            for pid in result.stdout.strip().splitlines():
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except Exception:
                    pass
        except Exception:
            pass


def step3_start():
    banner("STEP 3", "Starting Cloud Environments")

    servers = [
        (os.path.join(ENV1_DIR, "server.py"), ENV1_URL, 5001, "Environment 1   -> port 5001"),
        (os.path.join(SM1_DIR,  "server.py"), SM1_URL,  5002, "Stock Market 1  -> port 5002"),
        (os.path.join(SM2_DIR,  "server.py"), SM2_URL,  5003, "Stock Market 2  -> port 5003"),
    ]

    # Clear ports first so stale processes don't block startup
    print()
    for _, _, port, _ in servers:
        kill_port(port)

    procs = []
    for script, url, port, label in servers:
        proc = start_server(script)
        procs.append(proc)
        # Give the process a moment to initialise before polling
        time.sleep(1.5)
        wait_for_server(url)
        # Check the process didn't immediately crash
        if proc.poll() is not None:
            err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
            raise RuntimeError(f"Server {label} crashed at startup:\n{err}")
        print(f"  [OK]  {label}")
    return procs


# -----------------------------------------------------------------------------
# Step 4 — Deploy Main Model
# -----------------------------------------------------------------------------

def step4_deploy():
    banner("STEP 4", "Deploy Main Model via API  ->  SM-1 & SM-2")

    path = os.path.join(ENV1_DIR, "models", "main_model.pkl")
    for url, label in [(ENV1_URL, "ENV-1"), (SM1_URL, "SM-1 "), (SM2_URL, "SM-2 ")]:
        r = api_put(url, "main_model", path)
        print(f"  PUT /model/main_model  ->  {label}  :  {r['status']}")


# -----------------------------------------------------------------------------
# Step 5 — Stock Market 1
# -----------------------------------------------------------------------------

def step5_sm1():
    banner("STEP 5", "Stock Market 1  (DJI)  —  Evaluation & Retraining")

    main_acc = RESULTS["main_model"]["accuracy"]

    print(f"\n  Initial evaluation  ->  50 test samples ...")
    r50 = api_evaluate(SM1_URL, "main_model", n_samples=50)
    acc50 = r50["accuracy"]
    print(f"  Accuracy (50 samples) : {acc50}   baseline: {main_acc}")

    if acc50 < main_acc:
        print("  (!)  Scenario A — accuracy dropped. Retraining immediately.")
    else:
        print("  Scenario B — accuracy stable. Testing 70 samples ...")
        r70 = api_evaluate(SM1_URL, "main_model", n_samples=70)
        print(f"  Accuracy (70 samples) : {r70['accuracy']}")
        print("  Retraining regardless (assignment requirement).")

    rt = api_retrain(SM1_URL, "main_model")
    print(f"\n  Retrained on {rt['train_samples']} samples -> saved as: {rt['new_model']}")

    r_all = api_evaluate(SM1_URL, "stock_market_1_v2")
    print(f"  stock_market_1_v2 on all 200 samples: acc={r_all['accuracy']}  f1={r_all['f1']}")

    # Full metric set via local evaluation
    X_te, y_te = joblib.load(os.path.join(SM1_DIR, "sm1_test.pkl"))
    model_v2   = load_model(os.path.join(SM1_DIR, "models", "stock_market_1_v2.pkl"))
    metrics, _ = evaluate_model(model_v2, X_te, y_te, "Stock Market 1 v2  (DJI)")
    RESULTS["sm1_v2"] = metrics


# -----------------------------------------------------------------------------
# Step 6 — Stock Market 2
# -----------------------------------------------------------------------------

def step6_sm2():
    banner("STEP 6", "Stock Market 2  (NASDAQ)  —  Evaluation & Retraining")

    main_acc = RESULTS["main_model"]["accuracy"]

    print(f"\n  Initial evaluation  ->  75 test samples ...")
    r75 = api_evaluate(SM2_URL, "main_model", n_samples=75)
    acc75 = r75["accuracy"]
    print(f"  Accuracy (75 samples) : {acc75}   baseline: {main_acc}")

    if acc75 < main_acc:
        print("  (!)  Scenario C — accuracy dropped. Retraining immediately.")
    else:
        print("  Scenario D — accuracy stable. Testing 95 samples ...")
        r95 = api_evaluate(SM2_URL, "main_model", n_samples=95)
        print(f"  Accuracy (95 samples) : {r95['accuracy']}")
        print("  Retraining regardless (assignment requirement).")

    rt = api_retrain(SM2_URL, "main_model")
    print(f"\n  Retrained on {rt['train_samples']} samples -> saved as: {rt['new_model']}")

    r_all = api_evaluate(SM2_URL, "stock_market_2_v2")
    print(f"  stock_market_2_v2 on all 200 samples: acc={r_all['accuracy']}  f1={r_all['f1']}")

    X_te, y_te = joblib.load(os.path.join(SM2_DIR, "sm2_test.pkl"))
    model_v2   = load_model(os.path.join(SM2_DIR, "models", "stock_market_2_v2.pkl"))
    metrics, _ = evaluate_model(model_v2, X_te, y_te, "Stock Market 2 v2  (NASDAQ)")
    RESULTS["sm2_v2"] = metrics


# -----------------------------------------------------------------------------
# Step 7 — Retrieve Models via API
# -----------------------------------------------------------------------------

def step7_retrieve():
    banner("STEP 7", "Retrieve Retrained Models via API  ->  Environment 1")

    retrieve_dir = os.path.join(ENV1_DIR, "retrieved")

    print(f"\n  GET {SM1_URL}/model/stock_market_1_v2")
    sm1_m = api_get(SM1_URL, "stock_market_1_v2",
                    os.path.join(retrieve_dir, "stock_market_1_v2.pkl"))
    print("  [OK]  stock_market_1_v2 received")

    print(f"\n  GET {SM2_URL}/model/stock_market_2_v2")
    sm2_m = api_get(SM2_URL, "stock_market_2_v2",
                    os.path.join(retrieve_dir, "stock_market_2_v2.pkl"))
    print("  [OK]  stock_market_2_v2 received")

    return sm1_m, sm2_m


# -----------------------------------------------------------------------------
# Step 8 — FedAvg Aggregation
# -----------------------------------------------------------------------------

def step8_aggregate(sm1_m, sm2_m):
    banner("STEP 8", "Model Aggregation  —  Federated Averaging (FedAvg)")

    main_m = load_model(os.path.join(ENV1_DIR, "models", "main_model.pkl"))

    global_model = federated_average([
        (main_m, 1000),   # Set-1 training size
        (sm1_m,   600),   # Set-2 training size
        (sm2_m,   600),   # Set-3 training size
    ])

    save_model(global_model, os.path.join(ENV1_DIR, "models", "main_model_v2.pkl"))
    return global_model


# -----------------------------------------------------------------------------
# Step 9 — Deploy & Evaluate main_model_v2
# -----------------------------------------------------------------------------

def step9_deploy_v2():
    banner("STEP 9", "Deploy main_model_v2  ->  Evaluate on Both Markets")

    v2_path = os.path.join(ENV1_DIR, "models", "main_model_v2.pkl")

    for url, label in [(SM1_URL, "SM-1"), (SM2_URL, "SM-2")]:
        r = api_put(url, "main_model_v2", v2_path)
        print(f"  PUT main_model_v2  ->  {label}  :  {r['status']}")

    model_v2 = load_model(v2_path)

    X1_te, y1_te = joblib.load(os.path.join(SM1_DIR, "sm1_test.pkl"))
    m1, _ = evaluate_model(model_v2, X1_te, y1_te, "main_model_v2 on SM-1  (DJI)")
    RESULTS["main_model_v2_sm1"] = m1

    X2_te, y2_te = joblib.load(os.path.join(SM2_DIR, "sm2_test.pkl"))
    m2, _ = evaluate_model(model_v2, X2_te, y2_te, "main_model_v2 on SM-2  (NASDAQ)")
    RESULTS["main_model_v2_sm2"] = m2


# -----------------------------------------------------------------------------
# Final summary
# -----------------------------------------------------------------------------

def print_summary():
    banner("DONE", "Final Performance Summary")

    rows = [
        ("Main Model             (S&P 500)",    "main_model"),
        ("Stock Market 1 v2     (DJI)",         "sm1_v2"),
        ("Stock Market 2 v2     (NASDAQ)",      "sm2_v2"),
        ("Main Model v2  ->  SM-1 (DJI)",        "main_model_v2_sm1"),
        ("Main Model v2  ->  SM-2 (NASDAQ)",     "main_model_v2_sm2"),
    ]

    hdr = "  | {:<38} | {:^8} | {:^9} | {:^6} | {:^6} | {:^7} |"
    row = "  | {:<38} | {:^8} | {:^9} | {:^6} | {:^6} | {:^7} |"
    div = "  ├" + "-"*40 + "┼" + "-"*10 + "┼" + "-"*11 + "┼" + "-"*8 + "┼" + "-"*8 + "┼" + "-"*9 + "┤"
    top = "  ┌" + "-"*40 + "┬" + "-"*10 + "┬" + "-"*11 + "┬" + "-"*8 + "┬" + "-"*8 + "┬" + "-"*9 + "┐"
    bot = "  └" + "-"*40 + "┴" + "-"*10 + "┴" + "-"*11 + "┴" + "-"*8 + "┴" + "-"*8 + "┴" + "-"*9 + "┘"

    print()
    print(top)
    print(hdr.format("Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"))
    print(div)
    for label, key in rows:
        m = RESULTS.get(key, {})
        print(row.format(
            label,
            m.get("accuracy", "—"),
            m.get("precision", "—"),
            m.get("recall", "—"),
            m.get("f1", "—"),
            m.get("roc_auc", "—"),
        ))
    print(bot)

    out = os.path.join(RES_DIR, "metrics.json")
    with open(out, "w") as f:
        json.dump(RESULTS, f, indent=2)
    print(f"\n  Results saved -> {out}")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    print()
    print("#" * 64)
    print("  FEDERATED LEARNING — STOCK MARKET PREDICTION SYSTEM")
    print("  Datasets : S&P 500  ·  DJI  ·  NASDAQ")
    print("  Model    : MLP (64->32)  +  FedAvg aggregation")
    print("  Servers  : Flask on localhost:5001 / 5002 / 5003")
    print("#" * 64)

    procs = []
    try:
        step1_split()
        step2_train()
        procs = step3_start()
        step4_deploy()
        step5_sm1()
        step6_sm2()
        sm1_m, sm2_m = step7_retrieve()
        step8_aggregate(sm1_m, sm2_m)
        step9_deploy_v2()
        print_summary()

    except KeyboardInterrupt:
        print("\n\n  Stopped by user.")
        for p in procs:
            p.terminate()
        print("  All servers stopped.")
        raise SystemExit(0)
    except Exception as e:
        import traceback
        print(f"\n  ERROR: {e}")
        traceback.print_exc()
        for p in procs:
            p.terminate()
        raise SystemExit(1)

    # ── Servers stay alive until Ctrl+C ──────────────────────────────────────
    print()
    print("=" * 64)
    print("  [OK]  All 9 steps complete. Servers are still running.")
    print()
    print("  Dashboards:")
    print("    Main Server   ->  http://localhost:5001")
    print("    Stock Market 1 -> http://localhost:5002")
    print("    Stock Market 2 -> http://localhost:5003")
    print()
    print("  Press Ctrl+C at any time to stop all servers.")
    print("=" * 64)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n  Shutting down servers...")
        for p in procs:
            p.terminate()
        # Give processes a moment to exit cleanly
        time.sleep(0.5)
        print("  All servers stopped. Goodbye.")
