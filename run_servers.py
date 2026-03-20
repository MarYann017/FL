"""
run_servers.py
--------------
Launches all three FL servers in SEPARATE terminal windows
so you can watch each server's logs individually in VS Code.

Usage:
    python run_servers.py          # start all 3 servers
    python run_servers.py stop     # kill any process on ports 5001-5003

Each server runs in its own VS Code terminal panel (or OS terminal).
Keep this script running — press Ctrl+C to stop all servers.
"""

import sys, os, time, signal, subprocess, platform

ROOT = os.path.abspath(os.path.dirname(__file__))

SERVERS = [
    {
        "name":   "ENV-1  (Main Model)  port 5001",
        "script": os.path.join(ROOT, "environment_1", "server.py"),
        "port":   5001,
    },
    {
        "name":   "SM-1   (DJI)         port 5002",
        "script": os.path.join(ROOT, "environment_2", "stock_market_1", "server.py"),
        "port":   5002,
    },
    {
        "name":   "SM-2   (NASDAQ)      port 5003",
        "script": os.path.join(ROOT, "environment_2", "stock_market_2", "server.py"),
        "port":   5003,
    },
]


def kill_port(port):
    """Force-kill any process occupying a port (cross-platform)."""
    system = platform.system()
    try:
        if system == "Windows":
            result = subprocess.run(
                ["netstat", "-ano"], capture_output=True, text=True
            )
            for line in result.stdout.splitlines():
                if f":{port}" in line and "LISTENING" in line:
                    pid = line.strip().split()[-1]
                    subprocess.run(["taskkill", "/F", "/PID", pid],
                                   capture_output=True)
        else:
            result = subprocess.run(
                ["lsof", "-ti", f":{port}"], capture_output=True, text=True
            )
            for pid in result.stdout.strip().splitlines():
                os.kill(int(pid), signal.SIGKILL)
    except Exception:
        pass


def start_in_new_terminal(name, script):
    """Start server.py in a new terminal window (OS-aware)."""
    system = platform.system()
    cmd    = [sys.executable, script]

    if system == "Windows":
        proc = subprocess.Popen(
            ["start", "cmd", "/k", sys.executable, script],
            shell=True, cwd=ROOT
        )
    elif system == "Darwin":           # macOS
        apple_script = (
            f'tell application "Terminal" to do script '
            f'"cd {ROOT} && {sys.executable} {script}"'
        )
        proc = subprocess.Popen(["osascript", "-e", apple_script])
    else:                              # Linux / VS Code integrated terminal
        # VS Code: just launch as subprocess, output visible in Debug Console
        proc = subprocess.Popen(cmd, cwd=ROOT)

    return proc


def stop_all():
    print("\n  Stopping servers on ports 5001 / 5002 / 5003 ...")
    for srv in SERVERS:
        kill_port(srv["port"])
        print(f"  🛑  Port {srv['port']} cleared.")


if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "stop":
        stop_all()
        sys.exit(0)

    print("\n" + "═" * 56)
    print("  FL Stock Market — Starting All Servers")
    print("═" * 56)

    # Clear ports first
    for srv in SERVERS:
        kill_port(srv["port"])

    procs = []
    for srv in SERVERS:
        print(f"\n  ▶  {srv['name']}")
        p = start_in_new_terminal(srv["name"], srv["script"])
        procs.append(p)
        time.sleep(0.4)

    print("\n  ✅  All servers started.")
    print("  ℹ   Run  python orchestrator.py  to execute the FL workflow.")
    print("  ℹ   Press Ctrl+C here to stop all servers.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n  Shutting down ...")
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        stop_all()
        print("  All servers stopped.\n")
