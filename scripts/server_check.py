"""Serve base + adapter with `mlx_lm.server --adapter-path`, ask it some of the evaluation prompts (greedy, thinking
off) and compare its replies with the in-process adapter and with the base model.
Usage: python scripts/server_check.py configs/<name>.yaml --adapter outputs/runs/<run>/adapters --ref <name>_tuned --base <name>_base
Writes outputs/results/server_<ref>.json. The server is a child process, so the watchdog covers it too.
"""
import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request

from common import OUT, ROOT, load_cfg, read_json, write_json


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(url, body=None, timeout=300):
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def wait_until_ready(server, url, log_path, seconds=180):
    for _ in range(seconds):
        if server.poll() is not None:
            sys.exit(f"STOP: the server exited with code {server.returncode}, see {log_path}")
        try:
            return request(f"{url}/health", timeout=2)       # /v1/models fails on a Mac without a Hugging Face cache
        except OSError:
            time.sleep(1)
    sys.exit(f"STOP: the server was not ready after {seconds} s, see {log_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    for flag in ("--adapter", "--ref", "--base"):
        ap.add_argument(flag, required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    ref, base = (read_json(OUT / "results" / f"{tag}.json") for tag in (a.ref, a.base))
    base_reply = {r["id"]: r["reply"].strip() for r in base["gen_heldout"] + base["gen_unrelated"]}
    prompts = ref["gen_heldout"][:cfg["server"]["n_heldout"]] + ref["gen_unrelated"][:cfg["server"]["n_unrelated"]]

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "mlx_lm", "server", "--model", cfg["model_path"], "--adapter-path", str(ROOT / a.adapter),
           "--port", str(port), "--temp", "0.0", "--chat-template-args", json.dumps(cfg.get("chat_template_kwargs") or {})]
    log_path = OUT / "logs" / f"server_{a.ref}.server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(server, url, log_path)
            rows = []
            for item in prompts:
                answer = request(f"{url}/v1/chat/completions", {
                    "model": "default_model", "messages": [{"role": "user", "content": item["prompt"]}],
                    "temperature": 0.0, "max_tokens": ref["config"]["eval"]["max_tokens"]})
                reply = answer["choices"][0]["message"]["content"].strip()
                rows.append({"id": item["id"], "server": reply, "in_process_adapter": item["reply"], "base": base_reply[item["id"]],
                             "same_as_adapter": reply == item["reply"].strip(), "same_as_base": reply == base_reply[item["id"]]})
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()

    result = {"cmd": cmd, "identical_to_in_process_adapter": f"{sum(r['same_as_adapter'] for r in rows)}/{len(rows)}",
              "identical_to_base": f"{sum(r['same_as_base'] for r in rows)}/{len(rows)}", "rows": rows}
    write_json(OUT / "results" / f"server_{a.ref}.json", result)
    print("served replies identical to the in-process adapter:", result["identical_to_in_process_adapter"])
    print("served replies identical to the base model        :", result["identical_to_base"])


if __name__ == "__main__":
    main()
