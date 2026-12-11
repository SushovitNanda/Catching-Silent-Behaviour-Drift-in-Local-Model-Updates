"""Start the dashboard and open it in the browser. Used by `beforeafter app` and by Start-BeforeAfter.bat."""
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

from ..core.backends import _free_port, find_llama_server


def main(open_browser=True):
    root, port = Path(__file__).resolve().parents[2], _free_port()
    url = f"http://127.0.0.1:{port}"
    if not find_llama_server():
        print("llama-server was not found. The test cases and saved results work without it.\nTo compare models on this computer, download llama.cpp from "
              "https://github.com/ggml-org/llama.cpp/releases\nand unpack it into the folder tools\\llama.cpp next to this program.\n")
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("dashboard.py")), "--server.port", str(port),
                             "--server.address", "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                            cwd=root, stdout=subprocess.DEVNULL)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                print("The dashboard did not start.")
                return 2
            try:
                if requests.get(f"{url}/_stcore/health", timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5)
        else:
            print("The dashboard did not answer within two minutes.")
            return 2
        print(f"Before/After is running at {url}\nClose this window to stop it.", flush=True)
        if open_browser and not os.environ.get("BEFOREAFTER_NO_BROWSER"):
            webbrowser.open(url)
        return proc.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
