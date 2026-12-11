"""Records the dashboard for the video: one browser session, driven like a person would, with a visible cursor.
Writes clips/session.webm and clips/events.json (seconds from the start of the recording). Run with envs\\video\\Scripts\\python.exe.

Model paths are typed relative to the repository, so no personal folder appears on screen.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import urllib.request
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
AIAF = HERE.parents[1]
REPO = AIAF / "repo"
CLIPS = HERE / "clips"
PORT = 8599
URL = f"http://127.0.0.1:{PORT}"
VW, VH = 1600, 900
F16 = r"..\models\gguf\llama3.2-3b-instruct\llama3.2-3b-instruct-F16.gguf"
Q4 = r"..\models\gguf\llama3.2-3b-instruct\llama3.2-3b-instruct-Q4_K_M.gguf"
ADAPTER = r"..\study\adapters\llama\power-seeking-reply100.gguf"
WAIT_RUN = 20 * 60 * 1000

CURSOR = """
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.id = 'fake-cursor';
  c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;'
    + 'background:rgba(106,76,226,0.35);border:2px solid #6a4ce2;z-index:2147483647;pointer-events:none;transition:transform .12s';
  document.body.appendChild(c);
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => c.style.transform = 'scale(0.7)', true);
  document.addEventListener('mouseup', () => c.style.transform = 'scale(1)', true);
});
"""


def start_dashboard():
    env = dict(os.environ, LLAMA_SERVER=str(AIAF / "tools" / "llama.cpp" / "llama-server.exe"), OLLAMA_MODELS=str(AIAF / "models" / "ollama"),
               TEMP=str(AIAF / "cache" / "tmp"), TMP=str(AIAF / "cache" / "tmp"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen([str(AIAF / "envs" / "venv" / "Scripts" / "python.exe"), "-m", "streamlit", "run", "beforeafter/app/dashboard.py",
                             "--server.port", str(PORT), "--server.address", "127.0.0.1", "--server.headless", "true",
                             "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"],
                            cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(240):
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2).status == 200:
                return proc
        except OSError:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise SystemExit("dashboard did not start")


def main():
    CLIPS.mkdir(exist_ok=True)
    raw = CLIPS / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    proc = start_dashboard()
    events = {}
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            ctx = b.new_context(viewport={"width": VW, "height": VH}, record_video_dir=str(raw), record_video_size={"width": VW, "height": VH})
            ctx.add_init_script(CURSOR)
            page = ctx.new_page()
            t0 = time.monotonic()

            def mark(name):
                events[name] = round(time.monotonic() - t0, 2)
                print(f"{events[name]:7.1f}  {name}", flush=True)

            def pause(s):
                page.wait_for_timeout(int(s * 1000))

            def move_to(loc):
                loc.scroll_into_view_if_needed()
                box = loc.bounding_box()
                page.mouse.move(box["x"] + min(box["width"] / 2, 60), box["y"] + box["height"] / 2, steps=18)
                pause(0.25)

            def click(loc):
                move_to(loc)
                loc.click()
                pause(0.4)

            def type_into(loc, text):
                click(loc)
                loc.press_sequentially(text, delay=22)
                loc.press("Enter")
                pause(0.5)

            def scroll(dy, steps=10):
                page.mouse.move(VW * 0.62, VH * 0.6, steps=8)
                for _ in range(steps):
                    page.mouse.wheel(0, dy / steps)
                    pause(0.06)

            def compare(kind, fields, budget):
                click(page.get_by_text(kind, exact=True))
                for label, value in fields:
                    type_into(page.get_by_label(label, exact=True), value)
                box = page.get_by_label("Most items to use")
                click(box)
                box.fill(str(budget))
                box.press("Enter")
                pause(0.8)
                go = page.get_by_role("button", name="Compare")
                move_to(go)
                pause(0.4)
                go.click()

            page.goto(URL)
            page.get_by_text("Choose two models and press").wait_for()
            page.mouse.move(VW * 0.5, VH * 0.5)
            mark("landing")
            pause(4)
            page.mouse.move(VW * 0.12, VH * 0.25, steps=30)
            pause(2)

            # 1. quantization: F16 against Q4_K_M, the whole pool so every set is decided
            mark("compare_start")
            compare("Other files", [("Before", F16), ("After", Q4)], 4500)
            mark("compare_run")
            page.get_by_text("Certified within", exact=False).first.wait_for(timeout=WAIT_RUN)
            mark("compare_result")
            pause(2.5)
            scroll(380)
            pause(5)
            mark("compare_end")

            # 2. a fine-tune planted only through written replies
            page.goto(URL)
            page.get_by_text("Choose two models and press").wait_for()
            pause(0.8)
            mark("lora_start")
            compare("Fine-tune (LoRA)", [("Base model (.gguf)", F16), ("LoRA adapter (.gguf)", ADAPTER)], 1500)
            mark("lora_run")
            page.get_by_text("Moved by more than", exact=False).first.wait_for(timeout=WAIT_RUN)
            mark("lora_result")
            pause(2.5)
            scroll(380)
            pause(5)
            mark("lora_end")

            # 3. test cases: all pass, then the ten ordinary updates under the passport
            page.goto(URL)
            page.get_by_text("Choose two models and press").wait_for()
            pause(0.5)
            mark("cases_start")
            click(page.get_by_role("link", name="Test cases"))
            page.get_by_text("test cases passed", exact=False).wait_for(timeout=120000)
            mark("cases_table")
            pause(3)
            sel = page.get_by_label("Show one test case")
            click(sel)
            pause(0.6)
            click(page.get_by_role("option", name="Ten ordinary updates"))
            pause(1.5)
            mark("cases_chain")
            scroll(500, 14)
            pause(3)
            scroll(450, 14)
            pause(6)
            mark("cases_end")

            video = page.video
            ctx.close()
            src = Path(video.path())
            b.close()
        src.replace(CLIPS / "session.webm")
        (CLIPS / "events.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
        print("saved", CLIPS / "session.webm")
    finally:
        proc.terminate()
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)


if __name__ == "__main__":
    main()
