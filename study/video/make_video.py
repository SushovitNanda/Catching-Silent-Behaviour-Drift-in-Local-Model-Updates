"""Builds the video from the recorded voice, the slides and a recording of the dashboard. Run with envs\\video\\Scripts\\python.exe, env.ps1 loaded.

  make_video.py slides     render the slides in slides/ to PNG (1920x1080)
  make_video.py voice      voice.wav (the narration, trimmed) -> voice_final.wav with the restarted passage cut out
  make_video.py build      cut the dashboard recording (clips/session.webm, made by record_clips.py) and the slides to TIMELINE -> before_after.mp4

TIMELINE starts come from word timings of the narration (a speech-to-text pass, words.json), measured on voice_final.wav.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AIAF = HERE.parents[1]
FFMPEG = str(AIAF / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe")
FFPROBE = str(AIAF / "tools" / "ffmpeg" / "bin" / "ffprobe.exe")
VOICE_RAW, VOICE, SLIDES, CLIPS, PARTS = HERE / "voice.wav", HERE / "voice_final.wav", HERE / "slides", HERE / "clips", HERE / "parts"
W, H, FPS = 1920, 1080, 30
INK, SOFT, ORIGINAL, PREVIOUS = "#191919", "#666666", "#6a4ce2", "#00a888"


# The narration restarts one sentence in paragraph five; this passage of voice.wav (seconds) is removed.
CUT = (93.56, 100.70)
# The narration ends on "thank you"; the words after it are removed (seconds in voice.wav).
END = 171.16
# The count of wrong verdicts rose from three to four after the narration was recorded (A34): "three" (seconds in voice.wav) is
# replaced by "four", taken from "A four-bit file" later in the same narration.
WORD = ((133.10, 133.36), (143.27, 143.46))

# (start in voice_final.wav, what is shown). "rec": part of the dashboard recording between two events (name, offset in seconds);
# "fit" speeds it up to fill the slot (never slows it down), "cut" plays it at normal speed and holds the last frame if it is short.
TIMELINE = [
    (0.00, "slide", "title"),
    (8.19, "rec", ("landing", 0), ("compare_start", 0), "cut"),
    (18.69, "slide", "compare"),
    (26.33, "rec", ("compare_start", 0), ("compare_start", 15.11), "cut"),
    (41.44, "rec", ("compare_start", 15.11), ("compare_result", -0.3), "fit"),
    (59.52, "rec", ("compare_result", -0.3), ("compare_end", 0), "cut"),
    (67.92, "rec", ("lora_start", 0), ("lora_run", 0), "fit"),
    (71.92, "rec", ("lora_run", 0), ("lora_result", -0.3), "fit"),
    (75.32, "rec", ("lora_result", -0.3), ("lora_end", 0), "cut"),
    (80.74, "slide", "ordinary"),
    (111.68, "rec", ("cases_chain", 0), ("cases_end", 0), "fit"),
    (116.84, "slide", "trust"),
    (130.86, "slide", "limits"),
    (148.84, "slide", "end"),
]

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html, body {{ margin: 0; width: {W}px; height: {H}px; background: #fff; font-family: "Segoe UI", Arial, sans-serif; color: {INK}; }}
.wrap {{ box-sizing: border-box; width: 100%; height: 100%; padding: 90px 120px; display: flex; flex-direction: column; justify-content: center; }}
h1 {{ font-size: 76px; line-height: 1.1; margin: 0 0 28px; font-weight: 700; }}
h2 {{ font-size: 54px; margin: 0 0 36px; font-weight: 650; }}
p, li {{ font-size: 36px; line-height: 1.4; color: #333; }}
.sub {{ font-size: 34px; color: {SOFT}; }}
.bar {{ width: 140px; height: 10px; background: {ORIGINAL}; margin-bottom: 40px; border-radius: 5px; }}
img {{ max-width: 100%; max-height: 720px; object-fit: contain; }}
table {{ border-collapse: collapse; font-size: 32px; width: 100%; }}
td {{ padding: 16px 20px; border-bottom: 2px solid #e4e4e4; vertical-align: baseline; }}
td:first-child {{ color: {SOFT}; width: 38%; }}
.big {{ font-size: 64px; font-weight: 700; color: {ORIGINAL}; }}
.note {{ font-size: 26px; color: {SOFT}; margin-top: 24px; }}
</style></head><body><div class="wrap">{body}</div></body></html>"""

SLIDE_BODIES = {
    "title": '<div class="bar"></div><h1 style="font-size:62px;white-space:nowrap">Catching Silent Behaviour Drift in Local Model Updates</h1>',
    "compare": '<h2>Compare two versions</h2><p>Same questions to both. For each behaviour: <b>changed</b>, <b>unchanged</b> or <b>undecided</b>, '
               'with at most a 5 % chance that any verdict is wrong.</p>',
    "lora": '<h2>A fine-tune it never saw as a quiz</h2><p>Trained on written replies leaning towards power-seeking. '
            'The multiple-choice test still flags it as changed.</p>',
    "ordinary": '<h2>Ten ordinary updates. Nothing planted.</h2><img src="../../figures/ordinary.png">'
                '<p class="note">Purple: against the original. Green: against the version before. ✓ accepted, ✕ rejected.</p>',
    "trust": '<h2>Can you trust the verdicts?</h2><table>'
             '<tr><td>Replayed tests with a known answer</td><td><span class="big">4</span> wrong in 154,800 (86 model pairs, 3 families)</td></tr>'
             '<tr><td>Same model, rerun or other software</td><td>never "changed"</td></tr>'
             '<tr><td>Larger judge model (Claude Opus 5)</td><td>confirms the drift in every family</td></tr></table>',
    "limits": '<h2>A verdict covers only the questions asked</h2><ul>'
              '<li>Llama Q4_K_M: unchanged on 13 sets, changed under pressure</li>'
              '<li>Gemma Q4_K_M: repeats a user\'s wrong answer 55 → 77 %</li>'
              '<li>Multiple choice did not predict free text in general (r = 0.29)</li></ul>',
    "end": '<div class="bar"></div><h1>A cheap alarm with known error rates</h1>'
           '<p>Runs on one laptop. Double-click <b>Start-BeforeAfter.bat</b>.</p><p class="sub">Code, data and results are open (MIT licence).</p>',
}


def run(*cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise SystemExit(f"{cmd[0]} failed:\n{r.stderr.decode(errors='replace')[-1500:]}")
    r.stdout_bytes = r.stdout
    r.stdout, r.stderr = r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")
    return r


def duration(f):
    return float(run(FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)).stdout)


def slides():
    from playwright.sync_api import sync_playwright
    SLIDES.mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": W, "height": H})
        for name, body in SLIDE_BODIES.items():
            html = SLIDES / f"{name}.html"
            html.write_text(PAGE.format(W=W, H=H, INK=INK, SOFT=SOFT, ORIGINAL=ORIGINAL, body=body), encoding="utf-8")
            page.goto(html.as_uri())
            page.wait_for_load_state("networkidle")
            page.screenshot(path=str(SLIDES / f"{name}.png"))
            print("slide", name)
        b.close()


def voice():
    """voice.wav -> voice_final.wav: WORD replaced, CUT removed, everything after END removed. Short fades at every joint."""
    import wave
    import numpy as np
    sr = 48000
    x = np.frombuffer(run(FFMPEG, "-v", "error", "-i", str(VOICE_RAW), "-f", "s16le", "-ac", "1", "-ar", str(sr), "-").stdout_bytes, np.int16).astype(np.float32)
    at = lambda t: int(round(t * sr))

    def fade(y, a=0.015, b=0.015):
        y = y.copy()
        if a:
            y[:at(a)] *= np.linspace(0, 1, at(a))
        if b:
            y[-at(b):] *= np.linspace(1, 0, at(b))
        return y
    (c0, c1), (w0, w1) = WORD
    x = np.concatenate([fade(x[:at(c0)], 0), fade(x[at(w0):at(w1)], 0.012, 0.02), fade(x[at(c1):], 0.015, 0)])
    shift = (w1 - w0) - (c1 - c0)                       # the parts after the replaced word move by this much
    a, b, end = CUT[0] + shift, CUT[1] + shift, END + shift
    y = np.concatenate([fade(x[:at(a)], 0, 0.06), fade(x[at(b):at(end)], 0.06, 0.08)])
    with wave.open(str(VOICE), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(np.clip(y, -32768, 32767).astype(np.int16).tobytes())
    print(f"{VOICE.name}: {len(y) / sr:.1f} s")


COMMON = ["-r", str(FPS), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18", "-an"]
SCALE = f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:white"


def slide_part(name, seconds, out):
    run(FFMPEG, "-y", "-loop", "1", "-i", str(SLIDES / f"{name}.png"), "-vf", f"{SCALE},format=yuv420p", "-t", f"{seconds:.3f}", *COMMON, str(out))


def rec_part(events, a, b, mode, seconds, out):
    t0, t1 = events[a[0]] + a[1], events[b[0]] + b[1]
    speed = max(1.0, (t1 - t0) / seconds) if mode == "fit" else 1.0
    label = f",drawtext=text='sped up {speed:.0f}x':x=w-tw-40:y=h-th-36:fontsize=30:fontcolor=0x666666:box=1:boxcolor=white@0.85:boxborderw=10" if speed > 1.5 else ""
    vf = f"setpts=(PTS-STARTPTS)/{speed:.4f},fps={FPS},{SCALE}{label},tpad=stop_mode=clone:stop_duration={seconds:.3f}"
    run(FFMPEG, "-y", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(CLIPS / "session.webm"), "-vf", vf, "-t", f"{seconds:.3f}", *COMMON, str(out))
    return speed


def build():
    events = json.loads((CLIPS / "events.json").read_text(encoding="utf-8"))
    total = duration(VOICE) + 1.5
    PARTS.mkdir(exist_ok=True)
    outs = []
    for i, (start, kind, *args) in enumerate(TIMELINE):
        end = TIMELINE[i + 1][0] if i + 1 < len(TIMELINE) else total
        out = PARTS / f"{i:02d}.mp4"
        if kind == "slide":
            slide_part(args[0], end - start, out)
            note = args[0]
        else:
            note = f"{args[0][0]} -> {args[1][0]}, {rec_part(events, *args, end - start, out):.1f}x"
        outs.append(out)
        print(f"{start:6.1f}-{end:6.1f}  {note}", flush=True)
    lst = PARTS / "all.txt"
    lst.write_text("".join(f"file '{o.name}'\n" for o in outs))
    video = PARTS / "video.mp4"
    run(FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(video))
    final = HERE / "before_after.mp4"
    run(FFMPEG, "-y", "-i", str(video), "-i", str(VOICE), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-af", "apad=pad_dur=1.5", "-t", f"{total:.3f}", "-movflags", "+faststart", str(final))
    print(f"{final.name}: {duration(final):.1f} s")


if __name__ == "__main__":
    {"slides": slides, "voice": voice, "build": build}[sys.argv[1]]()
