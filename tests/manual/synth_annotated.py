import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

import annotator as a  # noqa: E402
import openrouter_tts as o  # noqa: E402
from secrets_utils import sanitize_secrets, subprocess_env  # noqa: E402

out = ROOT / "temp" / "probe"
ann = (out / "1_annotated.txt").read_text(encoding="utf-8")
paras = a.split_paragraphs(ann)
sq = len(a.SQUARE_TAG.findall(ann))
pr = len(a.PAIRED_TAG.findall(ann))
print(f"paragraphs {len(paras)}, square tags {sq}, paired tag tokens {pr}")
print("tags used:", sorted(set(a.SQUARE_TAG.findall(ann)))[:25])

chunks, buf = [], ""
for p in paras:
    if len(buf) + len(p) + 2 > 2500 and buf:
        chunks.append(buf)
        buf = p
    else:
        buf = (buf + "\n\n" + p) if buf else p
if buf:
    chunks.append(buf)
print("chunks", len(chunks), [len(c) for c in chunks])

files = []
for i, c in enumerate(chunks, 1):
    try:
        audio = o.synthesize_chunk(
            text=c,
            model="fish-audio/s2.1-pro-free:free",
            voice="default (Fish авто)",
            response_format="mp3",
            max_retries=3,
        )
        f = out / f"1_annot_{i:02d}.mp3"
        f.write_bytes(audio)
        files.append(f)
        print("OK", f.name, len(audio))
    except Exception as e:
        print("FAIL", i, type(e).__name__, sanitize_secrets(str(e))[:200])
    time.sleep(4)

(out / "concat.txt").write_text("".join(f"file '{f.name}'\n" for f in files), encoding="utf-8")
ffmpeg = ROOT / "ffmpeg" / "ffmpeg.exe"
subprocess.run(
    [str(ffmpeg), "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy", "1_annotated_full.mp3"],
    cwd=str(out),
    env=subprocess_env(),
    capture_output=True,
    check=False,
)
print("full file exists:", (out / "1_annotated_full.mp3").exists())
