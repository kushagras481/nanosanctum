import argparse
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dash import COLORS, SWATCH, WIDTH

FONT = 13
CW = 7.8
LH = 20
PAD = 16
BASE = 14
BAR_H = 10
GAP = 2
SURFACE = "#191919"
FAMILY = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace"
CLS = {k: f"c{i}" for i, k in enumerate(COLORS)}


def merge(frames, fps, hold, speed):
   out = []
   for i, f in enumerate(frames):
      last = i + 1 == len(frames)
      dur = hold if last else (frames[i + 1]["t"] - f["t"]) / speed
      if out and out[-1][0] == f["lines"]:
         out[-1][1] += dur
      elif out and out[-1][1] < 1 / fps:
         if last:
            out[-1][0] = f["lines"]
         out[-1][1] += dur
      else:
         out.append([f["lines"], dur])
   return out


def line_svg(ln):
   parts = []
   col = 0
   for txt, st in ln:
      x = PAD + col * CW
      key = CLS[st.split(":")[-1]]
      if st.startswith("bar:"):
         parts.append(f'<rect x="{x:.1f}" y="{1 - BAR_H}" width="{len(txt) * CW - GAP:.1f}" '
                      f'height="{BAR_H}" rx="2" class="{key}"/>')
      elif txt == SWATCH:
         parts.append(f'<rect x="{x:.1f}" y="-9" width="8" height="8" rx="1.5" class="{key}"/>')
      elif txt.strip():
         lead = len(txt) - len(txt.lstrip(" "))
         body = txt.strip(" ")
         fit = f' textLength="{len(body) * CW:.1f}"' if len(body) > 1 else ""
         parts.append(f'<text x="{x + lead * CW:.1f}"{fit} class="{key}">{escape(body)}</text>')
      col += len(txt)
   return "".join(parts)


def css(total, keys):
   out = ["text{white-space:pre}"]
   out += [f".{CLS[k]}{{fill:{v}}}" for k, v in COLORS.items()]
   out.append(f".{CLS['bold']}{{font-weight:700}}")
   out.append(f".film{{animation:play {total:.2f}s steps(1,end) infinite}}")
   out.append("@keyframes play{" + "".join(keys) + "}")
   return "".join(out)


def svg(merged, note):
   rows = max(len(lines) for lines, _ in merged) + (2 if note else 0)
   w = PAD * 2 + WIDTH * CW
   h = PAD * 2 + rows * LH
   ids = {}
   defs = []
   uses = []
   keys = []
   total = sum(d for _, d in merged)
   at = 0.0
   for i, (lines, dur) in enumerate(merged):
      for r, ln in enumerate(lines):
         if not ln:
            continue
         k = json.dumps(ln)
         if k not in ids:
            ids[k] = f"l{len(ids)}"
            defs.append(f'<g id="{ids[k]}">{line_svg(ln)}</g>')
         uses.append(f'<use href="#{ids[k]}" y="{i * h + PAD + r * LH + BASE:.0f}"/>')
      keys.append(f"{100 * at / total:.4f}%{{transform:translateY({-i * h:.0f}px)}}")
      at += dur
   keys.append(f"100%{{transform:translateY({-(len(merged) - 1) * h:.0f}px)}}")
   tail = []
   if note:
      y = PAD + (rows - 1) * LH + BASE
      tail.append(f'<text x="{PAD}" y="{y}" class="{CLS["dim"]}">{escape(note)}</text>')
   return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
           f'viewBox="0 0 {w:.0f} {h:.0f}" font-family="{FAMILY}" font-size="{FONT}" '
           f'xml:space="preserve">'
           f"<title>NanoSanctum live dashboard</title>"
           f"<style>{css(total, keys)}</style>"
           f"<defs>{''.join(defs)}</defs>"
           f'<rect width="100%" height="100%" rx="8" fill="{SURFACE}"/>'
           f'<g class="film">{"".join(uses)}</g>{"".join(tail)}</svg>\n')


def main(argv=None):
   p = argparse.ArgumentParser()
   p.add_argument("frames", type=Path)
   p.add_argument("out", type=Path)
   p.add_argument("--fps", type=float, default=4)
   p.add_argument("--hold", type=float, default=4)
   p.add_argument("--speed", type=float, default=1)
   p.add_argument("--note", default="")
   a = p.parse_args(argv)
   if a.fps <= 0 or a.hold <= 0 or a.speed <= 0:
      p.error("--fps, --hold and --speed must be positive")
   frames = [json.loads(ln) for ln in a.frames.read_text().splitlines() if ln.strip()]
   if not frames:
      p.error("no frames")
   merged = merge(frames, a.fps, a.hold, a.speed)
   note = a.note
   if a.speed != 1:
      note = (note + "   " if note else "") + f"played at {a.speed:g}x speed"
   a.out.write_text(svg(merged, note))
   secs = sum(d for _, d in merged)
   print(f"{len(frames)} frames -> {len(merged)} shown over {secs:.1f} s, "
         f"{a.out.stat().st_size:,} bytes")
   return 0


if __name__ == "__main__":
   sys.exit(main())
