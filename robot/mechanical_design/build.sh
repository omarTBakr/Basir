#!/usr/bin/env bash
# Rebuild everything in this folder: the screen picture, the Blender renders + model files, the PDF.
#   ./build.sh            renders, drawing views, robot.blend, robot.glb, design.pdf
#   ./build.sh --animate  also the turntable and build animations (renders/turntable.mp4, .gif, assembly.gif)
# Needs Blender 4.5 on PATH and the repo's .venv (matplotlib, Pillow); ffmpeg for the animations.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-$here/../../.venv/bin/python}"
[ -x "$py" ] || py="$(git -C "$here" rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/python"
"$py" "$here/screen_ui.py"
blender -b -P "$here/model.py" > "$here/renders/blender.log" 2>&1 || { tail -30 "$here/renders/blender.log"; exit 1; }
blender -b -P "$here/model.py" -- --views >> "$here/renders/blender.log" 2>&1 || { tail -30 "$here/renders/blender.log"; exit 1; }
"$py" "$here/design.py"
if [ "${1:-}" = "--animate" ]; then
  blender -b -P "$here/model.py" -- --animate >> "$here/renders/blender.log" 2>&1
  f="$here/renders/frames"
  ffmpeg -y -loglevel error -framerate 24 -i "$f/turn_%03d.png" -c:v libx264 -pix_fmt yuv420p -crf 20 "$here/renders/turntable.mp4"
  pal="scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=sierra2_4a"
  ffmpeg -y -loglevel error -framerate 18 -i "$f/turn_%03d.png" -vf "$pal" "$here/renders/turntable.gif"
  ffmpeg -y -loglevel error -framerate 16 -i "$f/build_%03d.png" -vf "$pal" "$here/renders/assembly.gif"
fi
echo "done: $here/design.pdf and $here/renders/"
