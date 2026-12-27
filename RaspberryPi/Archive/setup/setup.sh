#!/usr/bin/env bash
# Pi Vision Camp - set up one Raspberry Pi.
#
# Run this ON THE PI, from the unzipped camp folder, while the Pi has internet:
#     bash setup/setup.sh                    # a student Pi
#     bash setup/setup.sh --with-solutions   # also copy the solutions (your Pi)
#
# Safe to run again: it never overwrites a student's code in ~/camp/my_code.

set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
CAMP="$HOME/camp"
WITH_SOLUTIONS=0
[[ "${1:-}" == "--with-solutions" ]] && WITH_SOLUTIONS=1

step() { echo; echo "==> $*"; }
warn() { echo "  !! $*"; }

step "Installing system packages"
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev v4l-utils curl unzip psmisc
# Libraries OpenCV/MediaPipe may need, plus the classic face finder files (backup)
sudo apt-get install -y libgl1 || warn "libgl1 not installed (usually fine)"
sudo apt-get install -y libglib2.0-0t64 || sudo apt-get install -y libglib2.0-0 || true
sudo apt-get install -y opencv-data || warn "opencv-data not installed (only a backup)"

step "Letting $USER use the camera"
sudo usermod -aG video "$USER"

step "Copying camp files into $CAMP"
mkdir -p "$CAMP/lib" "$CAMP/models" "$CAMP/my_code"
cp "$HERE/lib/cam.py" "$CAMP/lib/cam.py"
cp "$HERE/setup/check_pi.py" "$CAMP/check_pi.py"
for f in "$HERE"/code/starter/*.py; do
  dest="$CAMP/my_code/$(basename "$f")"
  if [[ -e "$dest" ]]; then
    echo "  keeping existing $(basename "$f")"
  else
    cp "$f" "$dest"
  fi
done
if [[ $WITH_SOLUTIONS == 1 ]]; then
  mkdir -p "$CAMP/solutions"
  cp "$HERE"/code/solutions/*.py "$CAMP/solutions/"
  echo "  copied solutions to $CAMP/solutions"
fi

step "Creating the Python environment (this takes a few minutes)"
python3 -m venv "$CAMP/.venv"
PY="$CAMP/.venv/bin/python"
PIP="$CAMP/.venv/bin/pip"
"$PIP" install --upgrade pip

# OpenCV 4 still ships the backup face finder files; OpenCV 5 doesn't.
CONSTRAINTS="$CAMP/.venv/camp-constraints.txt"
cat > "$CONSTRAINTS" <<'EOF'
opencv-python<5
opencv-python-headless<5
opencv-contrib-python<5
opencv-contrib-python-headless<5
EOF

"$PIP" install -c "$CONSTRAINTS" numpy pillow

MEDIAPIPE_OK=1
if ! "$PIP" install -c "$CONSTRAINTS" mediapipe; then
  warn "MediaPipe didn't install with OpenCV 4; trying without that limit"
  "$PIP" install mediapipe || { MEDIAPIPE_OK=0; warn "MediaPipe failed to install: hand tracking won't work"; }
fi

# MediaPipe may already have brought an OpenCV. Only add one if it didn't,
# because two OpenCV packages in one environment fight each other.
if ! "$PY" -c "import cv2" 2>/dev/null; then
  "$PIP" install -c "$CONSTRAINTS" opencv-python-headless
fi

# Let "import cam" work from any folder
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$CAMP/lib" > "$SITE/camp.pth"

step "Downloading AI models"
download() {   # url, file, smallest believable size in bytes
  if [[ -s "$2" ]] && (( $(stat -c %s "$2") > $3 )); then
    echo "  already have $(basename "$2")"
    return
  fi
  if curl -fL --retry 3 -o "$2" "$1" && (( $(stat -c %s "$2") > $3 )); then
    echo "  got $(basename "$2")"
  else
    rm -f "$2"
    warn "couldn't download $(basename "$2")"
  fi
}
download "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" \
         "$CAMP/models/hand_landmarker.task" 1000000
download "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
         "$CAMP/models/face_detection_yunet_2023mar.onnx" 100000

step "Setting up VS Code and the terminal"
write_vscode_settings() {
  mkdir -p "$1/.vscode"
  cat > "$1/.vscode/settings.json" <<EOF
{
  "python.defaultInterpreterPath": "$CAMP/.venv/bin/python",
  "python.terminal.activateEnvironment": true,
  "python.analysis.extraPaths": ["$CAMP/lib"],
  "files.exclude": { "**/__pycache__": true },
  "terminal.integrated.cwd": "$1"
}
EOF
}
write_vscode_settings "$CAMP/my_code"
[[ $WITH_SOLUTIONS == 1 ]] && write_vscode_settings "$CAMP/solutions"

if ! grep -q "camp/.venv/bin/activate" "$HOME/.bashrc"; then
  {
    echo ""
    echo "# Pi Vision Camp: use the camp's Python in every terminal"
    echo "source \"$CAMP/.venv/bin/activate\""
  } >> "$HOME/.bashrc"
fi

step "Checking everything works"
"$PY" "$CAMP/check_pi.py" || true

echo
echo "Done! Next:"
echo "  * Log out and back in (or reboot) so camera permissions apply."
echo "  * In VS Code: Remote-SSH -> $USER@$(hostname).local -> Open Folder -> $CAMP/my_code"
[[ $MEDIAPIPE_OK == 0 ]] && warn "Remember: MediaPipe is missing, so p1_rock_paper_scissors won't work."
exit 0
