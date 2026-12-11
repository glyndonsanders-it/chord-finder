#!/bin/bash
# Double-click this file on a Mac to start Chord Finder.
# The first time, it downloads what it needs (a few minutes). After that it starts in seconds.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:$PATH"

echo ""
echo "  Chord Finder"
echo "  ------------"
echo ""

fail() {
  echo ""
  echo "  Something went wrong: $1"
  echo "  Copy the text in this window and send it to Claude for help."
  echo ""
  read -r -p "  Press Return to close this window. " _
  exit 1
}

# 0. Get the newest version from GitHub (skipped quietly if offline or not available)
UPDATE_URL="${CF_UPDATE_URL:-https://github.com/glyndonsanders-it/chord-finder/archive/refs/heads/main.zip}"
if [ -z "$CF_UPDATED" ] && [ -z "$CF_NO_UPDATE" ]; then
  tmp="$(mktemp -d)"
  if curl -fsSL --max-time 30 -o "$tmp/latest.zip" "$UPDATE_URL" 2>/dev/null && unzip -q "$tmp/latest.zip" -d "$tmp/x" 2>/dev/null; then
    src="$(find "$tmp/x" -mindepth 1 -maxdepth 1 -type d | head -1)"
    cur="$(cat VERSION 2>/dev/null || echo 0)"
    new="$(cat "$src/VERSION" 2>/dev/null || echo 0)"
    if [ "$new" -gt "$cur" ] 2>/dev/null; then
      echo "  Updating Chord Finder to version $new..."
      cp -R "$src"/. ./ && chmod +x ./*.command 2>/dev/null
      rm -rf "$tmp"
      CF_UPDATED=1 exec bash "./Start Chord Finder.command"
    fi
  fi
  rm -rf "$tmp"
fi

# 1. uv: a small tool that installs the right Python and the app's libraries
if ! command -v uv >/dev/null 2>&1; then
  echo "  First run: installing the setup tool (uv)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null || fail "couldn't download the setup tool. Check your internet connection."
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Python + libraries (only slow the first time)
if [ ! -x .venv/bin/python ]; then
  echo "  First run: installing Python (about 1 minute)..."
  uv venv --python 3.12 .venv >/dev/null 2>&1 || fail "couldn't install Python."
fi
echo "  Checking the app's libraries (the first time takes a few minutes)..."
uv pip install --python .venv/bin/python -q -r requirements.txt || fail "couldn't install the app's libraries."
uv pip install --python .venv/bin/python -q -U yt-dlp >/dev/null 2>&1   # YouTube changes often

# 3. Start the app and open it in the browser
PORT="${PORT:-8000}"
if lsof -i ":$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "  Chord Finder is already running."
  open "http://localhost:$PORT" 2>/dev/null
  exit 0
fi
echo ""
echo "  Starting... your browser will open at http://localhost:$PORT"
echo "  Keep this window open while you use Chord Finder. Close it to stop the app."
echo ""
( sleep 4; command -v open >/dev/null && open "http://localhost:$PORT" ) &
.venv/bin/python app.py || fail "the app stopped unexpectedly."
