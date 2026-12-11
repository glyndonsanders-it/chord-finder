#!/bin/bash
# One-line install for Mac, no unzipping by hand:
#   curl -fsSL https://raw.githubusercontent.com/glyndonsanders-it/chord-finder/main/install.sh | bash
# Downloads Chord Finder, sets it up in ~/Chord Finder, adds Chord Finder.app to Applications,
# opens the folder and starts the app.
set -e
URL="${CF_ZIP_URL:-https://github.com/glyndonsanders-it/chord-finder/archive/refs/heads/main.zip}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "  Downloading Chord Finder..."
if ! curl -fsSL -o "$tmp/cf.zip" "$URL"; then
  echo "  Couldn't download Chord Finder. Check your internet connection (and that the GitHub repository is public)."
  exit 1
fi
unzip -q "$tmp/cf.zip" -d "$tmp"
src="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -1)"
CF_ONE_LINE=1 bash "$src/Install Chord Finder.command" < /dev/tty
