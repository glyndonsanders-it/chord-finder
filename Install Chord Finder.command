#!/bin/bash
# Double-click once. It sets Chord Finder up permanently:
#   ~/Chord Finder            the app's folder (it updates itself from GitHub every time it starts)
#   /Applications/Chord Finder.app   start it from Launchpad, Spotlight or the Dock
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="${CF_INSTALL_DIR:-$HOME/Chord Finder}"
APPS="${CF_APPS_DIR:-/Applications}"
[ -w "$APPS" ] || APPS="$HOME/Applications"

echo ""
echo "  Installing Chord Finder"
echo "  -----------------------"

mkdir -p "$DEST" || { echo "  Couldn't create $DEST"; read -r -p "  Press Return to close. " _; exit 1; }
if [ "$SRC" != "$DEST" ]; then
  # copy everything except the Python setup (that is made fresh in the new folder)
  (cd "$SRC" && find . -mindepth 1 -maxdepth 1 ! -name .venv ! -name .git -exec cp -R {} "$DEST"/ \;)
fi
chmod +x "$DEST"/*.command 2>/dev/null
xattr -dr com.apple.quarantine "$DEST" 2>/dev/null   # files are now trusted locally, no more security prompts
echo "  Folder:  $DEST"

# A small app that opens the starter in Terminal
mkdir -p "$APPS"
APP="$APPS/Chord Finder.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Chord Finder</string>
  <key>CFBundleDisplayName</key><string>Chord Finder</string>
  <key>CFBundleIdentifier</key><string>local.chordfinder.launcher</string>
  <key>CFBundleExecutable</key><string>launch</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>1</string>
</dict></plist>
PLIST
cat > "$APP/Contents/MacOS/launch" <<LAUNCH
#!/bin/bash
open -a Terminal "$DEST/Start Chord Finder.command"
LAUNCH
chmod +x "$APP/Contents/MacOS/launch"
echo "  App:     $APP"
echo ""
echo "  Done. From now on, start Chord Finder from Launchpad or Spotlight (search \"Chord Finder\")."
[ -z "$CF_ONE_LINE" ] && echo "  You can delete the downloaded ZIP and the unzipped folder."
echo ""

command -v open >/dev/null && open "$DEST"
if [ -z "$CF_NO_START" ]; then
  echo "  Starting it for the first time now..."
  cd "$DEST" && exec bash "./Start Chord Finder.command"
fi
