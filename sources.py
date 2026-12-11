"""Turn whatever the user pasted (a link or a song name) into a local audio file.

Supported:
  * YouTube, YouTube Music, SoundCloud, Bandcamp, Vimeo, Facebook ... (anything yt-dlp handles)
  * Spotify / Apple Music / Deezer / Tidal: these stream DRM-protected audio that can't be
    downloaded, so we read the song title + artist from the page and find it on YouTube.
  * OneDrive / SharePoint, Google Drive, Dropbox share links (the file must be shared publicly)
  * Direct links to audio files (.mp3, .wav, .m4a ...)
  * Plain text such as "Way Maker Leeland" -> searched on YouTube
"""
from __future__ import annotations

import base64
import html
import os
import re
import shutil
import subprocess
from typing import Callable, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import requests
import yt_dlp

def _find_ffmpeg() -> str:
    """Use the system ffmpeg if there is one, otherwise the copy bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


FFMPEG = _find_ffmpeg()
UA = "Mozilla/5.0 (compatible; ChordFinder/1.0)"
MAX_SECONDS = 15 * 60
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".webm", ".mp4", ".wma", ".aiff")
STREAMING_ONLY = ("open.spotify.com", "spotify.link", "music.apple.com", "deezer.com", "deezer.page.link",
                  "tidal.com", "music.amazon.")


class SourceError(Exception):
    """A problem the user can fix (private link, unsupported site ...)."""


# ---------------------------------------------------------------- helpers

def _is_url(text: str) -> bool:
    return bool(re.match(r"^https?://", text, re.I))


def _host(url: str) -> str:
    return urlparse(url).netloc.lower()


def _page_meta(url: str) -> dict[str, str]:
    r = requests.get(url, headers={"User-Agent": UA}, timeout=20, allow_redirects=True)
    r.raise_for_status()
    meta = {}
    for prop, content in re.findall(
            r'<meta[^>]+(?:property|name)="([^"]+)"[^>]+content="([^"]*)"', r.text):
        meta.setdefault(prop.lower(), html.unescape(content))
    m = re.search(r"<title>(.*?)</title>", r.text, re.S)
    if m:
        meta.setdefault("title", html.unescape(m.group(1)).strip())
    return meta


def streaming_search_query(url: str) -> str:
    """Build 'Song Artist' from a Spotify / Apple Music / ... page."""
    meta = _page_meta(url)
    title = meta.get("og:title") or meta.get("twitter:title") or meta.get("title", "")
    desc = meta.get("og:description") or meta.get("description", "")
    artist = ""
    if "spotify" in url:
        # og:description looks like "Leeland · Better Word · Song · 2019"
        artist = desc.split("·")[0].strip() if "·" in desc else ""
        artist = re.sub(r"^Listen to .*? on Spotify\.?\s*", "", artist)
    elif "apple.com" in url:
        # og:title looks like "Way Maker by Leeland on Apple Music"
        m = re.match(r"(.+?) by (.+?) on Apple Music", title)
        if m:
            title, artist = m.group(1), m.group(2)
    title = re.sub(r"\s*[|\-–]\s*(Spotify|Apple Music|Deezer|TIDAL).*$", "", title, flags=re.I)
    query = f"{title} {artist}".strip()
    if not query:
        raise SourceError("Couldn't read the song name from that page. Try pasting the song title instead.")
    return query


def cloud_direct_url(url: str) -> Optional[str]:
    """Convert a OneDrive / SharePoint / Google Drive / Dropbox share link to a direct download."""
    host = _host(url)
    if host.endswith("1drv.ms") or "onedrive.live.com" in host:
        token = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
        return f"https://api.onedrive.com/v1.0/shares/u!{token}/root/content"
    if "sharepoint.com" in host:
        p = urlparse(url)
        q = parse_qs(p.query)
        q["download"] = ["1"]
        return urlunparse(p._replace(query=urlencode(q, doseq=True)))
    if "drive.google.com" in host:
        m = re.search(r"/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
        if m:
            return f"https://drive.usercontent.google.com/download?id={m.group(1)}&export=download&confirm=t"
    if "dropbox.com" in host:
        p = urlparse(url)
        q = parse_qs(p.query)
        q.pop("dl", None)
        q["dl"] = ["1"]
        return urlunparse(p._replace(query=urlencode(q, doseq=True)))
    return None


def _download_file(url: str, dest_dir: str) -> tuple[str, str]:
    with requests.get(url, headers={"User-Agent": UA}, stream=True, timeout=30, allow_redirects=True) as r:
        if r.status_code in (401, 403, 404):
            raise SourceError("That file isn't publicly shared. Set the link to 'Anyone with the link can view'.")
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "text/html" in ctype:
            raise SourceError("The link opened a web page, not an audio file. "
                              "Make sure it's shared publicly ('Anyone with the link').")
        name = "download"
        cd = r.headers.get("content-disposition", "")
        m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', cd)
        if m:
            name = requests.utils.unquote(m.group(1))
        path = os.path.join(dest_dir, "source" + (os.path.splitext(name)[1] or ".bin"))
        size = 0
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                size += len(chunk)
                if size > 300 * 1024 * 1024:
                    raise SourceError("That file is larger than 300 MB.")
                f.write(chunk)
    return path, os.path.splitext(name)[0]


def _yt_dlp(target: str, dest_dir: str, say: Callable[[str], None]) -> tuple[str, str, Optional[str]]:
    def hook(d):
        if d.get("status") == "downloading" and d.get("_percent_str"):
            say(f"Downloading audio {d['_percent_str'].strip()}")

    opts = {
        "format": "bestaudio/best",
        "ffmpeg_location": FFMPEG,
        "outtmpl": os.path.join(dest_dir, "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "default_search": "ytsearch1",
        "match_filter": yt_dlp.utils.match_filter_func(f"duration < {MAX_SECONDS}"),
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target, download=True)
    except yt_dlp.utils.DownloadError as e:
        raise SourceError(f"Couldn't get audio from that link: {str(e).replace('ERROR: ', '')[:300]}")
    if info and "entries" in info:
        entries = [e for e in info["entries"] if e]
        if not entries:
            raise SourceError("No matching song found.")
        info = entries[0]
    files = [f for f in os.listdir(dest_dir) if f.startswith("source.")]
    if not files:
        raise SourceError("The download didn't produce an audio file (it may be longer than 15 minutes).")
    title = info.get("title") or "Untitled"
    if info.get("uploader") and info.get("extractor_key", "").lower().startswith("youtube"):
        title = f"{title} — {info['uploader']}"
    yt_id = info.get("id") if str(info.get("extractor_key", "")).lower().startswith("youtube") else None
    return os.path.join(dest_dir, files[0]), title, yt_id


def has_video(src: str) -> bool:
    """True if the file has a real video stream (not just album art)."""
    probe = FFMPEG.replace("ffmpeg", "ffprobe") if "ffprobe" not in FFMPEG else FFMPEG
    if shutil.which(probe) or os.path.exists(probe):
        res = subprocess.run([probe, "-v", "error", "-select_streams", "v", "-show_entries",
                              "stream=codec_name:stream_disposition=attached_pic", "-of", "csv=p=0", src],
                             capture_output=True, text=True)
        return any(line and not line.endswith(",1") for line in res.stdout.splitlines())
    res = subprocess.run([FFMPEG, "-hide_banner", "-i", src], capture_output=True, text=True)
    return any("Video:" in ln and "attached pic" not in ln for ln in res.stderr.splitlines())


def convert(src: str, dest_dir: str) -> tuple[str, str]:
    """Make a mono 22 kHz WAV for analysis and an MP3 for the browser player."""
    wav = os.path.join(dest_dir, "analysis.wav")
    mp3 = os.path.join(dest_dir, "play.mp3")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", src, "-t", str(MAX_SECONDS), "-vn",
           "-ac", "1", "-ar", "22050", wav, "-vn", "-ac", "2", "-b:a", "160k", mp3]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(wav):
        raise SourceError("That file doesn't look like audio or video ffmpeg can read.")
    return wav, mp3


# ---------------------------------------------------------------- entry point

def fetch(text: str, dest_dir: str, say: Callable[[str], None]) -> dict:
    """Return {'path': raw audio, 'title': str, 'source': str, 'note': str|None}."""
    text = text.strip()
    if not text:
        raise SourceError("Paste a link or type a song name.")
    note = None

    if not _is_url(text):
        say(f'Searching YouTube for "{text}"')
        path, title, yt_id = _yt_dlp(f"ytsearch1:{text}", dest_dir, say)
        return {"path": path, "title": title, "source": "YouTube search", "youtube_id": yt_id,
                "note": "Found by search. If it's the wrong version, paste a direct link instead."}

    host = _host(text)

    if any(s in host for s in STREAMING_ONLY):
        say("Reading song details from the streaming page")
        query = streaming_search_query(text)
        say(f'Finding "{query}" on YouTube')
        path, title, yt_id = _yt_dlp(f"ytsearch1:{query} audio", dest_dir, say)
        note = (f'Spotify/Apple Music audio can\'t be downloaded, so we analysed the YouTube match for '
                f'"{query}". If it\'s a different version (live, other key), paste a YouTube link instead.')
        return {"path": path, "title": title, "source": "Streaming → YouTube match", "youtube_id": yt_id, "note": note}

    direct = cloud_direct_url(text)
    if direct:
        say("Downloading from cloud storage")
        try:
            path, title = _download_file(direct, dest_dir)
        except SourceError:
            if "1drv.ms" in host or "onedrive" in host:  # second route for OneDrive personal links
                alt = text + ("&" if "?" in text else "?") + "download=1"
                path, title = _download_file(alt, dest_dir)
            else:
                raise
        return {"path": path, "title": title or "Cloud file", "source": "Cloud file", "note": None}

    if urlparse(text).path.lower().endswith(AUDIO_EXT):
        say("Downloading audio file")
        path, title = _download_file(text, dest_dir)
        return {"path": path, "title": title, "source": "Audio file", "note": None}

    say("Fetching audio")
    try:
        path, title, yt_id = _yt_dlp(text, dest_dir, say)
        return {"path": path, "title": title, "source": host, "youtube_id": yt_id, "note": None}
    except SourceError as first:
        # Unknown site: try to read a song name from the page and search for it.
        try:
            meta = _page_meta(text)
            query = meta.get("og:title") or meta.get("title")
        except Exception:
            query = None
        if not query:
            raise first
        say(f'Finding "{query}" on YouTube')
        path, title, yt_id = _yt_dlp(f"ytsearch1:{query}", dest_dir, say)
        return {"path": path, "title": title, "source": "Page title → YouTube match", "youtube_id": yt_id,
                "note": f'Couldn\'t play that page directly, so we analysed the YouTube match for "{query}".'}
