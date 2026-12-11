"""Chord Finder web app.  Run:  python app.py   then open http://localhost:8000"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

import chart_pdf
import chords
import sources

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(tempfile.gettempdir(), "chord-finder")
KEEP_SECONDS = 6 * 3600
os.makedirs(WORK, exist_ok=True)

app = FastAPI(title="Chord Finder")
pool = ThreadPoolExecutor(max_workers=2)
jobs: dict[str, dict] = {}
lock = threading.Lock()


def _update(job_id: str, **kw):
    with lock:
        jobs[job_id].update(kw)


def _cleanup():
    cutoff = time.time() - KEEP_SECONDS
    for jid, job in list(jobs.items()):
        if job["created"] < cutoff:
            shutil.rmtree(job["dir"], ignore_errors=True)
            jobs.pop(jid, None)


def _run(job_id: str, text: str | None, upload_path: str | None, upload_name: str | None):
    job = jobs[job_id]
    say = lambda msg: _update(job_id, message=msg)  # noqa: E731
    try:
        if upload_path:
            info = {"path": upload_path, "title": os.path.splitext(upload_name or "Upload")[0],
                    "source": "Uploaded file", "note": None}
        else:
            info = sources.fetch(text or "", job["dir"], say)
        say("Converting audio")
        wav, mp3 = sources.convert(info["path"], job["dir"])
        result = chords.analyze(wav, progress=say)
        result.update(title=info["title"], source=info["source"], note=info["note"],
                      audio_url=f"/api/audio/{job_id}")
        _update(job_id, status="done", message="Done", result=result, mp3=mp3)
    except sources.SourceError as e:
        _update(job_id, status="error", message=str(e))
    except Exception as e:  # unexpected: keep the details in the server log
        traceback.print_exc()
        _update(job_id, status="error", message=f"Something went wrong while analysing: {e}")


@app.post("/api/analyze")
async def analyze(url: str = Form(""), file: UploadFile | None = File(None)):
    _cleanup()
    job_id = uuid.uuid4().hex[:12]
    d = os.path.join(WORK, job_id)
    os.makedirs(d)
    upload_path = None
    if file is not None and file.filename:
        upload_path = os.path.join(d, "source" + os.path.splitext(file.filename)[1].lower())
        with open(upload_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    elif not url.strip():
        raise HTTPException(400, "Paste a link or choose a file.")
    jobs[job_id] = {"status": "working", "message": "Starting", "dir": d, "created": time.time()}
    pool.submit(_run, job_id, url, upload_path, file.filename if file else None)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job (the server may have restarted).")
    return {k: job.get(k) for k in ("status", "message", "result")}


@app.get("/api/audio/{job_id}")
def audio(job_id: str):
    job = jobs.get(job_id)
    if not job or not job.get("mp3"):
        raise HTTPException(404)
    return FileResponse(job["mp3"], media_type="audio/mpeg")


@app.post("/api/pdf")
def pdf(chart: dict = Body(...)):
    if not isinstance(chart.get("rows"), list):
        raise HTTPException(400, "Missing chart rows.")
    data = chart_pdf.render(chart)
    name = re.sub(r"[^A-Za-z0-9\- ]+", "", str(chart.get("title") or "chords"))[:60].strip() or "chords"
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{name} - chords.pdf"'})


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
