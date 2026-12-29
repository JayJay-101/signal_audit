"""YouTube listing/downloading (yt-dlp) and local-file intake, plus ffmpeg helpers."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

from config import IST, Config


def _ydl(cfg: Config, **opts):
    import yt_dlp
    base = {"quiet": True, "no_warnings": True, "noprogress": True}
    if cfg.cookies_file:
        base["cookiefile"] = cfg.cookies_file
    return yt_dlp.YoutubeDL({**base, **opts})


def video_info(cfg: Config, url: str) -> dict:
    with _ydl(cfg) as ydl:
        info = ydl.extract_info(url, download=False)
    ts = info.get("release_timestamp") or info.get("timestamp")
    trade_date = datetime.fromtimestamp(ts, IST).date().isoformat() if ts else None
    return {"video_id": info["id"], "url": f"https://www.youtube.com/watch?v={info['id']}",
            "title": info.get("title", ""), "trade_date": trade_date,
            "duration_s": info.get("duration"), "live_status": info.get("live_status")}


def list_completed_streams(cfg: Config, channel_streams_url: str, count: int) -> list[dict]:
    """Newest first (tab order). Upcoming/live/processing streams are skipped."""
    with _ydl(cfg, extract_flat="in_playlist") as ydl:
        listing = ydl.extract_info(channel_streams_url, download=False)
    out = []
    for entry in listing.get("entries", []):
        if len(out) >= count:
            break
        if entry.get("live_status") in ("is_upcoming", "is_live", "post_live"):
            continue
        info = video_info(cfg, entry["url"])
        if info["live_status"] == "was_live":
            out.append(info)
    return out


def download(cfg: Config, url: str, video_id: str, height: int | None = None,
             section: tuple[float, float] | None = None) -> dict:
    """Separate audio and video files. section=(start_s, end_s) downloads only that part."""
    height = height or cfg.video_height
    directory = Path(cfg.media_dir) / video_id
    directory.mkdir(parents=True, exist_ok=True)
    extra = {}
    if section:
        from yt_dlp.utils import download_range_func
        extra["download_ranges"] = download_range_func(None, [section])
    paths = {}
    wanted = {"audio": "bestaudio/best",
              # H.264 first: decodes faster than AV1 and avoids an ffmpeg 6.1 crash on clipped AV1
              "video": f"bestvideo[height<={height}][vcodec^=avc1]/bestvideo[height<={height}]/best[height<={height}]"}
    for kind, fmt in wanted.items():
        stem = f"{kind}{height if kind == 'video' else ''}{'_part' if section else ''}"
        opts = {"format": fmt, "outtmpl": str(directory / f"{stem}.%(ext)s"), **extra}
        with _ydl(cfg, **opts) as ydl:
            info = ydl.extract_info(url, download=True)
        paths[kind] = info["requested_downloads"][0]["filepath"]
    return paths


def probe_media(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", path], capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    fps = 30.0
    if video:
        num, den = video.get("avg_frame_rate", "30/1").split("/")
        fps = float(num) / float(den) if float(den) and float(num) else 30.0
    return {"duration_s": float(data["format"]["duration"]), "fps": fps,
            "width": video["width"] if video else 0, "height": video["height"] if video else 0}


def local_meta(path: str, video_id: str | None, title: str | None, trade_date: str,
               url: str = "") -> dict:
    """For files the user uploaded to Drive when YouTube blocks Colab."""
    video_id = video_id or hashlib.sha1(Path(path).name.encode()).hexdigest()[:11]
    return {"video_id": video_id, "url": url, "title": title or Path(path).stem,
            "trade_date": trade_date, "duration_s": probe_media(path)["duration_s"],
            "live_status": "local"}


def extract_wav(source: str, target: Path, start_s: float, duration_s: float) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start_s), "-i", source,
                    "-t", str(duration_s), "-vn", "-ac", "1", "-ar", "16000", str(target)], check=True)
