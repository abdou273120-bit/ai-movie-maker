import asyncio
import base64
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gtts import gTTS
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_DIR = Path(tempfile.gettempdir()) / "movie_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

VOICE_POOL = [
    "ar-DZ-IsmaelNeural",
    "ar-EG-SalmaNeural",
    "ar-SA-HamedNeural",
    "ar-SY-AmanyNeural",
    "ar-EG-ShakirNeural",
    "ar-JO-SanaNeural",
    "ar-IQ-BasselNeural",
    "ar-MA-JamalNeural",
    "ar-TN-HediNeural",
]

IGNORED_TAGS = {
    "scene", "animation", "background", "camera", "lighting",
    "audio", "style", "shot", "duration", "fps", "resolution",
}


class SceneItem(BaseModel):
    id: int = 1
    prompt: str = ""
    duration_sec: int = 8
    image_name: str | None = None
    image_data: str | None = None


class StoryboardPayload(BaseModel):
    title: str = "Untitled Movie"
    fps: int = 24
    resolution: str = "1280x720"
    voice_map: dict[str, str] = {}
    scenes: list[SceneItem]


def parse_lines(prompt: str) -> list[tuple[str, str]]:
    lines = []
    for raw in (prompt or "").splitlines():
        line = raw.strip().lstrip("•-*# ")
        if not line:
            continue
        m = re.match(r"^([^:\n]{1,35})\s*:\s*(.+)$", line)
        if m:
            speaker, text = m.group(1).strip(), m.group(2).strip()
            if speaker.lower() in IGNORED_TAGS:
                continue
            lines.append((speaker, text))

    if not lines and (prompt or "").strip():
        cleaned = re.sub(r"\s+", " ", prompt).strip()
        lines.append(("الراوي", cleaned[:300]))

    return lines


def get_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip()
    return max(0.4, float(out))


def escape_drawtext(text: str) -> str:
    text = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return re.sub(r"\s+", " ", text).strip()


def synth_gtts_sync(text: str, out_mp3: Path) -> bool:
    tts = gTTS(text=text, lang="ar")
    tts.save(str(out_mp3))
    return out_mp3.exists() and out_mp3.stat().st_size > 200


async def synth_with_fallback(
    text: str,
    preferred_voice: str,
    out_mp3: Path,
    errors_out: list[str],
    engine_stats: dict[str, int],
) -> str | None:
    candidates = [preferred_voice] + [v for v in VOICE_POOL if v != preferred_voice]
    for voice in candidates:
        try:
            comm = edge_tts.Communicate(text=text, voice=voice)
            await asyncio.wait_for(comm.save(str(out_mp3)), timeout=20)
            if out_mp3.exists() and out_mp3.stat().st_size > 200:
                engine_stats["edge"] += 1
                return f"edge:{voice}"
        except Exception as e:
            if len(errors_out) < 8:
                errors_out.append(f"edge:{voice} -> {type(e).__name__}: {e}")

    try:
        ok = await asyncio.to_thread(synth_gtts_sync, text, out_mp3)
        if ok:
            engine_stats["gtts"] += 1
            return "gtts:ar"
        if len(errors_out) < 8:
            errors_out.append("gtts:ar -> ملف صوتي فارغ")
    except Exception as e:
        if len(errors_out) < 8:
            errors_out.append(f"gtts:ar -> {type(e).__name__}: {e}")

    return None


def find_font() -> str | None:
    for p in [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return p
    return None


@app.post("/generate")
async def generate_movie(payload: StoryboardPayload):
    if not payload.scenes:
        raise HTTPException(status_code=400, detail="لا توجد مشاهد.")

    job_id = uuid.uuid4().hex[:10]
    work = JOBS_DIR / job_id
    work.mkdir(parents=True, exist_ok=True)

    assigned = {k.strip(): v.strip() for k, v in (payload.voice_map or {}).items() if k and v}
    pool_idx = 0
    tts_stats = {"ok": 0, "fail": 0, "edge": 0, "gtts": 0, "errors": []}

    def pick_voice(speaker: str) -> str:
        nonlocal pool_idx
        if speaker in assigned:
            return assigned[speaker]
        used = set(assigned.values())
        voice = next((v for v in VOICE_POOL if v not in used), None)
        if not voice:
            voice = VOICE_POOL[pool_idx % len(VOICE_POOL)]
            pool_idx += 1
        assigned[speaker] = voice
        return voice

    font_path = find_font()
    fps = max(12, min(30, int(payload.fps or 24)))
    clips = []

    for idx, s in enumerate(payload.scenes, start=1):
        lines = parse_lines(s.prompt)
        part_files = []
        captions = []

        for l_idx, (speaker, text) in enumerate(lines, start=1):
            mp3 = work / f"s{idx:02d}_l{l_idx:02d}.mp3"
            used_engine = await synth_with_fallback(
                text,
                pick_voice(speaker),
                mp3,
                tts_stats["errors"],
                tts_stats,
            )
            if used_engine:
                part_files.append(mp3)
                captions.append(f"{speaker}: {text}")
                tts_stats["ok"] += 1
            else:
                tts_stats["fail"] += 1

        scene_wav = work / f"s{idx:02d}.wav"
        has_audio = False
        if part_files:
            lst = work / f"s{idx:02d}.txt"
            lst.write_text("\n".join(f"file '{p.resolve()}'" for p in part_files), encoding="utf-8")
            subprocess.run([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(lst), "-ar", "44100", "-ac", "2", str(scene_wav)
            ], check=True)
            has_audio = True

        dur = float(max(1, int(s.duration_sec or 8)))
        if has_audio:
            dur = max(dur, get_duration(scene_wav) + 0.3)

        frames = max(1, int(round(dur * fps)))
        vf = []

        if s.image_data and "," in s.image_data:
            header, b64 = s.image_data.split(",", 1)
            ext = ".png" if "png" in header else ".jpg"
            img = work / f"img_{idx:02d}{ext}"
            img.write_bytes(base64.b64decode(b64))
            src = ["-loop", "1", "-i", str(img)]
            vf.append(
                f"scale=1280:720:force_original_aspect_ratio=decrease,"
                f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
                f"zoompan=z='min(zoom+0.0015,1.15)':d={frames}:s=1280x720:fps={fps}"
            )
        else:
            src = ["-f", "lavfi", "-i", f"color=c=0x0b1320:s=1280x720:r={fps}:d={dur}"]

        caption_txt = " | ".join(captions)
        if caption_txt and font_path:
            safe = escape_drawtext(caption_txt[:160])
            vf.append(
                f"drawbox=x=0:y=ih-120:w=iw:h=120:color=black@0.55:t=fill,"
                f"drawtext=fontfile='{font_path}':text='{safe}':fontcolor=white:fontsize=30:x=(w-text_w)/2:y=h-76"
            )

        audio_src = ["-i", str(scene_wav)] if has_audio else ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
        clip = work / f"clip_{idx:02d}.mp4"

        subprocess.run([
            "ffmpeg", "-y", *src, *audio_src,
            "-vf", ",".join(vf) if vf else "null",
            "-t", f"{dur:.2f}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(clip)
        ], check=True)
        clips.append(clip)

    concat_txt = work / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in clips), encoding="utf-8")
    out_mp4 = work / "movie.mp4"

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_txt),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(out_mp4)
    ], check=True)

    return {
        "download_url": f"/download/{job_id}",
        "tts": tts_stats,
        "scenes_parsed": [
            {"scene": i + 1, "lines": parse_lines(sc.prompt)}
            for i, sc in enumerate(payload.scenes)
        ],
    }


@app.get("/download/{job_id}")
def download_movie(job_id: str):
    if not re.fullmatch(r"[a-f0-9]{10}", job_id):
        raise HTTPException(status_code=400, detail="معرف غير صالح.")
    mp4 = JOBS_DIR / job_id / "movie.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="الفيديو غير موجود.")
    return FileResponse(path=str(mp4), media_type="video/mp4", filename="movie.mp4")
