import asyncio
import base64
import hashlib
import os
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

app = FastAPI(title="AI Movie Maker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_DIR = Path(tempfile.gettempdir()) / "movie_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

HF_VIDEO_SPACE = (os.getenv("HF_VIDEO_SPACE") or "").strip()
HF_TOKEN = (os.getenv("HF_TOKEN") or "").strip() or None

ADULT_MALE_VOICES = [
    "ar-SA-HamedNeural",
    "ar-DZ-IsmaelNeural",
    "ar-IQ-BasselNeural",
    "ar-MA-JamalNeural",
    "ar-TN-HediNeural",
    "ar-LB-RamiNeural",
]

ADULT_FEMALE_VOICES = [
    "ar-EG-SalmaNeural",
    "ar-SY-AmanyNeural",
    "ar-JO-SanaNeural",
    "ar-QA-AmalNeural",
]

IGNORED_TAGS = {
    "scene", "animation", "background", "camera", "lighting",
    "audio", "style", "shot", "duration", "fps", "resolution",
    "narrator voice-over", "audio rules",
}

SKIP_PREFIXES = (
    "audio rules",
    "narrator voice-over",
    "lip movement",
    "lip synchronization",
    "no character dialogue",
    "scene:",
    "camera",
    "lighting",
    "background",
    "animation",
    "style",
)

FEMALE_KEYWORDS = (
    "أم", "ام", "جدة", "بنت", "ابنة", "زوجة",
    "امرأة", "فتاة", "راوية", "طفلة", "صغيرة",
    "ليلى", "مريم", "فاطمة", "سارة", "عائشة", "خديجة", "زينب",
)

MALE_KEYWORDS = (
    "أب", "اب", "أبو", "ابو", "شيخ", "راوي",
    "جد", "رجل", "ولد", "غلام", "ملك", "بطل", "ابن",
)

CHILD_HINTS = ("طفل", "طفلة", "ولد", "بنت", "ابنة", "ابن", "صغير", "صغيرة", "غلام")
ELDER_HINTS = ("شيخ", "عجوز", "جد", "جدة", "كبير في السن", "مسن", "مسنة", "هرم")


class SceneItem(BaseModel):
    id: int = 1
    prompt: str = ""
    duration_sec: int = 8
    image_name: str | None = None
    image_data: str | None = None


class StoryboardPayload(BaseModel):
    title: str = "Untitled Movie"
    fps: int = 15
    resolution: str = "1280x720"
    voice_map: dict[str, str] = {}
    scenes: list[SceneItem]


class MergePayload(BaseModel):
    title: str = "Untitled Movie"
    job_ids: list[str]


def split_chunks(text: str, max_len: int = 180) -> list[str]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?؟،؛\n])\s+", text)
    chunks, cur = [], ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_len:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p[:max_len]
    if cur:
        chunks.append(cur)
    return chunks


def extract_voiced_lines(prompt: str) -> list[tuple[str, str]]:
    raw_lines = [ln.strip() for ln in (prompt or "").splitlines() if ln.strip()]
    has_vo = any(
        re.match(r"^\s*\[(?:vo|voice|tts|dialog|dialogue)\]", ln.lstrip("•-*# "), re.I)
        for ln in raw_lines
    )

    lines = []
    for raw in raw_lines:
        line = raw.lstrip("•-*# ").strip()
        low = line.lower()
        if any(low.startswith(p) for p in SKIP_PREFIXES):
            continue

        m_tag = re.match(
            r"^\[(?:vo|voice|tts|dialog|dialogue)\]\s*([^:\n]{1,35})\s*:\s*(.+)$",
            line,
            re.I,
        )
        if m_tag:
            speaker = m_tag.group(1).strip()
            text = m_tag.group(2).strip().strip('"').strip("“”")
            for ch in split_chunks(text):
                lines.append((speaker, ch))
            continue

        if has_vo:
            continue

        m_ar = re.match(r"^([^:\n]{1,35})\s*:\s*(.+)$", line)
        if m_ar:
            speaker = m_ar.group(1).strip()
            text = m_ar.group(2).strip().strip('"').strip("“”")
            if speaker.lower() not in IGNORED_TAGS and re.search(r"[\u0600-\u06FF]", text):
                for ch in split_chunks(text):
                    lines.append((speaker, ch))
            continue

        if re.match(r'^["“].+["”]$', line) and re.search(r"[\u0600-\u06FF]", line):
            clean = line.strip('"').strip("“”").strip()
            for ch in split_chunks(clean):
                lines.append(("الراوي", ch))

    return lines


def normalize_speaker_tokens(speaker: str) -> list[str]:
    s = (speaker or "").strip().lower()
    s = re.sub(r"[^\u0600-\u06FF\s]", " ", s)
    tokens = []
    for tok in s.split():
        tokens.append(tok)
        if tok.startswith("ال") and len(tok) > 3:
            tokens.append(tok[2:])
    return tokens


def infer_gender(speaker: str) -> str:
    tokens = normalize_speaker_tokens(speaker)
    if any(t in FEMALE_KEYWORDS for t in tokens):
        return "female"
    if any(t in MALE_KEYWORDS for t in tokens):
        return "male"
    s = (speaker or "").strip().lower()
    if any(k in s for k in ("أم", "ام", "زوجة", "بنت", "ابنة", "جدة")):
        return "female"
    return "male"


def infer_age_group(speaker: str) -> str:
    tokens = normalize_speaker_tokens(speaker)
    if any(t in ELDER_HINTS for t in tokens):
        return "elder"
    if any(t in CHILD_HINTS for t in tokens):
        return "child"
    return "adult"


def voice_rate(gender: str, age_group: str) -> str:
    if age_group == "child":
        return "+6%"
    if age_group == "elder":
        return "-10%"
    if gender == "female":
        return "-2%"
    return "-3%"


def voice_pitch(gender: str, age_group: str) -> str:
    if age_group == "child":
        return "+18Hz"
    if age_group == "elder":
        return "-12Hz"
    return "+0Hz"


def is_voice_compatible_with_gender(voice: str, gender: str) -> bool:
    v = (voice or "").lower()
    if gender == "female":
        return any(f.lower() == v for f in ADULT_FEMALE_VOICES)
    return any(m.lower() == v for m in ADULT_MALE_VOICES)


def auto_voice_for_speaker(speaker: str, used_voices: set[str]) -> str:
    gender = infer_gender(speaker)
    pool = ADULT_FEMALE_VOICES if gender == "female" else ADULT_MALE_VOICES
    h = int(hashlib.md5(speaker.encode("utf-8")).hexdigest(), 16)
    start = h % len(pool)

    for i in range(len(pool)):
        v = pool[(start + i) % len(pool)]
        if v not in used_voices:
            used_voices.add(v)
            return v

    v = pool[start]
    used_voices.add(v)
    return v


def get_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip()
    return max(0.4, float(out))


def has_audio_stream(path: Path) -> bool:
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0", str(path)
        ], text=True).strip()
        return "audio" in out
    except Exception:
        return False


def escape_drawtext(text: str) -> str:
    text = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return re.sub(r"\s+", " ", text).strip()


def synth_gtts_clean(text: str, out_mp3: Path, gender: str, age_group: str) -> bool:
    raw_mp3 = out_mp3.with_suffix(".raw.mp3")
    gTTS(text=text, lang="ar").save(str(raw_mp3))
    if not raw_mp3.exists() or raw_mp3.stat().st_size <= 200:
        return False

    if gender == "male" and age_group == "elder":
        af = "asetrate=44100*0.85,aresample=44100,atempo=1.176"
    elif gender == "male":
        af = "asetrate=44100*0.88,aresample=44100,atempo=1.136"
    else:
        raw_mp3.replace(out_mp3)
        return out_mp3.exists() and out_mp3.stat().st_size > 200

    subprocess.run([
        "ffmpeg", "-y", "-i", str(raw_mp3),
        "-af", af,
        "-c:a", "libmp3lame", "-q:a", "4", str(out_mp3)
    ], check=True)
    raw_mp3.unlink(missing_ok=True)
    return out_mp3.exists() and out_mp3.stat().st_size > 200


async def synth_line(
    text: str,
    speaker: str,
    voice: str,
    used_voices: set[str],
    out_mp3: Path,
    stats: dict,
) -> tuple[bool, str]:
    gender = infer_gender(speaker)
    age_group = infer_age_group(speaker)
    rate = voice_rate(gender, age_group)
    pitch = voice_pitch(gender, age_group)
    pool = ADULT_FEMALE_VOICES if gender == "female" else ADULT_MALE_VOICES
    candidates = [voice] + [v for v in pool if v != voice]

    for cand in candidates[:3]:
        for attempt_args in (
            {"rate": rate, "pitch": pitch},
            {"rate": rate},
            {},
        ):
            try:
                comm = edge_tts.Communicate(text=text, voice=cand, **attempt_args)
                await asyncio.wait_for(comm.save(str(out_mp3)), timeout=20)
                if out_mp3.exists() and out_mp3.stat().st_size > 200:
                    used_voices.add(cand)
                    stats["edge"] += 1
                    return True, cand
            except Exception as e:
                if len(stats["errors"]) < 5:
                    stats["errors"].append(f"edge:{cand} -> {type(e).__name__}")
                await asyncio.sleep(0.4)

    try:
        ok = await asyncio.to_thread(synth_gtts_clean, text, out_mp3, gender, age_group)
        if ok:
            stats["gtts"] += 1
            return True, f"gtts:{gender}"
    except Exception as e:
        if len(stats["errors"]) < 5:
            stats["errors"].append(f"gtts -> {type(e).__name__}")

    return False, voice


def _try_hf_space_video(img_path: Path, prompt: str, out_mp4: Path) -> bool:
    if not HF_VIDEO_SPACE or not img_path or not img_path.exists():
        return False
    try:
        from gradio_client import Client, handle_file  # type: ignore
    except Exception:
        return False

    try:
        client = Client(HF_VIDEO_SPACE, token=HF_TOKEN)
        result = client.predict(handle_file(str(img_path)), prompt)
        src_file = None
        if isinstance(result, str) and Path(result).exists():
            src_file = Path(result)
        elif isinstance(result, (list, tuple)):
            for item in result:
                if isinstance(item, str) and Path(item).exists():
                    src_file = Path(item)
                    break
        if not src_file:
            return False
        subprocess.run([
            "ffmpeg", "-y", "-i", str(src_file),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
            "-an", str(out_mp4)
        ], check=True)
        return out_mp4.exists() and out_mp4.stat().st_size > 1000
    except Exception:
        return False


async def animate_scene_clip(
    img_path: Path | None,
    prompt: str,
    seg_i: int,
    dur: float,
    fps: int,
    width: int,
    height: int,
    out_raw_video: Path,
    stats: dict,
) -> None:
    if img_path and HF_VIDEO_SPACE:
        ok = await asyncio.to_thread(_try_hf_space_video, img_path, prompt, out_raw_video)
        if ok:
            stats["hf_video"] += 1
            return

    frames = max(1, int(round(dur * fps)))
    n = max(1, frames)
    mode = seg_i % 3
    vf = []

    if img_path:
        src = ["-loop", "1", "-i", str(img_path)]
        if mode == 1:
            z_expr = f"1.0+0.14*(on/{n})"
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        elif mode == 2:
            z_expr = "1.14"
            x_expr = f"(iw-iw/zoom)*({n}-on)/{n}"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            z_expr = f"1.14-0.12*(on/{n})"
            x_expr = f"(iw-iw/zoom)*(on/{n})"
            y_expr = "ih/2-(ih/zoom/2)"

        vf.append(
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={width}x{height}:fps={fps},"
            f"vignette=PI/6"
        )
    else:
        src = ["-f", "lavfi", "-i", f"color=c=0x0b1320:s={width}x{height}:r={fps}:d={dur}"]

    subprocess.run([
        "ffmpeg", "-y", *src,
        "-vf", ",".join(vf) if vf else "null",
        "-t", f"{dur:.2f}",
        "-r", str(fps),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-an", str(out_raw_video)
    ], check=True)
    stats["ffmpeg_motion"] += 1


def find_font() -> str | None:
    for p in [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return p
    return None


def parse_resolution(res_str: str) -> tuple[int, int]:
    m = re.match(r"^(\d{3,4})x(\d{3,4})$", (res_str or "").strip())
    if not m:
        return (1280, 720)
    return (min(1280, max(480, int(m.group(1)))), min(720, max(360, int(m.group(2)))))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "video_provider": "hf_space" if HF_VIDEO_SPACE else "ffmpeg_motion",
    }


@app.post("/generate")
async def generate_movie(payload: StoryboardPayload):
    if not payload.scenes:
        raise HTTPException(status_code=400, detail="لا توجد مشاهد.")

    job_id = uuid.uuid4().hex[:10]
    work = JOBS_DIR / job_id
    work.mkdir(parents=True, exist_ok=True)

    used_voices: set[str] = set()
    speaker_voices: dict[str, str] = {}
    stats = {
        "ok": 0, "fail": 0, "edge": 0, "gtts": 0,
        "hf_video": 0, "ffmpeg_motion": 0, "errors": [],
    }

    font_path = find_font()
    fps = max(12, min(20, int(payload.fps or 15)))
    width, height = parse_resolution(payload.resolution)
    clips = []

    for idx, s in enumerate(payload.scenes, start=1):
        lines = extract_voiced_lines(s.prompt)
        voiced_segments = []

        for l_idx, (speaker, text) in enumerate(lines, start=1):
            gender = infer_gender(speaker)
            mapped = (payload.voice_map or {}).get(speaker)
            if speaker not in speaker_voices:
                if mapped and is_voice_compatible_with_gender(mapped, gender):
                    speaker_voices[speaker] = mapped
                    used_voices.add(mapped)
                else:
                    speaker_voices[speaker] = auto_voice_for_speaker(speaker, used_voices)
            voice = speaker_voices[speaker]

            mp3 = work / f"s{idx:02d}_l{l_idx:02d}.mp3"
            ok, actual_voice = await synth_line(text, speaker, voice, used_voices, mp3, stats)
            if ok:
                speaker_voices[speaker] = actual_voice
                voiced_segments.append((speaker, text, mp3))
                stats["ok"] += 1
            else:
                stats["fail"] += 1

        img_path = None
        if s.image_data and "," in s.image_data:
            header, b64 = s.image_data.split(",", 1)
            ext = ".png" if "png" in header else ".jpg"
            img_path = work / f"img_{idx:02d}{ext}"
            img_path.write_bytes(base64.b64decode(b64))

        sub_clips = []
        if voiced_segments:
            for seg_i, (speaker, text, mp3) in enumerate(voiced_segments, start=1):
                seg_dur = get_duration(mp3) + 0.15
                raw_vid = work / f"s{idx:02d}_raw{seg_i:02d}.mp4"
                await animate_scene_clip(
                    img_path=img_path,
                    prompt=s.prompt,
                    seg_i=seg_i,
                    dur=seg_dur,
                    fps=fps,
                    width=width,
                    height=height,
                    out_raw_video=raw_vid,
                    stats=stats,
                )

                vf = [
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
                ]
                if font_path:
                    safe = escape_drawtext(f"{speaker}: {text}"[:140])
                    vf.append(
                        f"drawbox=x=0:y=ih-110:w=iw:h=110:color=black@0.55:t=fill,"
                        f"drawtext=fontfile='{font_path}':text='{safe}':fontcolor=white:fontsize=28:x=(w-text_w)/2:y=h-70"
                    )

                seg_mp4 = work / f"s{idx:02d}_seg{seg_i:02d}.mp4"
                subprocess.run([
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(raw_vid), "-i", str(mp3),
                    "-vf", ",".join(vf),
                    "-t", f"{seg_dur:.2f}",
                    "-r", str(fps),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                    "-shortest", str(seg_mp4)
                ], check=True)
                sub_clips.append(seg_mp4)

            seg_lst = work / f"s{idx:02d}_segs.txt"
            seg_lst.write_text("\n".join(f"file '{p.resolve()}'" for p in sub_clips), encoding="utf-8")
            clip = work / f"clip_{idx:02d}.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(seg_lst),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                str(clip)
            ], check=True)
            clips.append(clip)
        else:
            dur = float(max(1, int(s.duration_sec or 8)))
            raw_vid = work / f"s{idx:02d}_raw00.mp4"
            await animate_scene_clip(
                img_path=img_path,
                prompt=s.prompt,
                seg_i=0,
                dur=dur,
                fps=fps,
                width=width,
                height=height,
                out_raw_video=raw_vid,
                stats=stats,
            )
            clip = work / f"clip_{idx:02d}.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(raw_vid),
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", f"{dur:.2f}",
                "-r", str(fps),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                "-shortest", str(clip)
            ], check=True)
            clips.append(clip)

    concat_txt = work / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in clips), encoding="utf-8")
    out_mp4 = work / "movie.mp4"

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_txt),
        "-c:v", "copy", "-c:a", "copy",
        str(out_mp4)
    ], check=True)

    return {
        "job_id": job_id,
        "download_url": f"/download/{job_id}",
        "has_audio_stream": has_audio_stream(out_mp4),
        "tts": stats,
        "voice_map_used": speaker_voices,
    }


@app.post("/merge")
def merge_jobs(payload: MergePayload):
    if not payload.job_ids:
        raise HTTPException(status_code=400, detail="لا توجد مقاطع للدمج.")
    inputs = []
    for jid in payload.job_ids:
        if not re.fullmatch(r"[a-f0-9]{10}", jid):
            raise HTTPException(status_code=400, detail=f"معرف غير صالح: {jid}")
        mp4 = JOBS_DIR / jid / "movie.mp4"
        if not mp4.exists():
            raise HTTPException(status_code=404, detail=f"المقطع غير موجود: {jid}")
        inputs.append(mp4)

    merged_id = uuid.uuid4().hex[:10]
    work = JOBS_DIR / merged_id
    work.mkdir(parents=True, exist_ok=True)
    lst = work / "merge.txt"
    lst.write_text("\n".join(f"file '{p.resolve()}'" for p in inputs), encoding="utf-8")
    out_mp4 = work / "movie.mp4"

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(lst),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "25", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(out_mp4)
    ], check=True)

    return {
        "job_id": merged_id,
        "download_url": f"/download/{merged_id}",
        "has_audio_stream": has_audio_stream(out_mp4),
    }


@app.get("/download/{job_id}")
def download_movie(job_id: str):
    if not re.fullmatch(r"[a-f0-9]{10}", job_id):
        raise HTTPException(status_code=400, detail="معرف غير صالح.")
    mp4 = JOBS_DIR / job_id / "movie.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail="الفيديو غير موجود.")
    return FileResponse(path=str(mp4), media_type="video/mp4", filename="movie.mp4")
