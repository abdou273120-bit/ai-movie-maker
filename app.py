import base64
import io
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

try:
    from gradio_client import Client, handle_file
except Exception:
    Client = None
    handle_file = None

APP_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(os.environ.get("WORK_DIR", "/tmp/movie_jobs"))
WORK_DIR.mkdir(parents=True, exist_ok=True)

HF_VIDEO_SPACE = os.environ.get("HF_VIDEO_SPACE", "").strip()
HF_IMAGE_SPACE = os.environ.get("HF_IMAGE_SPACE", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

app = FastAPI(title="AI Movie Maker API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
FEMALE_KEYWORDS = {
    "أم", "ام", "جدة", "بنت", "ابنة", "زوجة",
    "امرأة", "فتاة", "راوية", "طفلة", "صغيرة",
    "ليلى", "مريم", "فاطمة", "سارة", "عائشة", "خديجة", "زينب",
}
MALE_KEYWORDS = {
    "أب", "اب", "أبو", "ابو", "شيخ", "راوي",
    "جد", "رجل", "ولد", "غلام", "ملك", "بطل", "ابن",
}
IGNORED_TAGS = {
    "scene", "animation", "background", "camera", "lighting",
    "audio", "style", "shot", "duration", "fps", "resolution",
    "narrator voice-over", "audio rules",
}
SKIP_PREFIXES = (
    "audio rules", "narrator voice-over", "lip movement",
    "lip synchronization", "no character dialogue", "scene:",
    "camera", "lighting", "background", "animation", "style",
)


class SceneIn(BaseModel):
    id: Optional[int] = None
    prompt: str = ""
    duration_sec: float = 8.0
    image_name: Optional[str] = None
    image_data: Optional[str] = None


class GenerateReq(BaseModel):
    title: str = "Untitled"
    fps: int = 15
    resolution: str = "1280x720"
    voice_map: Dict[str, str] = {}
    scenes: List[SceneIn]


class MergeReq(BaseModel):
    title: str = "Untitled"
    job_ids: List[str]


def infer_gender(speaker: str) -> str:
    clean = re.sub(r"[^\u0600-\u06FF\s]", " ", (speaker or "").strip().lower())
    tokens: List[str] = []
    for tok in clean.split():
        tokens.append(tok)
        if tok.startswith("ال") and len(tok) > 3:
            tokens.append(tok[2:])
    if any(t in FEMALE_KEYWORDS for t in tokens):
        return "female"
    if any(t in MALE_KEYWORDS for t in tokens):
        return "male"
    return "male"


def infer_pitch_hz(speaker: str) -> str:
    low = (speaker or "").strip().lower()
    if any(k in low for k in ("ولد", "طفل", "صغير", "غلام", "ابن", "بنت", "طفلة")):
        return "+18%"
    if infer_gender(speaker) == "female":
        return "+4%"
    return "+0%"


def parse_vo_lines(prompt: str) -> List[Dict[str, str]]:
    raw_lines = [ln.strip() for ln in (prompt or "").splitlines() if ln.strip()]
    cleaned = [re.sub(r"^[•\-*# ]+", "", ln).strip() for ln in raw_lines]
    has_vo = any(re.match(r"^\[(?:vo|voice|tts|dialog|dialogue)\]", ln, re.I) for ln in cleaned)
    items: List[Dict[str, str]] = []

    for ln in cleaned:
        low = ln.lower()
        if any(low.startswith(p) for p in SKIP_PREFIXES):
            continue

        m_tag = re.match(r"^\[(?:vo|voice|tts|dialog|dialogue)\]\s*([^:\n]{1,35})\s*:\s*(.+)$", ln, re.I)
        if m_tag:
            speaker = m_tag.group(1).strip()
            text = m_tag.group(2).strip().strip('"“”')
            if text:
                items.append({"speaker": speaker, "text": text})
            continue

        if has_vo:
            continue

        m_ar = re.match(r"^([^:\n]{1,35})\s*:\s*(.+)$", ln)
        if m_ar:
            speaker = m_ar.group(1).strip()
            text = m_ar.group(2).strip().strip('"“”')
            if speaker.lower() not in IGNORED_TAGS and re.search(r"[\u0600-\u06FF]", text):
                items.append({"speaker": speaker, "text": text})
            continue

        if re.match(r'^["“].+["”]$', ln) and re.search(r"[\u0600-\u06FF]", ln):
            items.append({"speaker": "الراوي", "text": ln.strip('"“”')})

    return items


def extract_visual_prompt(prompt: str) -> str:
    lines = []
    for ln in (prompt or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^\[?(?:vo|voice|tts|dialog|dialogue)\]?", s, re.I):
            continue
        if s.lower().startswith("audio rules"):
            continue
        lines.append(s)
    return " ".join(lines).strip() or "Cinematic film scene, warm lighting, high detail"


def pick_voice(speaker: str, voice_map: Dict[str, str], used: set) -> str:
    if speaker in voice_map and voice_map[speaker]:
        return voice_map[speaker]
    pool = ADULT_FEMALE_VOICES if infer_gender(speaker) == "female" else ADULT_MALE_VOICES
    idx = sum(ord(c) for c in speaker) % len(pool)
    for i in range(len(pool)):
        v = pool[(idx + i) % len(pool)]
        if v not in used:
            used.add(v)
            return v
    return pool[idx]


def save_base64_image(image_data: Optional[str], out_path: Path) -> bool:
    if not image_data:
        return False
    raw = image_data.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=False)
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img.save(out_path, format="JPEG", quality=90)
        return out_path.exists() and out_path.stat().st_size > 0
    except Exception:
        return False


def try_hf_image_from_prompt(prompt: str, out_path: Path, errors: List[str]) -> bool:
    if not HF_IMAGE_SPACE or Client is None or handle_file is None:
        return False
    try:
        kwargs: Dict[str, Any] = {}
        if HF_TOKEN:
            kwargs["token"] = HF_TOKEN
        client = Client(HF_IMAGE_SPACE, **kwargs)
        res = client.predict(extract_visual_prompt(prompt))
        cand = res[0] if isinstance(res, (list, tuple)) and res else res
        if isinstance(cand, dict):
            cand = cand.get("path") or cand.get("url")
        if cand and Path(str(cand)).exists():
            shutil.copyfile(str(cand), out_path)
            return out_path.exists() and out_path.stat().st_size > 0
    except Exception as e:
        errors.append(f"hf_image:{type(e).__name__}:{str(e)[:120]}")
    return False


def make_fallback_image(prompt: str, size: tuple, out_path: Path) -> None:
    w, h = size
    img = Image.new("RGB", (w, h), (11, 19, 32))
    draw = ImageDraw.Draw(img)
    txt = extract_visual_prompt(prompt)[:90]
    draw.text((40, h // 2 - 15), txt, fill=(148, 163, 184))
    img.save(out_path, format="JPEG", quality=88)


def find_arabic_font() -> Optional[str]:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def reshape_ar(text: str) -> str:
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


def render_subtitle_png(speaker: str, text: str, width: int, out_png: Path) -> None:
    img = Image.new("RGBA", (width, 150), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_path = find_arabic_font()
    font = ImageFont.truetype(font_path, 34) if font_path else ImageFont.load_default()

    label = reshape_ar(f"{speaker}: {text}")
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 28, 14
    box_w = min(width - 40, tw + pad_x * 2)
    box_h = th + pad_y * 2
    x0 = (width - box_w) // 2
    y0 = 150 - box_h - 16

    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=14, fill=(6, 12, 22, 210))
    tx = x0 + (box_w - tw) // 2
    ty = y0 + (box_h - th) // 2
    draw.text((tx, ty), label, font=font, fill=(248, 250, 252, 255))
    img.save(out_png)


async def synth_tts(text: str, voice: str, pitch: str, out_mp3: Path, stats: Dict[str, Any]) -> bool:
    try:
        comm = edge_tts.Communicate(text=text, voice=voice, pitch=pitch)
        await comm.save(str(out_mp3))
        if out_mp3.exists() and out_mp3.stat().st_size > 0:
            stats["edge"] += 1
            return True
    except Exception as e:
        stats["errors"].append(f"edge:{type(e).__name__}:{str(e)[:100]}")

    try:
        tts = gTTS(text=text, lang="ar")
        tts.save(str(out_mp3))
        if out_mp3.exists() and out_mp3.stat().st_size > 0:
            stats["gtts"] += 1
            return True
    except Exception as e:
        stats["errors"].append(f"gtts:{type(e).__name__}:{str(e)[:100]}")

    stats["fail"] += 1
    return False


def probe_duration(media_path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(media_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return max(0.5, float(out))
    except Exception:
        return 3.0


def run_cmd(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-300:])


def try_hf_video(img_path: Path, prompt: str, out_mp4: Path, stats: Dict[str, Any]) -> bool:
    if not HF_VIDEO_SPACE or Client is None or handle_file is None:
        return False
    try:
        kwargs: Dict[str, Any] = {}
        if HF_TOKEN:
            kwargs["token"] = HF_TOKEN
        client = Client(HF_VIDEO_SPACE, **kwargs)
        res = client.predict(handle_file(str(img_path)), extract_visual_prompt(prompt))
        cand = res[0] if isinstance(res, (list, tuple)) and res else res
        if isinstance(cand, dict):
            cand = cand.get("video") or cand.get("path") or cand.get("url")
        if cand and Path(str(cand)).exists():
            shutil.copyfile(str(cand), out_mp4)
            stats["hf_video"] += 1
            return True
        stats["errors"].append(f"hf_video:unexpected_output:{str(cand)[:80]}")
    except Exception as e:
        stats["errors"].append(f"hf_video:{type(e).__name__}:{str(e)[:130]}")
    return False


def make_motion_clip(img_path: Path, duration: float, fps: int, size: tuple, motion_mode: str, out_mp4: Path, stats: Dict[str, Any]) -> None:
    w, h = size
    frames = max(1, int(round(duration * fps)))
    if motion_mode == "sky_pan":
        vf = (
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},"
            f"zoompan=z='1.12-0.08*on/{frames}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-on/{frames})':d={frames}:s={w}x{h}:fps={fps},"
            f"eq=brightness=0.04:saturation=1.1,format=yuv420p"
        )
    else:
        vf = (
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},"
            f"zoompan=z='min(zoom+0.0012,1.10)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={w}x{h}:fps={fps},"
            f"format=yuv420p"
        )
    run_cmd([
        "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
        "-vf", vf, "-t", f"{duration:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4),
    ])
    stats["ffmpeg_motion"] += 1


@app.get("/health")
def health() -> Dict[str, str]:
    provider = "hf_space" if HF_VIDEO_SPACE else "ffmpeg_motion"
    return {"status": "ok", "video_provider": provider}


@app.post("/generate")
async def generate_movie(req: GenerateReq) -> Dict[str, Any]:
    if not req.scenes:
        raise HTTPException(status_code=400, detail="No scenes provided.")

    try:
        w, h = [int(x) for x in req.resolution.lower().split("x", 1)]
    except Exception:
        w, h = 1280, 720
    fps = max(10, min(30, int(req.fps or 15)))

    job_id = uuid.uuid4().hex[:12]
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "edge": 0,
        "gtts": 0,
        "fail": 0,
        "hf_video": 0,
        "ffmpeg_motion": 0,
        "hf_image": 0,
        "errors": [],
    }
    used_voices = set()
    clip_paths: List[Path] = []

    for idx, sc in enumerate(req.scenes):
        img_path = job_dir / f"scene_{idx}.jpg"
        has_img = save_base64_image(sc.image_data, img_path)
        if not has_img:
            has_img = try_hf_image_from_prompt(sc.prompt, img_path, stats["errors"])
            if has_img:
                stats["hf_image"] += 1
        if not has_img:
            make_fallback_image(sc.prompt, (w, h), img_path)

        vo_lines = parse_vo_lines(sc.prompt)
        if not vo_lines:
            dur = max(1.0, float(sc.duration_sec or 6.0))
            base_mp4 = job_dir / f"base_{idx}.mp4"
            if not try_hf_video(img_path, sc.prompt, base_mp4, stats):
                make_motion_clip(img_path, dur, fps, (w, h), "default", base_mp4, stats)
            final_seg = job_dir / f"seg_{idx}_0.mp4"
            run_cmd([
                "ffmpeg", "-y", "-i", str(base_mp4),
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", f"{dur:.2f}", "-c:v", "copy", "-c:a", "aac", "-shortest", str(final_seg),
            ])
            clip_paths.append(final_seg)
            continue

        for l_idx, item in enumerate(vo_lines):
            speaker = item["speaker"]
            text = item["text"]
            voice = pick_voice(speaker, req.voice_map, used_voices)
            pitch = infer_pitch_hz(speaker)
            mp3_path = job_dir / f"vo_{idx}_{l_idx}.mp3"
            ok_tts = await synth_tts(text, voice, pitch, mp3_path, stats)
            if not ok_tts:
                dur = 3.0
                wav_path = job_dir / f"sil_{idx}_{l_idx}.wav"
                run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo", "-t", f"{dur:.2f}", str(wav_path)])
                audio_src = wav_path
            else:
                dur = probe_duration(mp3_path) + 0.25
                audio_src = mp3_path

            motion_mode = "sky_pan" if re.search(r"سماء|نجوم|star|sky|look up", text + " " + sc.prompt, re.I) else "default"
            seg_video = job_dir / f"motion_{idx}_{l_idx}.mp4"
            if not try_hf_video(img_path, f"{sc.prompt}. {text}", seg_video, stats):
                make_motion_clip(img_path, dur, fps, (w, h), motion_mode, seg_video, stats)

            sub_png = job_dir / f"sub_{idx}_{l_idx}.png"
            render_subtitle_png(speaker, text, w, sub_png)

            out_seg = job_dir / f"seg_{idx}_{l_idx}.mp4"
            run_cmd([
                "ffmpeg", "-y",
                "-i", str(seg_video),
                "-i", str(sub_png),
                "-i", str(audio_src),
                "-filter_complex", "[0:v][1:v]overlay=0:H-h[v]",
                "-map", "[v]", "-map", "2:a",
                "-t", f"{dur:.2f}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest", str(out_seg),
            ])
            clip_paths.append(out_seg)

    final_mp4 = job_dir / "output.mp4"
    if len(clip_paths) == 1:
        shutil.copyfile(clip_paths[0], final_mp4)
    else:
        concat_txt = job_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in clip_paths), encoding="utf-8")
        run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(final_mp4)])

    return {
        "job_id": job_id,
        "download_url": f"/download/{job_id}",
        "tts": stats,
        "voice_map_used": req.voice_map,
    }


@app.post("/merge")
def merge_jobs(req: MergeReq) -> Dict[str, Any]:
    if not req.job_ids:
        raise HTTPException(status_code=400, detail="No job_ids provided.")
    inputs = [WORK_DIR / jid / "output.mp4" for jid in req.job_ids]
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        raise HTTPException(status_code=404, detail=f"Missing jobs: {missing}")

    merge_id = f"merge_{uuid.uuid4().hex[:10]}"
    out_dir = WORK_DIR / merge_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "output.mp4"

    concat_txt = out_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in inputs), encoding="utf-8")
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(out_mp4)])

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(out_mp4)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    has_audio = bool(probe.stdout.strip())
    return {
        "job_id": merge_id,
        "download_url": f"/download/{merge_id}",
        "has_audio_stream": has_audio,
    }


@app.get("/download/{job_id}")
def download_job(job_id: str) -> FileResponse:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
    out_mp4 = WORK_DIR / safe_id / "output.mp4"
    if not out_mp4.exists():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(path=str(out_mp4), media_type="video/mp4", filename=f"{safe_id}.mp4")
