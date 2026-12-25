import base64
import io
import os
import random
import re
import shutil
import subprocess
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
FONTS_DIR = Path(os.environ.get("FONTS_DIR", "/tmp/fonts"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
FONTS_DIR.mkdir(parents=True, exist_ok=True)

HF_T2V_SPACE = os.environ.get("HF_T2V_SPACE", "").strip()
HF_T2V_API = os.environ.get("HF_T2V_API", "").strip()
HF_VIDEO_SPACE = os.environ.get("HF_VIDEO_SPACE", "").strip()
HF_VIDEO_API = os.environ.get("HF_VIDEO_API", "").strip()
HF_IMAGE_SPACE = os.environ.get("HF_IMAGE_SPACE", "").strip()
HF_IMAGE_API = os.environ.get("HF_IMAGE_API", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
ENABLE_SUBTITLES = os.environ.get("ENABLE_SUBTITLES", "false").strip().lower() in ("1", "true", "yes", "on")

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
        return "+35Hz"
    if infer_gender(speaker) == "female":
        return "+10Hz"
    return "+0Hz"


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


def build_line_visual_prompt(scene_prompt: str, line_text: str) -> str:
    base = extract_visual_prompt(scene_prompt)
    cues: List[str] = []
    if re.search(r"ماء|إبريق|كأس|water|drink", line_text, re.I):
        cues.append("same exact room and same low wooden table, mother placing a clay pitcher and cool water cups in front of the family")
    if re.search(r"سماء|نجوم|star|sky|look up|انظر", line_text, re.I):
        cues.append("family looking up then camera tilts smoothly to a clear night sky full of stars")
    if cues:
        return f"{base}. Action: {'; '.join(cues)}"
    return base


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


def make_hf_client(space_id: str) -> Any:
    kwargs: Dict[str, Any] = {}
    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN
    return Client(space_id, **kwargs)


def resolve_api_names(client: Any, configured: str) -> List[Optional[str]]:
    names: List[Optional[str]] = []
    if configured:
        names.append(configured if configured.startswith("/") else f"/{configured}")
    try:
        info = client.view_api(return_format="dict")
        named = list((info or {}).get("named_endpoints", {}).keys())
        for ep in named:
            if ep not in names:
                names.append(ep)
    except Exception:
        pass
    if not names:
        names.append(None)
    return names


def extract_media_path(res: Any, keys: tuple) -> Optional[str]:
    cand = res[0] if isinstance(res, (list, tuple)) and res else res
    if isinstance(cand, dict):
        for k in (*keys, "value"):
            if cand.get(k):
                cand = cand[k]
                break
    if isinstance(cand, dict):
        cand = cand.get("path") or cand.get("url") or cand.get("value")
    if cand and Path(str(cand)).exists():
        return str(cand)
    return None


def predict_with_endpoints(client: Any, api_candidates: List[Optional[str]], arg_sets: List[tuple]) -> Any:
    last_err: Optional[Exception] = None
    for api_name in api_candidates:
        for args in arg_sets:
            try:
                if api_name:
                    return client.predict(*args, api_name=api_name)
                return client.predict(*args)
            except Exception as e:
                last_err = e
    if last_err is not None:
        raise last_err
    raise RuntimeError("No Gradio endpoint succeeded")


def is_quota_error(msg: str) -> bool:
    low = (msg or "").lower()
    return any(k in low for k in ("zerogpu", "exceeded", "quota", "limit", "rate limit", "429"))


def try_hf_t2v(
    prompt: str,
    duration_sec: float,
    size: tuple,
    out_mp4: Path,
    stats: Dict[str, Any],
    runtime_state: Dict[str, Any],
) -> bool:
    if not HF_T2V_SPACE or Client is None or runtime_state.get("t2v_disabled"):
        return False
    w, h = size
    aspect = "9:16 (480x832)" if h > w else "16:9 (832x480)"
    dur = max(2.0, min(6.0, round(duration_sec, 1)))
    vis_prompt = extract_visual_prompt(prompt)
    try:
        client = make_hf_client(HF_T2V_SPACE)
        endpoints = resolve_api_names(client, HF_T2V_API)
        arg_sets = [
            (vis_prompt, aspect, dur),
            (vis_prompt, aspect),
            (vis_prompt,),
        ]
        res = predict_with_endpoints(client, endpoints, arg_sets)
        media_path = extract_media_path(res, ("video", "path", "url"))
        if media_path:
            shutil.copyfile(media_path, out_mp4)
            stats["hf_t2v"] += 1
            return True
        stats["errors"].append(f"hf_t2v:unexpected_output:{str(res)[:80]}")
    except Exception as e:
        err_txt = f"{type(e).__name__}:{str(e)[:130]}"
        stats["errors"].append(f"hf_t2v:{err_txt}")
        if is_quota_error(err_txt):
            runtime_state["t2v_disabled"] = True
    return False


def try_hf_image_from_prompt(prompt: str, out_path: Path, errors: List[str]) -> bool:
    if not HF_IMAGE_SPACE or Client is None:
        return False
    try:
        client = make_hf_client(HF_IMAGE_SPACE)
        endpoints = resolve_api_names(client, HF_IMAGE_API)
        res = predict_with_endpoints(client, endpoints, [(extract_visual_prompt(prompt),)])
        media_path = extract_media_path(res, ("image", "path", "url"))
        if media_path:
            shutil.copyfile(media_path, out_path)
            return out_path.exists() and out_path.stat().st_size > 0
        errors.append(f"hf_image:unexpected_output:{str(res)[:80]}")
    except Exception as e:
        errors.append(f"hf_image:{type(e).__name__}:{str(e)[:120]}")
    return False


def make_fallback_image(prompt: str, size: tuple, out_path: Path) -> None:
    w, h = size
    low = (prompt or "").lower()
    is_sky = any(k in low for k in ("سماء", "نجوم", "star", "sky", "nebula", "night sky"))

    img = Image.new("RGB", (w, h), (8, 12, 24))
    draw = ImageDraw.Draw(img)

    if is_sky:
        for y in range(h):
            t = y / max(1, h - 1)
            r = int(8 + 14 * t)
            g = int(12 + 24 * t)
            b = int(34 + 44 * t)
            draw.line([(0, y), (w, y)], fill=(r, g, b))
        rng = random.Random(42)
        for _ in range(140):
            sx = rng.randint(0, w - 1)
            sy = rng.randint(0, int(h * 0.85))
            rad = rng.choice([1, 1, 2])
            lum = rng.randint(190, 255)
            draw.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=(lum, lum, min(255, lum + 15)))
        for rad, col in ((180, (24, 38, 72)), (110, (42, 62, 108))):
            cx, cy = int(w * 0.5), int(h * 0.55)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col, width=2)
    else:
        for y in range(h):
            t = y / max(1, h - 1)
            r = int(28 + 38 * (1 - abs(t - 0.6)))
            g = int(18 + 20 * (1 - abs(t - 0.6)))
            b = int(14 + 10 * t)
            draw.line([(0, y), (w, y)], fill=(r, g, b))
        cx, cy = int(w * 0.5), int(h * 0.52)
        for rad, col in ((170, (70, 42, 18)), (105, (125, 76, 28)), (48, (215, 155, 68))):
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col)

    img.save(out_path, format="JPEG", quality=88)


def find_arabic_font() -> Optional[str]:
    candidates = [
        str(FONTS_DIR / "NotoNaskhArabic-Regular.ttf"),
        str(FONTS_DIR / "Amiri-Regular.ttf"),
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/fonts-arabeyes/ae_AlMohanad.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return None


def reshape_ar_line(line: str) -> str:
    clean = re.sub(r"\s+", " ", (line or "").strip())
    if not clean:
        return ""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        try:
            reshaper = arabic_reshaper.ArabicReshaper(configuration={"language": "ar"})
            reshaped = reshaper.reshape(clean)
        except Exception:
            reshaped = arabic_reshaper.reshape(clean)
        return get_display(reshaped, base_dir="R")
    except Exception:
        try:
            from bidi.algorithm import get_display
            return get_display(clean, base_dir="R")
        except Exception:
            return clean


def wrap_arabic_lines(text: str, max_chars: int = 46) -> List[str]:
    words = text.split()
    if not words:
        return []
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines[:2]


def render_subtitle_png(speaker: str, text: str, width: int, out_png: Path) -> None:
    canvas_h = 190
    img = Image.new("RGBA", (width, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_path = find_arabic_font()
    font_size = max(26, min(36, width // 36))
    font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()

    raw_lines = wrap_arabic_lines(f"{speaker}: {text}", max_chars=48)
    rendered_lines = [reshape_ar_line(ln) for ln in raw_lines]

    metrics = []
    for ln in rendered_lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])
        metrics.append((ln, tw, th))

    if not metrics:
        img.save(out_png)
        return

    pad_x, pad_y, gap = 26, 12, 8
    max_tw = max(m[1] for m in metrics)
    total_th = sum(m[2] for m in metrics) + gap * (len(metrics) - 1)
    box_w = min(width - 40, max_tw + pad_x * 2)
    box_h = min(canvas_h - 24, total_th + pad_y * 2)
    x0 = (width - box_w) // 2
    y0 = canvas_h - box_h - 14

    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=14, fill=(6, 12, 22, 215))

    cur_y = y0 + pad_y
    for ln, tw, th in metrics:
        tx = x0 + (box_w - tw) // 2
        draw.text((tx, cur_y), ln, font=font, fill=(248, 250, 252, 255))
        cur_y += th + gap

    img.save(out_png)


async def synth_tts(text: str, voice: str, pitch: str, out_mp3: Path, stats: Dict[str, Any]) -> bool:
    for p_try in (pitch, "+0Hz", None):
        try:
            if p_try:
                comm = edge_tts.Communicate(text=text, voice=voice, pitch=p_try)
            else:
                comm = edge_tts.Communicate(text=text, voice=voice)
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 0:
                stats["edge"] += 1
                return True
        except Exception as e:
            if p_try == pitch:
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
        return max(0.0, float(out))
    except Exception:
        return 0.0


def run_cmd(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-300:])


def concat_videos_safe(inputs: List[Path], work_dir: Path, out_mp4: Path) -> None:
    if len(inputs) == 1:
        run_cmd([
            "ffmpeg", "-y", "-i", str(inputs[0]),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", str(out_mp4),
        ])
        return

    concat_txt = work_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in inputs), encoding="utf-8")
    try:
        run_cmd([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", str(out_mp4),
        ])
    except Exception:
        filter_parts: List[str] = []
        maps: List[str] = []
        for i, p in enumerate(inputs):
            filter_parts.append(f"[{i}:v]setsar=1[v{i}];[{i}:a]aformat=sample_rates=44100:channel_layouts=stereo[a{i}]")
            maps.extend([f"[v{i}]", f"[a{i}]"])
        fc = ";".join(filter_parts) + f";{''.join(maps)}concat=n={len(inputs)}:v=1:a=1[vout][aout]"
        cmd = ["ffmpeg", "-y"]
        for p in inputs:
            cmd.extend(["-i", str(p)])
        cmd.extend([
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", str(out_mp4),
        ])
        run_cmd(cmd)


def try_hf_video(img_path: Path, prompt: str, out_mp4: Path, stats: Dict[str, Any]) -> bool:
    if not HF_VIDEO_SPACE or Client is None or handle_file is None:
        return False
    try:
        client = make_hf_client(HF_VIDEO_SPACE)
        endpoints = resolve_api_names(client, HF_VIDEO_API)
        vis_prompt = extract_visual_prompt(prompt)
        arg_sets = [
            (handle_file(str(img_path)), vis_prompt),
            (vis_prompt, handle_file(str(img_path))),
        ]
        res = predict_with_endpoints(client, endpoints, arg_sets)
        media_path = extract_media_path(res, ("video", "path", "url"))
        if media_path:
            shutil.copyfile(media_path, out_mp4)
            stats["hf_video"] += 1
            return True
        stats["errors"].append(f"hf_video:unexpected_output:{str(res)[:80]}")
    except Exception as e:
        stats["errors"].append(f"hf_video:{type(e).__name__}:{str(e)[:130]}")
    return False


def make_motion_clip(
    img_path: Path,
    duration: float,
    fps: int,
    size: tuple,
    motion_mode: str,
    out_mp4: Path,
    stats: Dict[str, Any],
) -> None:
    w, h = size
    dur = max(1.0, float(duration))
    if motion_mode == "sky_pan":
        vf = (
            f"scale={int(w*1.15)}:{int(h*1.15)}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h}:x='(iw-{w})/2':y='(ih-{h})*(1-min(t/{dur},1))',"
            f"fps={fps},eq=brightness=0.04:saturation=1.1,format=yuv420p"
        )
    else:
        vf = (
            f"scale={int(w*1.12)}:{int(h*1.12)}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h}:x='(iw-{w})/2':y='(ih-{h})/2',"
            f"fps={fps},format=yuv420p"
        )
    run_cmd([
        "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
        "-vf", vf, "-t", f"{dur:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4),
    ])
    stats["ffmpeg_motion"] += 1


def normalize_video_for_concat(src_mp4: Path, duration: float, fps: int, size: tuple, out_mp4: Path) -> None:
    w, h = size
    run_cmd([
        "ffmpeg", "-y", "-i", str(src_mp4),
        "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p",
        "-t", f"{duration:.2f}",
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        str(out_mp4),
    ])


@app.get("/health")
def health() -> Dict[str, str]:
    if HF_T2V_SPACE:
        provider = "hf_t2v"
    elif HF_VIDEO_SPACE:
        provider = "hf_space"
    else:
        provider = "ffmpeg_motion"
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
        "hf_t2v": 0,
        "hf_video": 0,
        "ffmpeg_motion": 0,
        "hf_image": 0,
        "errors": [],
        "debug_durations": [],
    }
    runtime_state: Dict[str, Any] = {"t2v_disabled": False}
    used_voices = set()
    clip_paths: List[Path] = []

    for idx, sc in enumerate(req.scenes):
        img_path = job_dir / f"scene_{idx}.jpg"
        has_user_img = save_base64_image(sc.image_data, img_path)
        img_ready = has_user_img

        vo_lines = parse_vo_lines(sc.prompt)
        if not vo_lines:
            dur = max(1.0, float(sc.duration_sec or 6.0))
            base_mp4 = job_dir / f"base_{idx}.mp4"
            got_video = False

            if not has_user_img:
                got_video = try_hf_t2v(sc.prompt, dur, (w, h), base_mp4, stats, runtime_state)
                if got_video and probe_duration(base_mp4) >= 1.0:
                    norm_mp4 = job_dir / f"base_norm_{idx}.mp4"
                    normalize_video_for_concat(base_mp4, dur, fps, (w, h), norm_mp4)
                    base_mp4 = norm_mp4
                else:
                    got_video = False

            if not got_video:
                if not img_ready:
                    img_ready = try_hf_image_from_prompt(sc.prompt, img_path, stats["errors"])
                    if img_ready:
                        stats["hf_image"] += 1
                if not img_ready:
                    make_fallback_image(sc.prompt, (w, h), img_path)
                if not try_hf_video(img_path, sc.prompt, base_mp4, stats) or probe_duration(base_mp4) < 1.0:
                    make_motion_clip(img_path, dur, fps, (w, h), "default", base_mp4, stats)

            final_seg = job_dir / f"seg_{idx}_0.mp4"
            run_cmd([
                "ffmpeg", "-y", "-i", str(base_mp4),
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", f"{dur:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(final_seg),
            ])
            stats["debug_durations"].append({"scene": idx, "line": 0, "target_dur": round(dur, 2), "seg_dur": round(probe_duration(final_seg), 2)})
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
                run_cmd(["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", f"{dur:.2f}", str(wav_path)])
                audio_src = wav_path
            else:
                dur = max(1.0, probe_duration(mp3_path) + 0.25)
                audio_src = mp3_path

            motion_mode = "sky_pan" if re.search(r"سماء|نجوم|star|sky|look up", text + " " + sc.prompt, re.I) else "default"
            seg_video = job_dir / f"motion_{idx}_{l_idx}.mp4"
            got_video = False
            line_prompt = build_line_visual_prompt(sc.prompt, text)

            if not has_user_img:
                raw_t2v = job_dir / f"t2v_raw_{idx}_{l_idx}.mp4"
                if try_hf_t2v(line_prompt, dur, (w, h), raw_t2v, stats, runtime_state) and probe_duration(raw_t2v) >= 1.0:
                    normalize_video_for_concat(raw_t2v, dur, fps, (w, h), seg_video)
                    got_video = True

            if not got_video:
                if not img_ready:
                    img_ready = try_hf_image_from_prompt(line_prompt, img_path, stats["errors"])
                    if img_ready:
                        stats["hf_image"] += 1
                if not img_ready:
                    make_fallback_image(line_prompt, (w, h), img_path)
                if not try_hf_video(img_path, line_prompt, seg_video, stats) or probe_duration(seg_video) < 1.0:
                    make_motion_clip(img_path, dur, fps, (w, h), motion_mode, seg_video, stats)

            out_seg = job_dir / f"seg_{idx}_{l_idx}.mp4"
            if ENABLE_SUBTITLES:
                sub_png = job_dir / f"sub_{idx}_{l_idx}.png"
                render_subtitle_png(speaker, text, w, sub_png)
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
            else:
                run_cmd([
                    "ffmpeg", "-y",
                    "-i", str(seg_video),
                    "-i", str(audio_src),
                    "-map", "0:v", "-map", "1:a",
                    "-t", f"{dur:.2f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k",
                    "-shortest", str(out_seg),
                ])
            stats["debug_durations"].append({"scene": idx, "line": l_idx, "target_dur": round(dur, 2), "seg_dur": round(probe_duration(out_seg), 2)})
            clip_paths.append(out_seg)

    final_mp4 = job_dir / "output.mp4"
    concat_videos_safe(clip_paths, job_dir, final_mp4)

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

    concat_videos_safe(inputs, out_dir, out_mp4)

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
