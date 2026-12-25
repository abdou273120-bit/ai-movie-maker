import asyncio
import base64
import json
import re
import subprocess
from pathlib import Path

try:
    import edge_tts
except ImportError:
    edge_tts = None

storyboard_path = Path("input/storyboard.json")
if not storyboard_path.exists():
    storyboard_path = Path("storyboard.json")

with storyboard_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

fps = int(data.get("fps", 24))
scenes = data.get("scenes", [])
work = Path("build_work")
work.mkdir(exist_ok=True)


def get_media_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip()
    return max(0.5, float(out))


def escape_drawtext(text: str) -> str:
    text = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    text = text.replace("\n", " ")
    return text


async def synthesize_voice(text: str, out_mp3: Path, voice: str = "ar-DZ-IsmaelNeural"):
    if edge_tts is None or not text.strip():
        return False
    communicate = edge_tts.Communicate(text=text.strip(), voice=voice)
    await communicate.save(str(out_mp3))
    return out_mp3.exists() and out_mp3.stat().st_size > 0


def find_arabic_font() -> str | None:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


clip_paths = []
font_path = find_arabic_font()

for idx, s in enumerate(scenes, start=1):
    base_dur = max(1, int(s.get("duration_sec", 4)))
    narration = (s.get("narration") or "").strip()
    img_data = s.get("image_data")

    clip_out = work / f"clip_{idx:02d}.mp4"
    voice_mp3 = work / f"voice_{idx:02d}.mp3"

    has_voice = False
    if narration:
        try:
            has_voice = asyncio.run(synthesize_voice(narration, voice_mp3))
        except Exception as e:
            print(f"TTS warning scene {idx}: {e}")
            has_voice = False

    dur = float(base_dur)
    if has_voice:
        voice_dur = get_media_duration(voice_mp3)
        dur = max(dur, voice_dur + 0.4)

    total_frames = max(1, int(round(dur * fps)))

    vf_parts = []
    if img_data and "," in img_data:
        header, b64 = img_data.split(",", 1)
        ext = ".png" if "png" in header else ".jpg"
        img_path = work / f"scene_{idx:02d}{ext}"
        img_path.write_bytes(base64.b64decode(b64))
        src_args = ["-loop", "1", "-i", str(img_path)]
        vf_parts.append(
            f"scale=1280:720:force_original_aspect_ratio=decrease,"
            f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
            f"zoompan=z='min(zoom+0.0015,1.15)':d={total_frames}:s=1280x720:fps={fps}"
        )
    else:
        src_args = ["-f", "lavfi", "-i", f"color=c=0x0b1320:s=1280x720:r={fps}:d={dur}"]

    if narration and font_path:
        safe_txt = escape_drawtext(narration)
        vf_parts.append(
            f"drawbox=x=0:y=ih-120:w=iw:h=120:color=black@0.55:t=fill,"
            f"drawtext=fontfile='{font_path}':text='{safe_txt}':fontcolor=white:fontsize=34:x=(w-text_w)/2:y=h-78"
        )

    cmd = ["ffmpeg", "-y"] + src_args
    if has_voice:
        cmd += ["-i", str(voice_mp3)]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]

    cmd += [
        "-vf", ",".join(vf_parts) if vf_parts else "null",
        "-t", f"{dur:.2f}",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        str(clip_out)
    ]

    subprocess.run(cmd, check=True)
    clip_paths.append(clip_out)

concat_file = work / "list.txt"
concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths), encoding="utf-8")

subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
    "-i", str(concat_file),
    "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "128k",
    "movie.mp4"
], check=True)

print("Created movie.mp4 with voice & captions successfully")
