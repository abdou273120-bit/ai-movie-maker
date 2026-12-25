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

DEFAULT_VOICE_MAP = {
    "الراوي": "ar-DZ-IsmaelNeural",
    "narrator": "ar-DZ-IsmaelNeural",
    "سيرين": "ar-EG-SalmaNeural",
    "الأم": "ar-SY-AmanyNeural",
    "الأب": "ar-SA-HamedNeural",
}

FALLBACK_VOICES = [
    "ar-DZ-IsmaelNeural",
    "ar-EG-SalmaNeural",
    "ar-SA-HamedNeural",
    "ar-SY-AmanyNeural",
    "ar-EG-ShakirNeural",
    "ar-JO-SanaNeural",
    "ar-IQ-BasselNeural",
    "ar-MA-JamalNeural",
    "ar-TN-HediNeural",
    "ar-LB-RamiNeural",
    "ar-QA-AmalNeural",
]

# أولوية قصوى لتوزيع الأصوات القادم من storyboard.json لضمان عدم الخلط بين المشاهد
assigned_voices: dict[str, str] = {}
raw_voice_map = data.get("voice_map") or {}
if isinstance(raw_voice_map, dict):
    for speaker, voice in raw_voice_map.items():
        if isinstance(speaker, str) and isinstance(voice, str) and speaker.strip() and voice.strip():
            assigned_voices[speaker.strip()] = voice.strip()
            assigned_voices[speaker.strip().lower()] = voice.strip()

for speaker, voice in DEFAULT_VOICE_MAP.items():
    if speaker not in assigned_voices:
        assigned_voices[speaker] = voice
    if speaker.lower() not in assigned_voices:
        assigned_voices[speaker.lower()] = voice

fallback_idx = 0

IGNORED_TAGS = {
    "scene", "animation", "background", "camera", "lighting",
    "audio", "style", "shot", "duration", "fps", "resolution",
}


def get_voice_for_speaker(speaker: str) -> str:
    global fallback_idx
    key = speaker.strip()
    key_lower = key.lower()

    if key in assigned_voices:
        return assigned_voices[key]
    if key_lower in assigned_voices:
        assigned_voices[key] = assigned_voices[key_lower]
        return assigned_voices[key_lower]

    used_voices = set(assigned_voices.values())
    chosen = next((v for v in FALLBACK_VOICES if v not in used_voices), None)
    if not chosen:
        chosen = FALLBACK_VOICES[fallback_idx % len(FALLBACK_VOICES)]
        fallback_idx += 1

    assigned_voices[key] = chosen
    assigned_voices[key_lower] = chosen
    return chosen


def parse_lines_from_scene(scene: dict) -> list[tuple[str, str]]:
    prompt = (scene.get("prompt") or "").strip()
    narration = (scene.get("narration") or "").strip()

    lines: list[tuple[str, str]] = []
    for raw_line in prompt.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^([^:\n]{1,30})\s*:\s*(.+)$", line)
        if m:
            speaker, text = m.group(1).strip(), m.group(2).strip()
            if speaker.lower() in IGNORED_TAGS:
                continue
            lines.append((speaker, text))

    if lines:
        return lines

    audio_match = re.search(
        r"(?:narrator\s+continues|الراوي)\s*[:\-–]?\s*(.+)",
        prompt,
        re.IGNORECASE,
    )
    if audio_match:
        return [("الراوي", audio_match.group(1).strip())]

    if narration and narration != "تعليق":
        return [("الراوي", narration)]

    return []


def get_media_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path)
    ], text=True).strip()
    return max(0.4, float(out))


def escape_drawtext(text: str) -> str:
    text = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


async def synth_to_file(text: str, voice: str, out_mp3: Path) -> bool:
    if edge_tts is None or not text:
        return False
    comm = edge_tts.Communicate(text=text, voice=voice)
    await comm.save(str(out_mp3))
    return out_mp3.exists() and out_mp3.stat().st_size > 0


def find_arabic_font() -> str | None:
    for c in [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(c).exists():
            return c
    return None


font_path = find_arabic_font()
clip_paths: list[Path] = []

for idx, s in enumerate(scenes, start=1):
    base_dur = max(1, int(s.get("duration_sec", 4)))
    img_data = s.get("image_data")
    lines = parse_lines_from_scene(s)

    line_audios: list[Path] = []
    captions_text: list[str] = []

    for l_idx, (speaker, text) in enumerate(lines, start=1):
        voice = get_voice_for_speaker(speaker)
        part_mp3 = work / f"s{idx:02d}_l{l_idx:02d}.mp3"
        try:
            ok = asyncio.run(synth_to_file(text, voice, part_mp3))
            if ok:
                line_audios.append(part_mp3)
                captions_text.append(f"{speaker}: {text}")
        except Exception as e:
            print(f"TTS error scene {idx} speaker {speaker}: {e}")

    scene_audio = work / f"scene_{idx:02d}_audio.wav"
    has_audio = False

    if line_audios:
        list_txt = work / f"s{idx:02d}_audio.txt"
        list_txt.write_text(
            "\n".join(f"file '{p.resolve()}'" for p in line_audios),
            encoding="utf-8",
        )
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(list_txt), "-ar", "44100", "-ac", "2", str(scene_audio)
        ], check=True)
        has_audio = True

    dur = float(base_dur)
    if has_audio:
        dur = max(dur, get_media_duration(scene_audio) + 0.3)

    total_frames = max(1, int(round(dur * fps)))
    clip_out = work / f"clip_{idx:02d}.mp4"

    vf_parts: list[str] = []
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

    caption_joined = " | ".join(captions_text)
    if caption_joined and font_path:
        safe_txt = escape_drawtext(caption_joined[:160])
        vf_parts.append(
            f"drawbox=x=0:y=ih-120:w=iw:h=120:color=black@0.55:t=fill,"
            f"drawtext=fontfile='{font_path}':text='{safe_txt}':fontcolor=white:fontsize=30:x=(w-text_w)/2:y=h-76"
        )

    cmd = ["ffmpeg", "-y"] + src_args
    if has_audio:
        cmd += ["-i", str(scene_audio)]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]

    cmd += [
        "-vf", ",".join(vf_parts) if vf_parts else "null",
        "-t", f"{dur:.2f}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(clip_out)
    ]
    subprocess.run(cmd, check=True)
    clip_paths.append(clip_out)

concat_file = work / "list.txt"
concat_file.write_text(
    "\n".join(f"file '{p.resolve()}'" for p in clip_paths),
    encoding="utf-8",
)

subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
    "-i", str(concat_file),
    "-c:v", "libx264", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "128k",
    "movie.mp4"
], check=True)

print("Done: movie.mp4 with voice_map priority & multi-speaker isolation")
