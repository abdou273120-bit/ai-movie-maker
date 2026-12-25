import base64
import json
import subprocess
from pathlib import Path

storyboard_path = Path("input/storyboard.json")
if not storyboard_path.exists():
    storyboard_path = Path("storyboard.json")

with storyboard_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

fps = int(data.get("fps", 24))
scenes = data.get("scenes", [])
work = Path("build_work")
work.mkdir(exist_ok=True)

clip_paths = []
for idx, s in enumerate(scenes, start=1):
    dur = max(1, int(s.get("duration_sec", 4)))
    img_data = s.get("image_data")
    clip_out = work / f"clip_{idx:02d}.mp4"

    if img_data and "," in img_data:
        header, b64 = img_data.split(",", 1)
        ext = ".png" if "png" in header else ".jpg"
        img_path = work / f"scene_{idx:02d}{ext}"
        img_path.write_bytes(base64.b64decode(b64))

        total_frames = dur * fps
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
            "-vf", f"scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,zoompan=z='min(zoom+0.0015,1.15)':d={total_frames}:s=1280x720:fps={fps}",
            "-t", str(dur), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip_out)
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=0x0b1320:s=1280x720:r={fps}:d={dur}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip_out)
        ]

    subprocess.run(cmd, check=True)
    clip_paths.append(clip_out)

concat_file = work / "list.txt"
concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths), encoding="utf-8")

subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
    "-i", str(concat_file), "-c:v", "libx264", "-pix_fmt", "yuv420p", "movie.mp4"
], check=True)

print("Created movie.mp4 successfully")
