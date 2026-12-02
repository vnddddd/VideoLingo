import os, subprocess, time
from core._1_ytdlp import find_video_files
import cv2
import numpy as np
import platform
from core.utils import *

SRC_FONT_SIZE = 15
TRANS_FONT_SIZE = 17
FONT_NAME = 'Arial'
TRANS_FONT_NAME = 'Arial'

# Linux need to install google noto fonts: apt-get install fonts-noto
if platform.system() == 'Linux':
    FONT_NAME = 'NotoSansCJK-Regular'
    TRANS_FONT_NAME = 'NotoSansCJK-Regular'
# Mac OS has different font names
elif platform.system() == 'Darwin':
    FONT_NAME = 'Arial Unicode MS'
    TRANS_FONT_NAME = 'Arial Unicode MS'

SRC_FONT_COLOR = '&HFFFFFF'
SRC_OUTLINE_COLOR = '&H000000'
SRC_OUTLINE_WIDTH = 1
SRC_SHADOW_COLOR = '&H80000000'
TRANS_FONT_COLOR = '&H00FFFF'
TRANS_OUTLINE_COLOR = '&H000000'
TRANS_OUTLINE_WIDTH = 1 
TRANS_BACK_COLOR = '&H33000000'

OUTPUT_DIR = "output"
OUTPUT_VIDEO = f"{OUTPUT_DIR}/output_sub.mp4"
SRC_SRT = f"{OUTPUT_DIR}/src.srt"
TRANS_SRT = f"{OUTPUT_DIR}/trans.srt"
    
def check_gpu_available():
    try:
        result = subprocess.run(['ffmpeg', '-encoders'], capture_output=True, text=True)
        return 'h264_nvenc' in result.stdout
    except:
        return False

def merge_subtitles_to_video():
    video_file = find_video_files()
    os.makedirs(os.path.dirname(OUTPUT_VIDEO), exist_ok=True)

    burn = bool(load_key("burn_subtitles"))
    if not burn:
        rprint("[bold yellow]burn_subtitles=False: stream-copying clean video without re-encoding.[/bold yellow]")
        ffmpeg_cmd = ['ffmpeg', '-y', '-i', video_file, '-c', 'copy', OUTPUT_VIDEO]
    else:
        if not os.path.exists(SRC_SRT) or not os.path.exists(TRANS_SRT):
            raise FileNotFoundError(
                f"Subtitle files not found in '{OUTPUT_DIR}': {SRC_SRT}, {TRANS_SRT}"
            )

        video = cv2.VideoCapture(video_file)
        TARGET_WIDTH = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        TARGET_HEIGHT = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video.release()
        if TARGET_WIDTH <= 0 or TARGET_HEIGHT <= 0:
            raise RuntimeError(f"Could not read video dimensions from {video_file}")
        rprint(f"[bold green]Video resolution: {TARGET_WIDTH}x{TARGET_HEIGHT}[/bold green]")

        vf_parts = [
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease",
            f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2",
            (
                f"subtitles={SRC_SRT}:force_style='FontSize={SRC_FONT_SIZE},FontName={FONT_NAME},"
                f"PrimaryColour={SRC_FONT_COLOR},OutlineColour={SRC_OUTLINE_COLOR},OutlineWidth={SRC_OUTLINE_WIDTH},"
                f"ShadowColour={SRC_SHADOW_COLOR},BorderStyle=1'"
            ),
            (
                f"subtitles={TRANS_SRT}:force_style='FontSize={TRANS_FONT_SIZE},FontName={TRANS_FONT_NAME},"
                f"PrimaryColour={TRANS_FONT_COLOR},OutlineColour={TRANS_OUTLINE_COLOR},OutlineWidth={TRANS_OUTLINE_WIDTH},"
                f"BackColour={TRANS_BACK_COLOR},Alignment=2,MarginV=27,BorderStyle=4'"
            ),
        ]
        vf_string = ','.join(vf_parts)

        from core.utils.ffmpeg_utils import get_video_encoder_args
        encoder_args, encoder_name = get_video_encoder_args()
        rprint(f"[bold green]Video encoder: {encoder_name}[/bold green]")
        ffmpeg_cmd = ['ffmpeg', '-i', video_file, '-vf', vf_string, *encoder_args, '-y', OUTPUT_VIDEO]

    rprint("🎬 Start merging subtitles to video...")
    start_time = time.time()
    process = subprocess.Popen(ffmpeg_cmd)

    try:
        process.wait()
        if process.returncode != 0 or not os.path.exists(OUTPUT_VIDEO):
            raise RuntimeError(
                f"FFmpeg failed to produce {OUTPUT_VIDEO} (return code {process.returncode})"
            )
        rprint(f"\n✅ Done! Time taken: {time.time() - start_time:.2f} seconds")
    except Exception:
        if process.poll() is None:
            process.kill()
        raise

if __name__ == "__main__":
    merge_subtitles_to_video()