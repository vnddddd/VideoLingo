import os,sys
import glob
import re
import subprocess
from core.utils import *

def sanitize_filename(filename):
    # Remove or replace illegal characters
    filename = re.sub(r'[<>:"/\\|?*]', '', filename)
    # Ensure filename doesn't start or end with a dot or space
    filename = filename.strip('. ')
    # Use default name if filename is empty
    return filename if filename else 'video'

def update_ytdlp():
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "yt-dlp", "yt-dlp-ejs"])
        for name in list(sys.modules):
            if name in ('yt_dlp', 'yt_dlp_ejs') or name.startswith(('yt_dlp.', 'yt_dlp_ejs.')):
                del sys.modules[name]
        rprint("[green]yt-dlp updated[/green]")
    except subprocess.CalledProcessError as e:
        rprint(f"[yellow]Warning: Failed to update yt-dlp: {e}[/yellow]")
    from yt_dlp import YoutubeDL
    return YoutubeDL


def _apply_youtube_compatibility(ydl_opts):
    from yt_dlp.version import __version__
    from yt_dlp.utils import version_tuple

    # Python 3.10 cannot install the fixed release (2026.11.23+). Older
    # solvers fail on players such as b485e332; use the upstream workaround:
    # https://github.com/yt-dlp/yt-dlp/issues/18123
    if version_tuple(__version__) < (2026, 11, 23):
        youtube = ydl_opts.setdefault('extractor_args', {}).setdefault('youtube', {})
        youtube.setdefault('player_js_variant', ['tv'])

def _apply_cookie_file(ydl_opts, cookies_path=None):
    if cookies_path is None:
        try:
            cookies_path = load_key("youtube.cookies_path")
        except Exception:
            cookies_path = None
    if cookies_path and os.path.exists(cookies_path):
        ydl_opts["cookiefile"] = str(cookies_path)

def _download_with_auto_update(ydl_opts, url):
    """Download using installed yt-dlp first; only run pip upgrade if download fails."""
    from yt_dlp import YoutubeDL

    opts = dict(ydl_opts)
    _apply_youtube_compatibility(opts)
    try:
        with YoutubeDL(opts) as ydl:
            ydl.download([url])
        return
    except Exception as first_error:
        rprint(f"[yellow]yt-dlp download failed ({first_error}); upgrading yt-dlp and retrying once...[/yellow]")
        YoutubeDL = update_ytdlp()
        retry_opts = dict(ydl_opts)
        _apply_youtube_compatibility(retry_opts)
        with YoutubeDL(retry_opts) as ydl:
            ydl.download([url])


def download_video_ytdlp(url, save_path='output', resolution='1080'):
    os.makedirs(save_path, exist_ok=True)
    # Format selection: prefer H.264 (avc1) over AV1/VP9.
    #
    # YouTube offers the same video in AV1 / VP9 / H.264; yt-dlp defaults to
    # picking AV1 because it has the best compression. But AV1 hardware
    # decode requires Intel 11th-gen (Tiger Lake/Xe) or NVIDIA RTX 30-series
    # (Ampere) and newer. On older iGPUs/dGPUs (e.g. UHD 630, GT 1030) AV1
    # falls back to libaom-av1 CPU software decode, which becomes the
    # bottleneck for the later subtitle-burn / encode steps (_7, _12) and
    # leaves the GPU encoder starved at ~50% utilization.
    #
    # Falling back chain (yt-dlp picks the first that matches):
    #   1. avc1 video + audio at the requested resolution (best case: full
    #      GPU pipeline downstream)
    #   2. any video + audio at the requested resolution (e.g. AV1-only
    #      uploads, rare on YouTube but possible on other sites)
    #   3. best single stream at the requested resolution (last resort)
    if resolution == 'best':
        fmt = (
            'bestvideo[vcodec^=avc1]+bestaudio/'
            'bestvideo+bestaudio/'
            'best'
        )
    else:
        fmt = (
            f'bestvideo[vcodec^=avc1][height<={resolution}]+bestaudio/'
            f'bestvideo[height<={resolution}]+bestaudio/'
            f'best[height<={resolution}]'
        )
    ydl_opts = {
        'format': fmt,
        'outtmpl': f'{save_path}/%(title)s.%(ext)s',
        'noplaylist': True,
        'writethumbnail': True,
        'postprocessors': [{'key': 'FFmpegThumbnailsConvertor', 'format': 'jpg'}],
    }

    # Read Youtube Cookie File
    _apply_cookie_file(ydl_opts)

    _download_with_auto_update(ydl_opts, url)

    # Check and rename files after download
    for file in os.listdir(save_path):
        src_path = os.path.join(save_path, file)
        if os.path.isfile(src_path):
            filename, ext = os.path.splitext(file)
            new_filename = sanitize_filename(filename)
            dst_path = os.path.join(save_path, new_filename + ext)
            if new_filename != filename and not os.path.exists(dst_path):
                os.rename(src_path, dst_path)

def download_audio_ytdlp(url, save_path='output', cookies_path=None):
    """Download only the best audio stream and prepare <save_path>/audio/raw.mp3."""
    audio_dir = os.path.join(save_path, "audio")
    os.makedirs(audio_dir, exist_ok=True)

    raw_audio = os.path.join(audio_dir, "raw.mp3")
    if os.path.exists(raw_audio):
        os.remove(raw_audio)

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(audio_dir, 'source.%(ext)s'),
        'noplaylist': True,
        'quiet': False,
        'no_warnings': False,
    }
    _apply_cookie_file(ydl_opts, cookies_path=cookies_path)

    before = set(os.listdir(audio_dir))
    _download_with_auto_update(ydl_opts, url)

    candidates = []
    for file in os.listdir(audio_dir):
        path = os.path.join(audio_dir, file)
        if not os.path.isfile(path):
            continue
        if file == "raw.mp3":
            continue
        if file not in before or file.startswith("source."):
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError("yt-dlp did not produce an audio source file")

    source_audio = max(candidates, key=os.path.getmtime)
    from core.asr_backend.audio_preprocess import convert_video_to_audio

    convert_video_to_audio(source_audio, output_path=raw_audio)

    for path in candidates:
        if os.path.abspath(path) != os.path.abspath(raw_audio) and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
    return raw_audio

def find_video_files(save_path='output'):
    video_files = [file for file in glob.glob(save_path + "/*") if os.path.splitext(file)[1][1:].lower() in load_key("allowed_video_formats")]
    # change \\ to /, this happen on windows
    if sys.platform.startswith('win'):
        video_files = [file.replace("\\", "/") for file in video_files]
    video_files = [file for file in video_files if not os.path.basename(file).startswith("output")]
    if len(video_files) != 1:
        raise ValueError(f"Number of videos found {len(video_files)} is not unique. Please check.")
    return video_files[0]

if __name__ == '__main__':
    # Example usage
    url = input('Please enter the URL of the video you want to download: ')
    resolution = input('Please enter the desired resolution (360/480/720/1080, default 1080): ')
    resolution = int(resolution) if resolution.isdigit() else 1080
    download_video_ytdlp(url, resolution=resolution)
    print(f"🎥 Video has been downloaded to {find_video_files()}")
