"""Video news verification: FFmpeg audio extraction, Whisper ASR, and keyframe ticker OCR."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from image_verifier import extract_text_from_image
from gemini_client import generate

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover
    imageio_ffmpeg = None


MAX_VIDEO_BYTES = 60 * 1024 * 1024  # 60 MB upload limit
_faster_whisper_model = None


@dataclass
class KeyframeSample:
    """Extracted video frame with optional OCR ticker text and thumbnail preview."""

    timestamp_sec: float
    thumbnail_data_url: str
    ocr_text: str | None = None
    channel_branding: str | None = None


@dataclass
class VideoVerificationResult:
    """Combined audio-visual analysis payload for an uploaded video or social video link."""

    transcript: str
    on_screen_text: str
    combined_text: str
    detected_language: str
    asr_engine: str
    duration_sec: float | None
    channel_branding: str | None
    keyframes: list[KeyframeSample] = field(default_factory=list)
    audio_visual_notes: list[str] = field(default_factory=list)
    source_title: str | None = None


def _resolve_ffmpeg() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    raise RuntimeError(
        "FFmpeg is not available. Install FFmpeg or `imageio-ffmpeg` in the backend environment."
    )


def _extract_audio_wav(video_path: Path, wav_path: Path) -> bool:
    ffmpeg_bin = _resolve_ffmpeg()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-t",
        "180",  # Cap transcription window at 3 minutes for responsive verification
        str(wav_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    return completed.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 1024


def _transcribe_with_gemini(wav_path: Path, language_hint: str) -> tuple[str, str, str] | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    if wav_path.stat().st_size > 24 * 1024 * 1024:
        return None

    mime_type = mimetypes.guess_type(str(wav_path))[0] or "audio/wav"
    audio_bytes = wav_path.read_bytes()
    try:
        text = generate([{"text": "Transcribe all speech accurately in its original language. Return only the transcript."}, {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(audio_bytes).decode("ascii")}}], timeout=90).strip()
        if text:
            return text, language_hint, "gemini-audio"
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return None


def _transcribe_with_faster_whisper(wav_path: Path, language_hint: str) -> tuple[str, str, str] | None:
    global _faster_whisper_model
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None

    model_size = os.getenv("WHISPER_MODEL_SIZE", "base").strip()
    if _faster_whisper_model is None:
        _faster_whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")

    lang_arg = language_hint if language_hint in {"en", "ur", "ps"} else None
    segments, info = _faster_whisper_model.transcribe(str(wav_path), language=lang_arg, beam_size=1)
    transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    if not transcript:
        return None
    detected = getattr(info, "language", None) or language_hint
    if detected not in {"en", "ur", "ps"}:
        detected = language_hint
    return transcript, detected, f"faster-whisper ({model_size})"


def _transcribe_audio(wav_path: Path, language_hint: str) -> tuple[str, str, str]:
    preference = os.getenv("ASR_PROVIDER", "auto").strip().lower()
    if preference == "faster_whisper":
        providers = (_transcribe_with_faster_whisper, _transcribe_with_gemini)
    else:
        providers = (_transcribe_with_gemini, _transcribe_with_faster_whisper)

    for provider in providers:
        result = provider(wav_path, language_hint)
        if result is not None:
            return result
    return "", language_hint, "unavailable"


def _extract_keyframes(video_path: Path, *, interval_sec: float = 4.0, max_frames: int = 4) -> tuple[list[tuple[float, bytes]], float | None]:
    if cv2 is None:
        return [], None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], None

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_sec = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else None

        timestamps: list[float] = []
        if duration_sec and duration_sec > 0:
            step = max(interval_sec, duration_sec / max_frames)
            t = min(1.0, duration_sec * 0.1)
            while t < duration_sec and len(timestamps) < max_frames:
                timestamps.append(round(t, 2))
                t += step
        else:
            timestamps = [0.5, 4.0, 8.0]

        frames: list[tuple[float, bytes]] = []
        for ts in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if w > 960:
                scale = 960 / w
                frame = cv2.resize(frame, (960, int(h * scale)))
            encoded_ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if encoded_ok:
                frames.append((ts, encoded.tobytes()))
        return frames, duration_sec
    finally:
        cap.release()


def _process_video_file(video_path: Path, *, language_hint: str = "en", source_title: str | None = None) -> VideoVerificationResult:
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        has_audio = _extract_audio_wav(video_path, wav_path)

        transcript = ""
        asr_engine = "none"
        detected_language = language_hint
        if has_audio:
            transcript, detected_language, asr_engine = _transcribe_audio(wav_path, language_hint)

        raw_frames, duration_sec = _extract_keyframes(video_path)
        keyframes: list[KeyframeSample] = []
        ocr_snippets: list[str] = []
        detected_brandings: list[str] = []

        # Run OCR on up to 3 sampled keyframes to extract breaking news chyrons/tickers.
        for idx, (ts, frame_bytes) in enumerate(raw_frames):
            thumb_b64 = base64.b64encode(frame_bytes).decode("ascii")
            thumb_url = f"data:image/jpeg;base64,{thumb_b64}"
            ocr_text: str | None = None
            branding: str | None = None
            if idx < 3:
                try:
                    ocr_res = extract_text_from_image(frame_bytes, language_hint=language_hint)
                    ocr_text = ocr_res.extracted_text
                    branding = ocr_res.channel_branding
                    if ocr_text and ocr_text not in ocr_snippets:
                        ocr_snippets.append(ocr_text)
                    if branding and branding not in detected_brandings:
                        detected_brandings.append(branding)
                except Exception:
                    ocr_text = None
            keyframes.append(
                KeyframeSample(
                    timestamp_sec=ts,
                    thumbnail_data_url=thumb_url,
                    ocr_text=ocr_text,
                    channel_branding=branding,
                )
            )

    on_screen_text = "\n".join(ocr_snippets).strip()
    combined_parts = []
    if transcript:
        combined_parts.append(f"Spoken Audio Transcript:\n{transcript}")
    if on_screen_text:
        combined_parts.append(f"On-Screen Ticker / Keyframe Text:\n{on_screen_text}")
    combined_text = "\n\n".join(combined_parts).strip()

    if not combined_text:
        raise ValueError(
            "Could not extract spoken audio or readable on-screen text from this video."
        )

    notes: list[str] = []
    if transcript:
        notes.append(f"Transcribed {len(transcript.split())} spoken words using {asr_engine}.")
    else:
        notes.append("No clear spoken dialogue was transcribed from the audio track.")
    if on_screen_text:
        notes.append(f"Extracted on-screen text/tickers across {len(keyframes)} sampled keyframes.")
    if detected_brandings:
        notes.append(f"Detected visual branding/watermark: {', '.join(detected_brandings)}.")
    if transcript and on_screen_text:
        t_words = set(transcript.casefold().split())
        o_words = set(on_screen_text.casefold().split())
        if t_words and o_words and len(t_words & o_words) == 0 and detected_language == "en":
            notes.append(
                "Low lexical overlap between spoken audio and on-screen ticker text — check for out-of-context clip or overlaid fake ticker."
            )

    return VideoVerificationResult(
        transcript=transcript,
        on_screen_text=on_screen_text,
        combined_text=combined_text,
        detected_language=detected_language,
        asr_engine=asr_engine,
        duration_sec=duration_sec,
        channel_branding=detected_brandings[0] if detected_brandings else None,
        keyframes=keyframes,
        audio_visual_notes=notes,
        source_title=source_title,
    )


def verify_video_bytes(video_bytes: bytes, *, filename: str = "clip.mp4", language_hint: str = "en") -> VideoVerificationResult:
    """Process an uploaded video clip bytes payload."""
    if not video_bytes:
        raise ValueError("Uploaded video file is empty.")
    if len(video_bytes) > MAX_VIDEO_BYTES:
        raise ValueError("Video file exceeds the 60 MB upload limit.")

    suffix = Path(filename).suffix or ".mp4"
    with tempfile.TemporaryDirectory() as tmp_dir:
        video_path = Path(tmp_dir) / f"upload{suffix}"
        video_path.write_bytes(video_bytes)
        return _process_video_file(video_path, language_hint=language_hint, source_title=filename)


def verify_video_url(url: str, *, language_hint: str = "en") -> VideoVerificationResult:
    """Download a social/news video URL with yt-dlp and run audio + keyframe verification."""
    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed; cannot download social video links.") from exc

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_tmpl = str(Path(tmp_dir) / "video.%(ext)s")
        ydl_opts = {
            "format": "mp4[filesize<50M]/best[filesize<50M]/worst[ext=mp4]/worst",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 20,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url.strip(), download=True)
                title = info.get("title") if isinstance(info, dict) else None
        except Exception as exc:
            raise ValueError(f"Could not download video from the provided URL: {exc}") from exc

        downloaded_files = [p for p in Path(tmp_dir).iterdir() if p.is_file()]
        if not downloaded_files:
            raise ValueError("Video download completed without a playable media file.")
        return _process_video_file(
            downloaded_files[0],
            language_hint=language_hint,
            source_title=str(title) if title else None,
        )
