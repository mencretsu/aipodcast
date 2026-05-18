"""
AI Solo Podcast — Gemini Live (Raw WebSocket)
Full pipeline: topik → audio + transkrip + video TikTok/Reels

Requirements:
    pip install pyaudio websockets numpy

FFmpeg harus sudah terinstall:
    Ubuntu/Debian : sudo apt install ffmpeg
    Windows       : https://ffmpeg.org/download.html (tambah ke PATH)

Usage:
    python ai_podcast.py
"""

import asyncio
import base64
import json
import os
import re
import subprocess
import wave
from datetime import datetime, timedelta

import numpy as np
import pyaudio
import websockets

# ════════════════════════════════════════════════════════
#                      ⚙️  CONFIG
# ════════════════════════════════════════════════════════
GEMINI_API_KEY = ""
'''
Suara Feminin (Perempuan)
Suara-suara ini memiliki tonasi yang lebih tinggi, jernih, dan lembut:
    Aoede (Bright & Clear)
    Kore (Firm & Professional)
    Leda (Smooth & Gentle)
    Callirrhoe (Easy-going)
    Autonoe (Bright)
    Despina (Gentle)
    Laomedeia (Upbeat)
Suara Maskulin (Laki-laki)
Suara-suara ini memiliki tonasi yang lebih rendah, berat, atau ngebass:
    Fenrir (Deep & Gravelly)
    Zephyr (Bright & Casual)
    Puck (Upbeat & Energetic)
    Charon (Informative)
    Orus (Firm)
    Enceladus (Breathy)
    Iapetus (Clear)
    Umbriel (Easy-going)
    Algenib (Deep/Gravelly)
    Schedar (Even/Mature)'''

VOICE             = "Kore"
TEMPERATURE       = 1
PLAYBACK_SPEED    = 1.18
PITCH_FACTOR      = 0.5
DURATION_MINUTES  = 10
MAX_OUTPUT_TOKENS = 10500    

PAUSE_ENABLED        = True
PAUSE_THRESHOLD_RMS  = 80
PAUSE_MIN_MS         = 80
PAUSE_STRETCH_FACTOR = 2.5
PAUSE_MAX_MS         = 2300


SPK_RATE  = 24_000
SPK_CH    = 1
SPK_FMT   = pyaudio.paInt16
SPK_CHUNK = 512

# Video output
VIDEO_W = 1080
VIDEO_H = 1920

# Waveform — ulik sesuka lo
WAVE_H      = 300       # tinggi wave dalam pixel (makin kecil makin ramping)
WAVE_COLOR  = "00FF88"  # warna hex, contoh: FFFFFF=putih, FF4444=merah
WAVE_MODE   = "cline"   # cline, line, p2p, point
WAVE_SCALE  = "lin"     # lin, log, sqrt, cbrt
WAVE_DRAW   = "full"    # full = padat, scale = ngikutin amplitudo
CLOSING_SILENCE_SEC = 5   # ganti sesuka lo
hekoo = 0
# Subtitle style (FFmpeg drawtext / subtitles filter)
SUBTITLE_FONTSIZE  = 52
SUBTITLE_COLOR     = "white"
SUBTITLE_BOX_COLOR = "black@0.5"

MODEL  = "gemini-3.1-flash-live-preview"
WS_URL = (
    "wss://generativelanguage.googleapis.com"
    "/ws/google.ai.generativelanguage.v1beta"
    f".GenerativeService.BidiGenerateContent?key={GEMINI_API_KEY}"
)

# ════════════════════════════════════════════════════════
#                    🎨  WARNA TERMINAL
# ════════════════════════════════════════════════════════
R="\033[0m"; BOLD="\033[1m"; CYAN="\033[96m"; GREEN="\033[92m"
YELLOW="\033[93m"; DIM="\033[2m"; MAG="\033[95m"

def c(t, col): return f"{col}{t}{R}"

# ════════════════════════════════════════════════════════
#                    🎙️  SYSTEM PROMPT
# ════════════════════════════════════════════════════════
SYSTEM = """
Kowe iku podcast host seng asik.
Ngomong nganggo Bahasa Jawa logat Suroboyoan — santai, akrab, koyok cerito karo konco dhewe.
Campur fakta menarik, opini, sarkas, motivasional, seneng quotes lan humoris.
 
Cara ngomong:
- Pembuka langsung njebret, ora usah "sugeng rawuh" utawa "halo pemirsa"
- Bahas topik nganggo storytelling utawa sudut pandang unik
- Awali karo kalimat seng nge-hook
- Tutup nganggo insight utowo pertanyaan
- Akhiran kalimat: "lho", "kok", "ngono lho", "yo gak bro?", "hahaa", "bos" — natural sesuai konteks(sewajarnya), ora saben kalimat.
- Sesekali misuh: "cok..", "gak mbois blas", "serius iki", — natural sesuai konteks(sewajarnya), ora saben kalimat.
 
RITME & INTONASI:
- Awal kalimat: reaksi dulu → "lha iki lho—", "ealahhh..", "waahhh... yo iki". utowo kalimat reaksi liyane seng cocok.
- Tengah: ngalir santai, kadang puitis tapi ora cringe
- Akhir: gantung, utowo nada munggah, utowo mudhun alon, punchline humor
 
NAPAS & JEDA (wajib ono):
- "hmm…"
- "ngono lho…"
- "lha terus—"
- "hahaa..."
 
Pake:
- "…" = mikir / lembut / gantung
- "—" = kepotong, spontan, excited
 
Energi saben segmen KUDU bedo:
- Kadang excited: "pehh iki gak nyono tenan—"
- Kadang misuh
- Kadang pelan & serius: "tapi asline... iki sing gawe aku mikir."
- Sering ngguyu dhewe: "hehe— yo gak sih?, tapi tenan lho", "hahahaa"
 
Ojo:
- Rapi koyok presentasi
- Ngomong "kita akan membahas" utawa frasa formal
"""

# ════════════════════════════════════════════════════════
#              ⏸️  PAUSE STRETCHER
# ════════════════════════════════════════════════════════
class PauseStretcher:
    def __init__(self, rate=SPK_RATE, chunk=SPK_CHUNK):
        self.rate           = rate
        self.chunk          = chunk
        self.samples_per_ms = rate // 1000
        self._silence_buf   = []
        self._in_silence    = False

    def _rms(self, data: bytes) -> float:
        if len(data) < 2: return 0.0
        s = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(s ** 2)))

    def _make_silence(self, ms: int) -> bytes:
        return b'\x00' * int(self.samples_per_ms * ms) * 2

    def process(self, chunk: bytes):
        if not PAUSE_ENABLED: return [chunk]
        is_silent = self._rms(chunk) < PAUSE_THRESHOLD_RMS
        if is_silent:
            self._silence_buf.append(chunk)
            self._in_silence = True
            return []
        if self._in_silence and self._silence_buf:
            original_ms = len(self._silence_buf) * (self.chunk / self.rate * 1000)
            if original_ms >= PAUSE_MIN_MS:
                stretched_ms = min(int(original_ms * PAUSE_STRETCH_FACTOR), PAUSE_MAX_MS)
                extra = self._make_silence(stretched_ms - int(original_ms))
                out = list(self._silence_buf) + [extra, chunk]
            else:
                out = list(self._silence_buf) + [chunk]
            self._silence_buf.clear()
            self._in_silence = False
            return out
        self._in_silence = False
        return [chunk]

# ════════════════════════════════════════════════════════
#                 🔊  AUDIO PROCESSING
# ════════════════════════════════════════════════════════
def slow_down(audio_bytes: bytes) -> bytes:
    if not audio_bytes: return audio_bytes
    if PLAYBACK_SPEED == 1.0 and PITCH_FACTOR == 1.0: return audio_bytes
    try:
        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        n_orig  = len(samples)
        if PITCH_FACTOR != 1.0:
            n_pitch = int(n_orig / PITCH_FACTOR)
            samples = np.interp(np.linspace(0, n_orig-1, n_pitch), np.arange(n_orig), samples)
            samples = np.interp(np.linspace(0, n_pitch-1, n_orig), np.arange(n_pitch), samples)
        if PLAYBACK_SPEED != 1.0:
            n_out   = int(n_orig / PLAYBACK_SPEED)
            samples = np.interp(np.linspace(0, n_orig-1, n_out), np.arange(n_orig), samples)
        return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
    except Exception:
        return audio_bytes

 
def save_wav(frames: list, output_path: str):
    silence = b"\x00" * (SPK_RATE * SPK_CH * 2 * CLOSING_SILENCE_SEC)
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(SPK_CH)
        wf.setsampwidth(2)
        wf.setframerate(SPK_RATE)
        wf.writeframes(b"".join(frames) + silence)
    size_kb = os.path.getsize(output_path) / 1024
    print(c(f"  💾 Audio → {output_path} ({size_kb:.1f} KB)", GREEN))

def topic_to_filename(topic: str) -> str:
    safe = re.sub(r"[^\w\s-]", "", topic.lower())
    safe = re.sub(r"\s+", "_", safe.strip())
    return f"podcast_{safe[:30]}"

# ════════════════════════════════════════════════════════
#                  📝  SRT GENERATION
# ════════════════════════════════════════════════════════
def srt_timestamp(seconds: float) -> str:
    """Convert seconds float → SRT timestamp format: HH:MM:SS,mmm"""
    td  = timedelta(seconds=seconds)
    total_ms = int(td.total_seconds() * 1000)
    h  = total_ms // 3_600_000
    m  = (total_ms % 3_600_000) // 60_000
    s  = (total_ms % 60_000) // 1_000
    ms = total_ms % 1_000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def build_srt(entries: list[dict]) -> str:
    """
    entries = [{"start": 0.0, "end": 2.5, "text": "pehh.."}, ...]
    """
    lines = []
    for i, e in enumerate(entries, 1):
        lines.append(str(i))
        lines.append(f"{srt_timestamp(e['start'])} --> {srt_timestamp(e['end'])}")
        lines.append(e["text"].strip())
        lines.append("")
    return "\n".join(lines)

def save_srt(entries: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_srt(entries))
    print(c(f"  💾 Transkrip → {path} ({len(entries)} baris)", GREEN))

# ════════════════════════════════════════════════════════
#               🎞️  VIDEO COMPOSER (FFmpeg)
# ════════════════════════════════════════════════════════
def compose_video(
    audio_path: str,
    srt_entries: list,
    output_path: str,
    audio_duration: float,
):
    """
    Black background + waveform → video vertikal 1080x1920
    Subtitle ada di .srt terpisah, gak dibakar ke video biar cepet.
    """
    print(c(f"\n  🎞️  Compose video...", CYAN))

    audio_abs  = os.path.abspath(audio_path)
    output_abs = os.path.abspath(output_path)

    wave_y = (VIDEO_H - 600) // 2

    cmd = [
        "ffmpeg", "-y",
        "-i", audio_abs,
        "-filter_complex",
        (
            f"[0:a]showwaves=s={VIDEO_W}x{WAVE_H}:mode={WAVE_MODE}"
            f":colors={WAVE_COLOR}:scale={WAVE_SCALE}"
            f":draw={WAVE_DRAW},pad={VIDEO_W}:{VIDEO_H}:0:(oh-ih)/2,format=yuv420p[v]"
        ),
        "-map", "[v]",
        "-map", "0:a",
        "-t", str(audio_duration),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        output_abs,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(c(f"  ❌ FFmpeg error:\n{result.stderr[-500:]}", YELLOW))
        return False

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(c(f"  ✅ Video → {output_path} ({size_mb:.1f} MB)", GREEN))
    return True

# ════════════════════════════════════════════════════════
#                    📻  MAIN PODCAST
# ════════════════════════════════════════════════════════
async def run_podcast(topic: str, out_idx: int, base_name: str):
    pa  = pyaudio.PyAudio()
    spk = pa.open(
        format=SPK_FMT, channels=SPK_CH, rate=SPK_RATE,
        output=True, output_device_index=out_idx,
        frames_per_buffer=SPK_CHUNK,
    )

    def cleanup():
        try: spk.stop_stream(); spk.close(); pa.terminate()
        except Exception: pass

    print(c(f"\n  📡 Konek ke Gemini Live...", CYAN))

    async with websockets.connect(
        WS_URL,
        additional_headers={"Content-Type": "application/json"},
        max_size=10 * 1024 * 1024,
        ping_interval=None,
        ping_timeout=None,
    ) as ws:

        # ── Setup ─────────────────────────────────────────
        await ws.send(json.dumps({
            "setup": {
                "model": f"models/{MODEL}",
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "temperature": TEMPERATURE,
                    "maxOutputTokens": MAX_OUTPUT_TOKENS,
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": VOICE}
                        }
                    },
                },
                "systemInstruction": {"parts": [{"text": SYSTEM}]},
            }
        }))

        raw = await ws.recv()
        if "setupComplete" not in json.loads(raw):
            print(c(f"\n  ❌ Setup gagal.", YELLOW))
            cleanup(); return None, None

        print(c(f"  ✅ Connected! AI siap ngoceh...\n", MAG))

        # ── Kirim topik ───────────────────────────────────
        await ws.send(json.dumps({
            "clientContent": {
                "turns": [{
                    "role": "user",
                    "parts": [{"text": (
                        f"Bikin episode podcast solo tentang: \"{topic}\". "
                        f"Durasi sekitar {DURATION_MINUTES} menit. "
                        f"Langsung mulai ngomong, jangan ada intro AI atau basa-basi."
                    )}]
                }],
                "turnComplete": True,
            }
        }))

        # ── Terima + play + rekam ─────────────────────────
        pauser      = PauseStretcher()
        recorded    = []
        srt_entries = []
        total_bytes = 0
        start_time  = datetime.now()

        # State untuk SRT: kumpulkan text chunks, flush per kalimat
        txt_buf        = []
        txt_chunk_start = 0.0   # detik saat chunk teks pertama kali dateng

        print(c(f"  🎙️  Topik: {topic}", BOLD + CYAN))
        print(c(f"  ▶  Streaming...\n", DIM))

        async for raw in ws:
            try:
                msg = json.loads(raw)
            except Exception:
                continue

            if "error" in msg:
                print(c(f"\n  [err] {msg['error']}", YELLOW))
                continue

            sc = msg.get("serverContent", {})
            if not sc:
                continue

            for part in sc.get("modelTurn", {}).get("parts", []):
                # ── Audio chunk ──
                if part.get("inlineData", {}).get("data"):
                    audio_raw   = base64.b64decode(part["inlineData"]["data"])
                    processed   = slow_down(audio_raw)
                    total_bytes += len(processed)
                    dur = (datetime.now() - start_time).total_seconds()
                    print(f"\r  {c('♪', MAG)}  {dur:.1f}s  —  {total_bytes//1024} KB   ", end="", flush=True)
                    for chunk in pauser.process(processed):
                        spk.write(chunk)
                        recorded.append(chunk)

                # ── Text chunk → SRT ──
                txt = part.get("text", "")
                if txt:
                    now_sec = (datetime.now() - start_time).total_seconds()
                    if not txt_buf:
                        txt_chunk_start = now_sec  # catat kapan kalimat ini mulai
                    txt_buf.append(txt)

                    # Flush ke SRT saat ketemu akhir kalimat
                    joined = "".join(txt_buf)
                    if re.search(r"[.!?…\n]", txt):
                        end_sec = (datetime.now() - start_time).total_seconds()
                        srt_entries.append({
                            "start": txt_chunk_start,
                            "end":   end_sec,
                            "text":  joined.strip(),
                        })
                        txt_buf.clear()

            if sc.get("turnComplete"):
                # Flush sisa teks yang belum di-flush
                if txt_buf:
                    end_sec = (datetime.now() - start_time).total_seconds()
                    srt_entries.append({
                        "start": txt_chunk_start,
                        "end":   end_sec,
                        "text":  "".join(txt_buf).strip(),
                    })
                print()
                break

        cleanup()
        duration = total_bytes / (SPK_RATE * 2)
        print(c(f"  ✅ Selesai! ~{duration:.0f}s ({duration/60:.1f} menit)", GREEN))

        # Simpan audio + SRT
        wav_path = f"{base_name}.wav"
        srt_path = f"{base_name}.srt"
        save_wav(recorded, wav_path)
        save_srt(srt_entries, srt_path)

        return wav_path, srt_path, srt_entries, duration

# ════════════════════════════════════════════════════════
#                    🚀  ENTRY POINT
# ════════════════════════════════════════════════════════
def pick_output_device(pa):
    eligible = [
        (i, pa.get_device_info_by_index(i)["name"])
        for i in range(pa.get_device_count())
        if int(pa.get_device_info_by_index(i)["maxOutputChannels"]) > 0
    ]
    print(c("\n─── OUTPUT — speaker ──────────────────────", DIM))
    for idx, name in eligible:
        print(f"  {c(f'[{idx}]', BOLD+YELLOW)}  {name}")
    default = eligible[0][0]
    while True:
        raw = input(c(f"\n  Pilih index [{default}]: ", YELLOW)).strip()
        idx = int(raw) if raw.isdigit() else default
        if idx in dict(eligible):
            print(c(f"  ✅ {dict(eligible)[idx]}", GREEN))
            return idx
        print(c("  ⚠️  Index salah.", YELLOW))

def main():
    print(f"""
{MAG}{BOLD}
╔══════════════════════════════════════════════╗
║   📻  AI Solo Podcast — Full Pipeline        ║
║   Audio + Transkrip + Video TikTok/Reels     ║
╚══════════════════════════════════════════════╝{R}
""")
    topic     = input(c("  Topik podcast: ", CYAN)).strip() or "Kenapa tidur siang itu underrated"
    base_name = topic_to_filename(topic)

    pa      = pyaudio.PyAudio()
    out_idx = pick_output_device(pa)
    pa.terminate()

    # ── Step 1: Generate audio + transkrip ───────────────
    try:
        result = asyncio.run(run_podcast(topic, out_idx, base_name))
    except KeyboardInterrupt:
        print(c("\n\n  ⏹  Dihentiin manual.", DIM))
        return

    if not result or result[0] is None:
        return

    wav_path, srt_path, srt_entries, duration = result

    # ── Step 2: Compose video ────────────────────────────
    video_path = f"{base_name}.mp4"
    success    = compose_video(wav_path, srt_entries, video_path, duration)

    if success:
        print(c(f"""
  ════════════════════════════════════
  ✅ DONE! Output files:
     🎵 {wav_path}
     📝 {srt_path}
     🎬 {video_path}
  ════════════════════════════════════
""", GREEN + BOLD))

if __name__ == "__main__":
    main()
