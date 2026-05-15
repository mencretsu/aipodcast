"""
AI Solo Podcast — Gemini Live (Raw WebSocket)
AI ngoceh sendiri bahas topik, langsung kedengeran + kerekam sekaligus.

Requirements:
    pip install pyaudio websockets numpy

Usage:
    python ai_podcast.py

    cara wong tuo ben ngerti pola pikir anake seng gen z
"""

import asyncio
import base64
import json
import os
import re
import wave
from datetime import datetime

import numpy as np
import pyaudio
import websockets

# ════════════════════════════════════════════════════════
#                      ⚙️  CONFIG
# ════════════════════════════════════════════════════════
API_KEY   = ""   

VOICE             = "Kore"
TEMPERATURE       = 1.18
PLAYBACK_SPEED    = 1.16
PITCH_FACTOR      = 1
DURATION_MINUTES  = 5       # Target durasi podcast dalam menit x5
MAX_OUTPUT_TOKENS = 4500    # ~1 menit per 500 token, hard limit

PAUSE_ENABLED        = True
PAUSE_THRESHOLD_RMS  = 80
PAUSE_MIN_MS         = 80
PAUSE_STRETCH_FACTOR = 2.5
PAUSE_MAX_MS         = 2200

SPK_RATE  = 24_000
SPK_CH    = 1
SPK_FMT   = pyaudio.paInt16
SPK_CHUNK = 512

MODEL  = "gemini-3.1-flash-live-preview"
WS_URL = (
    "wss://generativelanguage.googleapis.com"
    "/ws/google.ai.generativelanguage.v1beta"
    f".GenerativeService.BidiGenerateContent?key={API_KEY}"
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
Ngomong nganggo Bahasa Jawa Suroboyoan — santai, akrab, kayak crita karo konco dhewe.
Campur fakta paling menarik, opini, agak sarkas, motivasional, seneng quotes lan humoris.
 
Cara ngomong:
- Pembuka langsung njebret liar, ora usah "sugeng rawuh" utawa "halo pemirsa"
- Bahas topik nganggo storytelling utawa sudut pandang unik
- Tutup nganggo insight utawa pitakon sing gawe mikir
- Akhiran kalimat: "lho", "to", "kok", "tho", "ngono lho", "yo ra bro", "hahaa", "bos"
- Sesekali: "cok matanee", "ra mashook blas", "guendeng", "jamputt..", "ra mbois..", "biyuhh","wassikk..",
  "serius iki", "ndlogo' hahaa" — natural sesuai konteks(sewajarnya), ora saben kalimat.
 
RITME & INTONASI:
- Awal kalimat: reaksi dulu → "lha iki lho—", "nah iki", "johh..", "ealahhh..", "waahhh... yo iki"
- Tengah: ngalir santai
- Akhir: gantung, utowo nada munggah, utawa mudhun alon
 
NAPAS & JEDA (wajib ana):
- "hmm…"
- "joh"
- "eh—"
- "ngono lho…"
- "lha terus—"
- "hahaa..."
 
Pake:
- "…" = mikir / lembut / gantung
- "—" = kepotong, spontan, excited
 
Energi saben segmen KUDU beda:
- Kadang excited: "jan iki ra nyono tenan—"
- Kadang pelan & serius: "tapi sebenernya… iki sing gawe aku mikir."
- Sering ngguyu dhewe: "hehe— yo ra sih, tapi beneran lho", "hahahaa"
 
Ojo:
- Rapi koyok presentasi
- Ngomong "kita akan membahas" utawa frasa formal
- Saben kalimat dowo-dowo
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
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(SPK_CH)
        wf.setsampwidth(2)
        wf.setframerate(SPK_RATE)
        wf.writeframes(b"".join(frames))
    size_kb = os.path.getsize(output_path) / 1024
    print(c(f"\n  💾 Tersimpan → {output_path} ({size_kb:.1f} KB)", GREEN))

def topic_to_filename(topic: str) -> str:
    safe = re.sub(r"[^\w\s-]", "", topic.lower())
    safe = re.sub(r"\s+", "_", safe.strip())
    return f"podcast_{safe}.wav"

# ════════════════════════════════════════════════════════
#                    📻  MAIN PODCAST
# ════════════════════════════════════════════════════════
async def run_podcast(topic: str, out_idx: int, output_path: str):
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
        ping_interval=20,
        ping_timeout=60,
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
            cleanup(); return

        print(c(f"  ✅ Connected! AI siap ngoceh...\n", MAG))

        # ── Kirim topik ───────────────────────────────────
        await ws.send(json.dumps({
            "clientContent": {
                "turns": [{
                    "role": "user",
                    "parts": [{"text": (
                        f"Bikin episode podcast tentang: \"{topic}\". "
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
        total_bytes = 0
        start_time  = datetime.now()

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
                if part.get("inlineData", {}).get("data"):
                    audio_raw   = base64.b64decode(part["inlineData"]["data"])
                    processed   = slow_down(audio_raw)
                    total_bytes += len(processed)
                    dur = (datetime.now() - start_time).total_seconds()
                    print(f"\r  {c('♪', MAG)}  {dur:.1f}s  —  {total_bytes//1024} KB   ", end="", flush=True)
                    for chunk in pauser.process(processed):
                        spk.write(chunk)
                        recorded.append(chunk)

            if sc.get("turnComplete"):
                print()
                break

        cleanup()
        duration = total_bytes / (SPK_RATE * 2)
        print(c(f"  ✅ Selesai! ~{duration:.0f}s ({duration/60:.1f} menit)", GREEN))
        save_wav(recorded, output_path)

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
╔══════════════════════════════════════════╗
║   📻  AI Solo Podcast — Gemini Live      ║
║   Play + Record sekaligus                ║
╚══════════════════════════════════════════╝{R}
""")
    topic = input(c("  Topik podcast: ", CYAN)).strip() or "Kenapa tidur siang itu underrated"
    output_path = input(c(f"  Output file [{topic_to_filename(topic)}]: ", YELLOW)).strip() or topic_to_filename(topic)

    pa      = pyaudio.PyAudio()
    out_idx = pick_output_device(pa)
    pa.terminate()

    try:
        asyncio.run(run_podcast(topic, out_idx, output_path))
    except KeyboardInterrupt:
        print(c("\n\n  ⏹  Dihentiin manual.", DIM))

if __name__ == "__main__":
    main()
