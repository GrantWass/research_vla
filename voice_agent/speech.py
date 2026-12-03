"""Push-to-talk speech input: Enter starts recording, Enter stops, faster-whisper transcribes.

  voice_agent/.venv/bin/python -m voice_agent.speech              # talk, see the transcript
  voice_agent/.venv/bin/python -m voice_agent.speech --file x.wav # transcribe a file
  voice_agent/.venv/bin/python -m voice_agent.speech --list       # input devices (PulseAudio)

Audio is recorded at 16 kHz mono. By default the first USB microphone is found and read
directly with ALSA (`arecord -D plughw:<card>,0`): through PulseAudio (`parecord`) the
Mini Mic Pro receiver gave only silence, directly it works (2026-11-24). --mic takes an ALSA
device (`plughw:2,0`) or a PulseAudio source name (from --list, recorded with parecord). Whisper runs on the
GPU (float16), falling back to the CPU (int8) if CUDA can't load. The prompt primes
it with the demo's object names so "needoh" and "Rubik's cube" come out right.

A terminal can't see a key being released, so "push to talk" is Enter to start
and Enter to stop. Typing text instead of pressing Enter uses that text as the
command (handy when the room is loud).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile
import time

VOCAB = ("Commands to a robot arm about a yellow rubber duck, an orange, a bowl, a Rubik's cube "
         "and a blue NeeDoh squishy ball: pick up the duck, put the orange in the bowl, push the "
         "Rubik's cube left, push the bowl forward, take the duck out of the bowl, put the NeeDoh "
         "next to the orange.")
DEFAULT_MODEL = "small.en"


def cuda_lib_dirs() -> list[str]:
    """cuBLAS / cuDNN shipped as pip wheels (nvidia-*-cu12) in this venv."""
    try:
        import nvidia
    except ImportError:
        return []
    return sorted({d for base in nvidia.__path__ for d in glob.glob(os.path.join(base, "*", "lib"))
                   if any(k in d for k in ("cublas", "cudnn"))})


def ensure_cuda_libs() -> None:
    """ctranslate2 dlopens cuDNN by name, so its directory must be on LD_LIBRARY_PATH when
    the process starts: re-exec once with it added (no-op if already there)."""
    dirs = cuda_lib_dirs()
    have = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    if dirs and not all(d in have for d in dirs):
        env = dict(os.environ, LD_LIBRARY_PATH=":".join(dirs + [h for h in have if h]))
        # sys.orig_argv keeps "-m voice_agent.agent": re-running sys.argv would start the
        # module as a plain script and break its package imports
        os.execve(sys.executable, getattr(sys, "orig_argv", [sys.executable, *sys.argv]), env)


class Transcriber:
    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto"):
        # onnxruntime (Silero VAD) prints a GPU device_discovery warning from C++ at import on
        # aarch64; mute fd 2 just for that import, then keep its logger at ERROR.
        saved = os.dup(2)
        try:
            with open(os.devnull, "w") as null:
                os.dup2(null.fileno(), 2)
                import onnxruntime
            onnxruntime.set_default_logger_severity(3)
        except ImportError:
            pass
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        from faster_whisper import WhisperModel

        self.device = "cpu"
        if device in ("auto", "cuda"):
            try:
                self.model = WhisperModel(model, device="cuda", compute_type="float16")
                self.device = "cuda"
            except Exception as e:  # noqa: BLE001  no usable CUDA: fall back
                if device == "cuda":
                    raise
                pass  # no CUDA build of CTranslate2 (e.g. aarch64): CPU is fine for small.en
        if self.device == "cpu":
            self.model = WhisperModel(model, device="cpu", compute_type="int8")
        self.name = model

    def __call__(self, wav: str) -> str:
        segments, _ = self.model.transcribe(wav, language="en", beam_size=5, vad_filter=True,
                                            initial_prompt=VOCAB)
        return " ".join(s.text.strip() for s in segments).strip()


def usb_capture_cards() -> list[tuple[int, str]]:
    """(card index, name) of USB capture devices, from `arecord -l`."""
    out = subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
    cards = []
    for line in out.splitlines():
        m = re.match(r"card (\d+): (\S+) \[(.*?)\], device (\d+)", line)
        if m and "usb" in (m.group(2) + m.group(3)).lower() and m.group(4) == "0":
            cards.append((int(m.group(1)), m.group(3)))
    return cards


def list_mics() -> list[str]:
    alsa = [f"plughw:{i},0    ({name}, USB, recorded directly)" for i, name in usb_capture_cards()]
    out = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True).stdout
    pulse = [line.split("\t")[1] + "    (PulseAudio)" for line in out.splitlines()
             if "\t" in line and ".monitor" not in line.split("\t")[1]]
    return alsa + pulse


def record_cmd(mic: str | None, rate: int) -> list[str]:
    """The recorder for --mic: ALSA device -> arecord; PulseAudio source -> parecord;
    none -> the first USB mic via arecord, else PulseAudio's default input."""
    if mic is None:
        usb = usb_capture_cards()
        mic = f"plughw:{usb[0][0]},0" if usb else None
    if mic and (mic.startswith(("hw:", "plughw:", "default", "sysdefault"))):
        return ["arecord", "-q", "-D", mic, "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "wav"]
    cmd = ["parecord", "--file-format=wav", f"--rate={rate}", "--channels=1"]
    return cmd + ([f"--device={mic}"] if mic else [])


class PushToTalk:
    """Enter starts, Enter stops. Returns ("audio", wav path), ("text", typed), or ("quit", "")."""

    def __init__(self, mic: str | None = None, rate: int = 16000):
        self.mic, self.rate = mic, rate
        self._pick()

    def _pick(self) -> None:
        """No --mic: find the USB mic again before every recording, so a replugged mic (new card
        number) keeps working."""
        self.cmd = record_cmd(self.mic, self.rate)
        self.device = next((a for a in self.cmd if a.startswith(("plughw:", "hw:", "--device="))),
                           "default input")

    def listen(self, prompt: str = "[Enter] to talk, or type a command (q quits)> ",
               recording: str = "  recording... [Enter] to stop ") -> tuple[str, str]:
        try:
            typed = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):  # Ctrl-C / Ctrl-D at the prompt: quit
            print()
            return "quit", ""
        if typed.lower() in ("q", "quit", "exit"):
            return "quit", ""
        if typed:
            return "text", typed
        if self.mic is None:
            self._pick()
        wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        rec = subprocess.Popen(self.cmd + [wav], stderr=subprocess.PIPE, text=True)
        t0 = time.time()
        try:
            input(recording)
        finally:
            rec.terminate()
            _, err = rec.communicate(timeout=5)
        if time.time() - t0 < 0.3 or not os.path.getsize(wav) > 1000:
            raise RuntimeError(f"no audio recorded{': ' + err.strip() if err and err.strip() else ''}")
        return "audio", wav


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mic", help="ALSA device (plughw:2,0) or PulseAudio source (see --list); "
                                  "default: the first USB mic, read directly")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="whisper model (tiny.en, base.en, small.en, medium.en)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--file", help="transcribe this audio file and exit")
    ap.add_argument("--list", action="store_true", help="list input devices and exit")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(list_mics()) or "no input devices")
        return 0
    ensure_cuda_libs()
    t0 = time.time()
    stt = Transcriber(a.model, a.device)
    print(f"whisper {a.model} on {stt.device} (loaded in {time.time() - t0:.1f} s)")
    if a.file:
        t0 = time.time()
        print(f"{stt(a.file)!r}  ({time.time() - t0:.2f} s)")
        return 0
    ptt = PushToTalk(a.mic)
    print(f"microphone: {ptt.device}")
    while True:
        kind, val = ptt.listen()
        if kind == "quit":
            return 0
        if kind == "text":
            print(f"typed: {val!r}")
            continue
        t0 = time.time()
        print(f"heard: {stt(val)!r}  ({time.time() - t0:.2f} s)")
        os.unlink(val)


if __name__ == "__main__":
    sys.exit(main())
