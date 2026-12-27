import os
import queue
import select
import shutil
import subprocess
import tempfile
import threading
import time
import atexit
import wave
from pathlib import Path
from typing import Callable, Optional

from lib.Threads import Process

# Paths (Assuming same structure)
LIB_PATH = Path(__file__).parent.resolve() / "piper"
MODELS_PATH = LIB_PATH / "models"
PIPER_BIN = LIB_PATH / "dist" / "piper"


class _Utterance:
    """One queued utterance. Synthesized audio is buffered here until it's
    this utterance's turn to play."""

    def __init__(self, text: str):
        self.text = text
        self.audio: Optional[bytes] = None
        self.error: Optional[Exception] = None
        self.ready = threading.Event()


class Voice:
    def __init__(
            self,
            voice_model_name="en_US-danny-low.onnx",
            voice_sample_rate=16000,
            noise_scale: Optional[float] = None,
            noise_w: Optional[float] = None,
            on_speak: Optional[Callable[[bool], None]] = None,
            on_playback: Optional[Callable[[bool], None]] = None,
            debug: bool = False,
        ):
        self._debug = debug
        self._model_path = MODELS_PATH / f"{voice_model_name}.onnx"
        self._sample_rate = voice_sample_rate

        # Extra Piper synthesis flags shared by the warm and one-shot
        # processes. Unset values are left out, so Piper falls back to the
        # defaults in the voice's .onnx.json.
        self._piper_args = ["--model", str(self._model_path)]
        if noise_scale is not None:
            self._piper_args += ["--noise_scale", str(noise_scale)]
        if noise_w is not None:
            self._piper_args += ["--noise_w", str(noise_w)]
        self._aplay = None
        self._piper = None
        self._piper_dir = None
        self._warm_failures = 0

        # Utterances are queued here in call order; a single warm worker
        # plays them out strictly one at a time, in that order, while
        # synthesis for later utterances can run concurrently in the background.
        self._playback_queue = queue.Queue()
        self._playback_process = Process()
        self._playback_process.run(self._playback_worker)

        # Utterances to synthesize are queued here too, and drained by one
        # warm, long-lived worker (via lib.Threads.Process) instead of
        # spinning up a new thread for every chunk.
        self._synthesis_queue = queue.Queue()
        self._synthesis_process = Process()
        self._synthesis_process.run(self._synthesis_worker)

        # Callback handlers
        self.__on_speak = on_speak
        self.__on_playback = on_playback

        if not PIPER_BIN.exists():
            print(f"[Voice Warning]: Piper binary not found at {PIPER_BIN}")
            return

        os.chmod(PIPER_BIN, 0o755)

        # Start the warm Piper process now, so its voice model loads during
        # startup rather than on the first thing the robot says.
        try:
            self._ensure_piper()
        except Exception as e:
            print(f"[Voice Warning]: Persistent Piper failed to start ({e}); using one-shot synthesis")

        # Safety net for abnormal exits; the normal shutdown path is
        # Robot.stop() (main.py), which calls wait_until_idle()/stop() in
        # coordination with Mind and the rest of the system. Voice must not
        # install its own SIGINT/SIGTERM handler: doing so replaces the
        # process-wide default handler and calling exit(0) from it bypasses
        # Robot.stop() entirely, so Mind never gets a chance to release the
        # LLM/device safely.
        atexit.register(self.stop)

    def say(self, text):
        """Queue one utterance for speech.

        Both queues are fed immediately (never blocking); the warm synthesis
        and playback workers pick utterances up in the order they were queued.
        """
        if not text or not text.strip():
            return
        utterance = _Utterance(text)
        self._playback_queue.put(utterance)
        self._synthesis_queue.put(utterance)

    def _synthesis_worker(self):
        """Warm worker: runs for Voice's whole lifetime, synthesizing queued
        utterances one at a time instead of starting/stopping a thread and a
        Piper process for every chunk.
        """
        while True:
            utterance = self._synthesis_queue.get()
            try:
                if utterance is None:
                    break
                self._synthesize(utterance)
            finally:
                self._synthesis_queue.task_done()

    def _synthesize(self, utterance: "_Utterance"):
        """Run Piper for one utterance and buffer its raw PCM output.

        is_speaking (on_speak) brackets this synthesis step, not playback, so
        the next utterance can start synthesizing as soon as this one is
        done, even while its audio is still queued or playing. The actual
        speaker-output window is bracketed separately by on_playback (see
        _playback_worker) - that's the one that matters for muting Ears
        against the robot's own voice.
        """
        if self.__on_speak:
            self.__on_speak(True)

        started_at = time.perf_counter()

        # Piper reads one utterance per line - flatten any newlines.
        text = " ".join(utterance.text.split())

        try:
            if self._warm_failures >= self._MAX_WARM_FAILURES:
                utterance.audio = self._synthesize_oneshot(text)
            else:
                try:
                    utterance.audio = self._synthesize_warm(text)
                    self._warm_failures = 0
                except Exception as e:
                    self._warm_failures += 1
                    print(f"[Voice Warning]: Warm Piper failed ({e}), using one-shot synthesis")
                    self._stop_piper()
                    utterance.audio = self._synthesize_oneshot(text)
        except Exception as e:
            utterance.error = e
        finally:
            if self._debug:
                elapsed = time.perf_counter() - started_at
                print(
                    f"[Voice] Synthesized {len(utterance.text)} chars in {elapsed:.3f}s"
                )

            if self.__on_speak:
                self.__on_speak(False)
            utterance.ready.set()

    # First synthesis can include the model load if the warm process was
    # (re)started just now, so allow plenty of time before giving up on it.
    _WARM_SYNTH_TIMEOUT_S = 20
    # After this many failures in a row, stop retrying the warm process
    # and stick with one-shot synthesis, rather than paying the timeout
    # on every utterance.
    _MAX_WARM_FAILURES = 3

    def _ensure_piper(self):
        """Start (or restart) the long-lived Piper process.

        Spawning Piper per utterance reloads the ONNX voice model every
        time, which costs more than synthesizing a short clause. Instead one
        process stays up in --output_dir mode: each stdin line becomes a WAV
        file in that directory, and Piper prints the file's path on stdout
        once it's written - which also tells us where one utterance ends.
        """
        if self._piper and self._piper.poll() is None:
            return self._piper

        if not self._piper_dir or not os.path.isdir(self._piper_dir):
            # Prefer RAM-backed /dev/shm so the WAV round trip never touches the SD card.
            base = "/dev/shm" if os.path.isdir("/dev/shm") else None
            self._piper_dir = tempfile.mkdtemp(prefix="robot-piper-", dir=base)

        self._piper = subprocess.Popen(
            [str(PIPER_BIN), *self._piper_args, "--output_dir", self._piper_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return self._piper

    def _synthesize_warm(self, text: str) -> bytes:
        """Synthesize via the warm Piper process; returns raw PCM frames."""
        proc = self._ensure_piper()
        proc.stdin.write(text + "\n")
        proc.stdin.flush()

        ready, _, _ = select.select([proc.stdout], [], [], self._WARM_SYNTH_TIMEOUT_S)
        if not ready:
            raise TimeoutError(f"no output after {self._WARM_SYNTH_TIMEOUT_S}s")

        wav_path = proc.stdout.readline().strip()
        if not wav_path:
            raise RuntimeError(f"Piper exited (code {proc.poll()})")

        try:
            with wave.open(wav_path, "rb") as wav:
                return wav.readframes(wav.getnframes())
        finally:
            try:
                os.remove(wav_path)
            except OSError:
                pass

    def _synthesize_oneshot(self, text: str) -> bytes:
        """Fallback: one Piper process for this utterance only (reloads the model)."""
        proc = subprocess.Popen(
            [str(PIPER_BIN), *self._piper_args, "--output_raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        audio, _ = proc.communicate(input=f"{text}\n".encode("utf-8"))
        return audio

    def _stop_piper(self):
        proc = self._piper
        self._piper = None
        if not proc:
            return
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _playback_worker(self):
        """Plays queued utterances strictly in order, one at a time.

        Each utterance's synthesized audio is buffered (via `ready`/`audio`)
        until playback of every earlier-queued utterance has finished.
        """
        while True:
            utterance = self._playback_queue.get()
            try:
                if utterance is None:
                    break

                utterance.ready.wait()

                if utterance.error:
                    print(f"[Voice Error]: {utterance.error}")
                    continue
                if not utterance.audio:
                    continue

                if self.__on_playback:
                    self.__on_playback(True)
                try:
                    self._aplay = subprocess.Popen(
                        ["aplay", "-r", str(self._sample_rate), "-f", "S16_LE", "-t", "raw"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self._aplay.communicate(input=utterance.audio)
                except Exception as e:
                    print(f"[Voice Error]: {e}")
                finally:
                    self._aplay = None
                    if self.__on_playback:
                        self.__on_playback(False)
            finally:
                self._playback_queue.task_done()

    def wait_until_idle(self, timeout: float = 5.0):
        """Block (up to `timeout` seconds) until every utterance queued so
        far has finished synthesizing and playing.

        Without this, a shutdown right after `say()` (e.g. a goodbye phrase
        followed by Ctrl+C) can kill the daemon worker threads before Piper
        or aplay ever produce sound - the log line prints instantly, but the
        actual synthesis/playback work is still in flight.
        """
        done = threading.Event()

        def _join():
            self._synthesis_queue.join()
            self._playback_queue.join()
            done.set()

        threading.Thread(target=_join, daemon=True).start()
        done.wait(timeout)

    def stop(self):
        """Clean shutdown of subprocesses."""
        print("[Voice]: Shutting down TTS engine...")
        if self._aplay:
            self._aplay.terminate()
            try:
                self._aplay.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        self._synthesis_queue.put(None)
        self._playback_queue.put(None)
        self._stop_piper()
        if self._piper_dir:
            shutil.rmtree(self._piper_dir, ignore_errors=True)
            self._piper_dir = None
