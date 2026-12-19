"""Runs WhisperClient (Hailo Speech2Text) in its own child process.

HailoRT's Python bindings hold the GIL while they work - loading the HEF
onto the AI HAT+ and every generate_all_text() call (sending audio,
waiting on the accelerator, reading results back). In-process, that froze
every other Python thread for the duration: the eyes animation stalled,
and the mic capture loop stopped draining arecord. Out-of-process, the
parent just blocks on a socket read (which releases the GIL) while the
child does the Hailo work, so the rest of the robot keeps running.

The child is a plain script (`python whisper_process.py <fd> ...`), not a
multiprocessing spawn, so it imports only Whisper - spawn would re-run the
app's __main__ and drag in Eyes/Mind/etc. Requests and replies are pickled
over a socketpair via multiprocessing.connection.Connection.

WhisperProcess is a drop-in for WhisperClient as Ears uses it:
transcribe(pcm_bytes, on_filtered=None) -> str, plus stop().
"""

import os
import socket
import subprocess
import sys
from multiprocessing.connection import Connection
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[2]

# Whisper-Small on the Hailo-10H loads in seconds; generous so a slow SD card
# on first boot doesn't count as a failure.
READY_TIMEOUT_S = 120
STOP_TIMEOUT_S = 2


class WhisperProcess:
    def __init__(self, hef_name: str, sample_rate: int):
        self._hef_name = hef_name
        self._sample_rate = sample_rate
        self._proc = None
        self._conn = None
        self._start()

    def _start(self):
        parent_sock, child_sock = socket.socketpair()
        child_fd = child_sock.fileno()
        self._proc = subprocess.Popen(
            [sys.executable, __file__, str(child_fd), self._hef_name, str(self._sample_rate)],
            pass_fds=(child_fd,),
            env=os.environ.copy(),
        )
        child_sock.close()
        self._conn = Connection(parent_sock.detach())

        # Wait for the model to load - polling so a child that dies during
        # load is reported instead of hanging here forever.
        waited = 0.0
        while not self._conn.poll(0.5):
            waited += 0.5
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"Whisper process exited during startup (code {self._proc.returncode})"
                )
            if waited >= READY_TIMEOUT_S:
                self._kill()
                raise RuntimeError(f"Whisper process not ready after {READY_TIMEOUT_S}s")

        status, payload = self._recv()
        if status != "ready":
            self._kill()
            raise RuntimeError(f"Whisper process failed to start: {payload}")

    def _recv(self):
        try:
            return self._conn.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"Whisper process connection lost: {exc}") from exc

    def transcribe(self, pcm_bytes: bytes, on_filtered=None) -> str:
        # Restart a child that died (e.g. a HailoRT crash) instead of
        # leaving Ears deaf for the rest of the session.
        if self._proc.poll() is not None:
            print(f"[Whisper] Process exited (code {self._proc.returncode}), restarting...")
            self._start()

        try:
            self._conn.send(("transcribe", pcm_bytes, on_filtered is not None))
        except OSError as exc:
            raise RuntimeError(f"Whisper process connection lost: {exc}") from exc

        status, payload = self._recv()
        if status == "error":
            raise RuntimeError(payload)

        text, filtered = payload
        if on_filtered:
            for reason, metrics in filtered:
                on_filtered(reason, **metrics)
        return text

    def stop(self):
        """Ask the child to exit, then make sure it has. The child exits
        without releasing its HailoRT handles (they throw during shutdown,
        see Ears.stop_listening()); process exit frees the device anyway."""
        if not self._proc or self._proc.poll() is not None:
            return
        try:
            self._conn.send(("stop",))
            self._proc.wait(timeout=STOP_TIMEOUT_S)
        except Exception:
            self._kill()

    def _kill(self):
        try:
            self._proc.kill()
            self._proc.wait(timeout=STOP_TIMEOUT_S)
        except Exception:
            pass


def _worker(fd: int, hef_name: str, sample_rate: int):
    conn = Connection(fd)
    try:
        if str(SRC_PATH) not in sys.path:
            sys.path.insert(0, str(SRC_PATH))
        from lib.hailo.whisper import WhisperClient

        client = WhisperClient(hef_name, sample_rate=sample_rate)
    except Exception as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        os._exit(1)

    conn.send(("ready", None))

    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            break  # Parent went away.

        if message[0] == "stop":
            break

        _, pcm_bytes, collect_filtered = message
        filtered = []
        on_filtered = (
            (lambda reason, **metrics: filtered.append((reason, metrics)))
            if collect_filtered else None
        )
        try:
            text = client.transcribe(pcm_bytes, on_filtered=on_filtered)
            conn.send(("ok", (text, filtered)))
        except Exception as exc:
            conn.send(("error", f"Whisper transcribe error: {type(exc).__name__}: {exc}"))

    # Skip interpreter teardown: releasing HailoRT resources during shutdown
    # is known to throw, and process exit releases the device regardless.
    os._exit(0)


if __name__ == "__main__":
    _worker(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
