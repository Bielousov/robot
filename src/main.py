import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

from lib.Dictionary import Dictionary
from lib.Ears import Ears
from lib.Eyes import Eyes
from lib.Mind import Mind
from lib.ModelManager import ModelManager
from lib.Threads import Threads
from lib.Voice import Voice

from config import Env, Name, Paths
from intents import IntentHandler
from state import State

logger = logging.getLogger(__name__)

# Both trained models Robot needs at startup - the Robot Model
# (idle/sleep/wake/prompt/speak classifier) and the Utterance Model (the
# "free will" confidence regressor, loaded inside IntentHandler ->
# Utterances). Checked upfront, before any subsystem (Mind/Ears/Voice) is
# constructed, so a missing model fails fast with one clear message instead
# of a raw traceback after other processes (e.g. Mind's Ollama server) are
# already running and left dangling.
REQUIRED_MODEL_FILES = {
    "Robot Model": Paths.Model,
    "Robot Model scaler": Paths.ModelScaler,
    "Utterance Model": Paths.UtteranceModel,
    "Utterance Model scaler": Paths.UtteranceModelScaler,
}


def _verify_models_exist():
    missing = [
        (name, path) for name, path in REQUIRED_MODEL_FILES.items()
        if not Path(path).is_file()
    ]
    if not missing:
        return

    print("[Error] Missing trained model file(s):")
    for name, path in missing:
        print(f"  - {name}: {path}")
    print("Run 'src/models/robot/train.sh' to train and save both models.")
    sys.exit(1)

class Robot:
    def __init__(self):
        # 0. Eyes first, so they can show a loading animation while the
        # models below load (Whisper/Ollama/Piper can take a while). The
        # eyes thread keeps it looping until run() finishes starting up.
        self.eyes = Eyes(orientation = -90)
        self._is_loading = True
        self._was_loading = False
        self.threads = Threads()
        self.eyes_thread = self.threads.start(1 / Env.BrainFrequencyGamma, self._eyes_handler)

        # 1. Load Brain model and Dictionary
        self.manager = ModelManager(Paths)
        self.model, self.scaler = self.manager.load()

        # Dictionaries
        self.matches = Dictionary(Paths.Matches)
        self.prompts = Dictionary(Paths.Prompts)
        self.quick_responses = Dictionary(Paths.Responses)

        self.state = State()

        # Tracks the robot's own speaker output so Ears can ignore audio
        # captured while (and briefly after) it's playing - otherwise the
        # mic picks up Voice's own TTS output as if it were user speech.
        # Kept separate from State.is_speaking, which brackets Piper
        # synthesis (not playback) and feeds the trained Robot Model - this
        # must not change that model's input semantics.
        self._voice_playing = False
        self._voice_muted_until = 0.0

        # 2. Prefrontal Cortex (LLM)
        self.mind = Mind(
            debug=Env.Debug,
            conversation_history_length=Env.BrainContextLimit
        )

        # 2. Prefrontal Cortex (LLM)
        self.ears = Ears(
            debug=Env.Debug,
            model_name=Env.WhisperModel,
            sample_rate=Env.WhisperSampleRate,
            wake_word=Name,
            wake_aliases=Env.WhisperWakeAliases,
            on_listen=self._on_listen,
            on_record=self._on_hear_speach,
            on_wake=self._on_wake_word,
            is_muted=self._is_own_voice_playing,
        )

        # 4. Voice Setup
        self.voice = Voice(
            debug=Env.Debug,
            voice_model_name=Env.Voice,
            voice_sample_rate=Env.VoiceSampleRate,
            on_speak=self._on_speak, # Treat spoken text as eavesdrop input
            on_playback=self._on_playback,
        )
        
        # 5. Intent handler setup
        self.intent = IntentHandler(self)

        # 6. Threads (self.threads/eyes_thread already started in step 0)
        self.brain_thread = None
        self.logic_thread = None
        self.freq_thread = None
        self.listening_thread = None
    
    def _brain_tick(self):
        """One iteration of the brain logic"""
        context = self.state.get_context()
        try:
            scaled_input = self.scaler.transform(context)
            probabilities = self.model.predict_proba(scaled_input)[0]
            confidence = np.max(probabilities)
            prediction = self.model.classes_[np.argmax(probabilities)]

            if confidence > Env.BrainConfidenceScore:
                if Env.Debug and prediction > 0:
                    formatted_str = ", ".join(
                        f"{x:.2f}".rstrip("0").rstrip(".")
                        for x in context[0].tolist()
                    )

                    print(
                        f"[DEBUG] Prediction: {prediction} "
                        f"with confidence {confidence * 100:.2f}%  "
                        f"[{formatted_str}]"
                    )

                self.intent.handle(prediction)

        except Exception as e:
            print(f"Brain Error: {e}")

    def _brain_frequency_manager(self):
        """Adjust brain/logic thread intervals based on awake state.

        When `self.state.is_awake` is True we use `Env.BrainFrequencyGamma`,
        otherwise `Env.BrainFrequencyDelta`. Threads expect an interval value
        (seconds), so we use `1 / frequency` to match existing usage.
        """
        try:
            if self.state.is_awake:
                interval = 1 / Env.BrainFrequencyGamma
            else:
                interval = 1 / Env.BrainFrequencyDelta

            if self.brain_thread is not None:
                self.threads.set_interval(self.brain_thread, interval)
                self.threads.set_interval(self.eyes_thread, interval)
        except Exception as e:
            print(f"[Frequency Manager Error] {e}")

    def _eyes_handler(self):
        if self._is_loading:
            # Top the queue up whenever it runs dry so the dots keep looping.
            if not self.eyes.animation:
                self.eyes.loading(restore=False)
            self.eyes.render()
            return

        if self._was_loading:
            # Swap the (possibly mid-cycle) dots back for the regular eyes.
            self._was_loading = False
            self.eyes.animation.clear()
            self.eyes.refresh()

        if self.state.is_thinking == True or self.state.is_speaking == True:
            self.eyes.set_openness(0.75, steps=4)
        else:
            self.eyes.set_openness(1 if self.state.is_awake else 0)

        if (self.eyes.focusPoint != [0, 0] and self.state.dice(0.95)) or self.state.dice(0.99):
            self.eyes.wonder()
        elif self.state.dice(0.9):
            self.eyes.blink()

        self.eyes.render()

    def kick_brain(self):
        """Run a brain tick right away instead of waiting out the current
        interval (up to 1s at BrainFrequencyDelta). Called on events that
        change what the brain should do next - a wake word, a fresh LLM
        chunk, or synthesis finishing - so each hop of the
        Ears -> Mind -> Voice pipeline starts as soon as it can."""
        if self.brain_thread is not None:
            self.brain_thread.wake()

    def _on_speak(self, speaking: bool):
        """Callback for Voice to indicate when speaking is done."""
        self.state.is_speaking = speaking
        self.state.set_last_spoke()
        if not speaking:
            self.kick_brain()

    # Grace period after the speaker stops so Ears ignores any trailing
    # acoustic decay (room reverb, mic buffering lag) instead of picking it
    # up as the start of a new utterance.
    _PLAYBACK_MUTE_TAIL_S = 0.1

    def _on_playback(self, playing: bool):
        """Callback for Voice to mark the actual speaker-output window."""
        self._voice_playing = playing
        if not playing:
            self._voice_muted_until = time.monotonic() + self._PLAYBACK_MUTE_TAIL_S

    def _is_own_voice_playing(self) -> bool:
        """Passed to Ears as its `is_muted` gate - True while the robot's
        speaker is (or just was) outputting audio, so its own voice never
        gets transcribed and treated as user speech."""
        return self._voice_playing or time.monotonic() < self._voice_muted_until

    def _on_listen(self, listening: bool):
        """Callback for Ears on every Silero VAD speech/silence transition.

        Also refreshes last_heard_time on both edges, so "time since heard"
        counts from when someone actually stopped talking - not from when
        Whisper finished transcribing (which lags by the segmenter's silence
        timeout plus inference, and never happens at all for speech the
        noise/hallucination filters drop). Otherwise a long sentence, or
        speech that got filtered, reads as silence to Utterances.
        """
        self.state.is_listening = listening
        self.state.set_last_heard()
        if self.state.dice(0.75):
            self.eyes.blink()

    def _on_hear_speach(self, text: str = ""):
        """Callback for audio gating and recognized text handling.
        
        Called twice:
        1. With no text: gate check before speech recognition
        2. With text: after speech recognition to append to eavesdrop
        """
        if text:
            phrase = text.strip().lower()
            for key, value in self.matches.data.items():
                matches = value if isinstance(value, list) else [value]
                for match in matches:
                    parts = [piece.strip().lower() for piece in str(match).split(',')]
                    if any(part and part in phrase for part in parts):
                        self.state.prompts.append(key)
                        break

            # Text recognized - append to eavesdrop history (auto-limited)
            self.state.append_eavesdrop(text)
            self.state.set_last_heard()

    def _on_wake_word(self, text: str):
        """Callback triggered by the Ears class when the wake word is detected."""
        if text:
            logger.info("Wake word detected: %s", text)
            self.state.prompts.append(text)
            self.eyes.focus(0, 0)
            self.eyes.blink()
            self._acknowledge()
            self.kick_brain()

    def _acknowledge(self):
        """Say a short in-character filler ("Oh!", "Hm.", "Yes, yes.") right
        away, so the pause while the LLM processes the prompt feels natural.
        Avoids repeating the previous pick back to back."""
        options = self.quick_responses.data.get("acknowledge") or []
        if not options:
            return
        last = getattr(self, "_last_ack", None)
        choices = [o for o in options if o != last] or options
        phrase = random.choice(choices)
        self._last_ack = phrase
        self.voice.say(phrase)

    def run(self):
        # Create brain and logic threads and keep references so we can change
        # their intervals at runtime.
        self.brain_thread = self.threads.start(1 / Env.BrainFrequencyDelta, self._brain_tick)

        # The eyes thread is already running (started in __init__ for the
        # loading animation) - _brain_frequency_manager takes over its rate.

        # Start a small manager that periodically enforces the desired
        # interval based on awake/sleep state.
        self.freq_thread = self.threads.start(1 / Env.BrainFrequencyDelta, self._brain_frequency_manager)

        # Start the Ears background process
        self.ears.start_listening()

        # Done - the eyes thread swaps the loading dots for regular eyes.
        self._was_loading = True
        self._is_loading = False

        print("[System] All robot systems initialized")
    
    def stop(self):
        self.eyes.set_openness(0.4)
        self.state.set_awake(False)
        print("[System] Shutting down...")
        time.sleep(3)
        self.mind.stop()
        self.threads.stop()
        self.ears.stop_listening()
        # Let any pending speech (e.g. a goodbye said during the grace period
        # above) finish playing before tearing down Voice's subprocesses.
        self.voice.wait_until_idle()
        self.voice.stop()

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    _verify_models_exist()

    try:
        robot = Robot()
    except Exception as e:
        # Covers failures _verify_models_exist() can't catch upfront (e.g. a
        # corrupted .pkg or a numpy/scikit-learn version mismatch raised by
        # ModelManager) - still a clean message and exit instead of a raw
        # traceback, since nothing else has started yet at this point.
        print(f"[Error] Failed to start: {e}")
        sys.exit(1)

    robot.run()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        robot.stop()