import logging
import random
import time

from lib.Dictionary import Dictionary

from config import Env, Name, Paths

logger = logging.getLogger(__name__)


class Conversation:
    """Turn-taking rules for talking with people: what counts as a prompt,
    what Pip says on its own (acknowledgements, hello, goodbye), how prompts
    are expanded before reaching Mind, and how streamed answers are queued
    for Voice.

    Robot (main.py) wires hardware callbacks here; IntentHandler
    (intents.py) calls in when the Robot Model picks an action. Neither
    holds conversation rules of its own.
    """

    # 'utter' (the spontaneous "chime in on what you just heard" prompt -
    # see dictionary/prompts.json) is the only template that reasons over
    # overheard chatter at length, so it gets the full buffer. Every other
    # prompt (hello/goodbye/bless_you, direct wake-word speech) still gets a
    # short trailing window rather than nothing: a wake word the robot
    # missed is itself captured as eavesdropped speech, and the follow-up
    # wake word that actually lands should carry that near-miss along
    # rather than losing it - just not the whole (possibly stale, costly to
    # re-evaluate on CPU) buffer.
    NON_UTTERANCE_CONTEXT_WINDOW_S = 30

    # Once someone starts talking inside the follow-up window, keep it open
    # long enough to cover the whole reply: Ears' max utterance length (10s)
    # plus Whisper's transcription time.
    FOLLOW_UP_SPEECH_GRACE_S = 15

    def __init__(self, robot):
        self.robot = robot
        self.wake_word = (Name or "").lower()

        self.matches = Dictionary(Paths.Matches)
        self.prompts = Dictionary(Paths.Prompts)
        self.responses = Dictionary(Paths.Responses)

        # Follow-ups: when Pip's last spoken phrase was a question, the next
        # thing it hears (within Env.FollowUpWindow of playback ending) is
        # treated as a prompt, no wake word needed.
        self._last_phrase_is_question = False
        self._follow_up_until = 0.0

        self._last_ack = None

    @property
    def state(self):
        return self.robot.state

    # --- Hearing ------------------------------------------------------------

    def on_listen(self, listening: bool):
        """Silero VAD speech/silence edge. A reply that starts inside the
        follow-up window still counts even if Whisper only finishes
        transcribing it after the window closes."""
        if listening and self.is_follow_up_open():
            self._follow_up_until = max(
                self._follow_up_until,
                time.monotonic() + self.FOLLOW_UP_SPEECH_GRACE_S,
            )

    def on_heard(self, text: str):
        """Any transcribed speech, wake word or not (Ears calls on_wake_word
        afterwards when the wake word is in it)."""
        if not text:
            return
        phrase = text.strip().lower()

        # Reply to a question Pip just asked: treat it as a prompt. If it
        # contains the wake word, on_wake_word handles it instead, so it
        # isn't queued twice.
        if self.is_follow_up_open() and self.wake_word not in phrase:
            self._follow_up_until = 0.0
            logger.info("Follow-up reply: %s", text)
            self.state.prompts.append(text)
            self.state.set_last_heard()
            self.robot.eyes.focus(0, 0)
            self.robot.kick_brain()
            return

        # Trigger phrases (dictionary/matches.json) queue their prompt key,
        # e.g. a sneeze -> 'bless_you'.
        for key, value in self.matches.data.items():
            matches = value if isinstance(value, list) else [value]
            for match in matches:
                parts = [piece.strip().lower() for piece in str(match).split(',')]
                if any(part and part in phrase for part in parts):
                    self.state.prompts.append(key)
                    break

        # Everything else is overheard chatter (auto-limited buffer).
        self.state.append_eavesdrop(text)
        self.state.set_last_heard()

    def on_wake_word(self, text: str):
        """Speech addressed to Pip by name: queue it as a prompt and
        acknowledge right away to cover the thinking pause."""
        if not text:
            return
        logger.info("Wake word detected: %s", text)
        self._follow_up_until = 0.0
        self.state.prompts.append(text)
        self.robot.eyes.focus(0, 0)
        self.robot.eyes.blink()
        self.acknowledge()
        self.robot.kick_brain()

    def is_follow_up_open(self) -> bool:
        return time.monotonic() < self._follow_up_until

    # --- Speaking -----------------------------------------------------------

    def acknowledge(self):
        """Say a short in-character filler ("Oh!", "Hm.", "Yes, yes.") right
        away, so the pause while the LLM processes the prompt feels natural.
        Avoids repeating the previous pick back to back."""
        options = self.responses.data.get("acknowledge") or []
        if not options:
            return
        choices = [o for o in options if o != self._last_ack] or options
        phrase = random.choice(choices)
        self._last_ack = phrase
        self.robot.voice.say(phrase)

    def goodbye(self) -> str:
        return self.responses.pick("goodbye", default="Goodbye")

    def on_wake_up(self):
        """Woke up with nothing asked yet: greet."""
        if not self.state.prompts:
            self.state.prompts.append("hello")

    def on_phrase_queued(self, phrase: str):
        """Every phrase handed to Voice by the SPEAK action, so the
        follow-up window opens only when Pip ends on a question."""
        self._last_phrase_is_question = phrase.rstrip().endswith("?")
        if not self._last_phrase_is_question:
            self._follow_up_until = 0.0

    def on_playback_finished(self, muted_until: float):
        """Speaker went quiet; Ears hears again from `muted_until`
        (time.monotonic()). Open (or close) the follow-up window based on
        whatever was queued last - if a question was followed by a
        statement, the statement has already cleared the flag by now."""
        if self._last_phrase_is_question and Env.FollowUpWindow > 0:
            self._follow_up_until = muted_until + Env.FollowUpWindow
        else:
            self._follow_up_until = 0.0

    # --- Thinking -----------------------------------------------------------

    def prepare_prompts(self, raw_prompts):
        """Expand dictionary prompt keys (dictionary/prompts.json) into full
        prompts and collect the overheard context to send along. Consumes
        the eavesdrop buffer. Returns (prompts, context)."""
        processed = [
            self.prompts.pick(p) if self.prompts.has(p) else p
            for p in raw_prompts
        ]

        is_utterance = 'utter' in raw_prompts
        context = self.state.get_eavesdrop_context(
            max_age_s=None if is_utterance else self.NON_UTTERANCE_CONTEXT_WINDOW_S
        )
        if self.state.eavesdrop:
            self.state.eavesdrop.clear()

        return processed, context

    def on_response(self, result, error=None, done=True):
        """Mind.think() callback, once per streamed clause and once more on
        completion. Progressively appends each clause to the last pending
        response (creating one if none), for the SPEAK action to pick up."""
        if error:
            logger.error("LLM Error: %s", error)

        if result:
            if self.state.responses:
                self.state.responses[-1] += result
            else:
                self.state.responses.append(result)

        if done:
            self.state.is_thinking = False

        # Hand each clause to Voice as soon as it arrives rather than on the
        # next scheduled brain tick.
        if result or done:
            self.robot.kick_brain()
