import random
import time
import numpy as np
from collections import deque
from datetime import datetime

from config import Env

class State:
    def __init__(self):
        self.is_awake = False
        self.is_awake_next = False
        self.last_spoke_time = time.time()
        self.last_heard_time = time.time()
        self.is_listening = False
        self.is_speaking = False
        self.is_thinking = False
        # Whether someone is around (1) or not (0). Constant for now, until
        # there's a real presence signal to drive it.
        self.human_present = 1
        self.eavesdrop_limit = Env.EavesdropHistoryLimit
        self.eavesdrop = deque(maxlen=self.eavesdrop_limit)
        self.prompts = []
        self.responses = []

    @property
    def awake_phase (self):
        return self._get_state_phase(self.is_awake, self.is_awake_next)

    @property
    def has_pending_prompt(self):
        return 1.0 if len(self.prompts) > 0 else 0.0
    
    @property
    def has_pending_response(self):
        return 1.0 if len(self.responses) > 0 else 0.0

    # Only chatter heard this recently counts toward eavesdropped_context -
    # otherwise a single "ok" after a long quiet spell would read as a full
    # conversation because the buffer still holds words from long ago. Wide
    # enough to still cover the conversation itself once Utterances' silence
    # window (peaking ~40s, up to TIME_SINCE_HEARD_MAX_S) has passed.
    EAVESDROP_CONTEXT_WINDOW_S = 240

    @property
    def eavesdropped_context(self):
        """Total word count across recently (EAVESDROP_CONTEXT_WINDOW_S)
        buffered eavesdropped utterances, capped at 100 (matches Robot Model
        training range) so a long-running conversation doesn't blow out the
        feature's scale."""
        cutoff = time.time() - self.EAVESDROP_CONTEXT_WINDOW_S
        word_count = sum(
            len(text.split()) for heard_at, text in self.eavesdrop if heard_at >= cutoff
        )
        return min(word_count, 100)

    @property
    def last_spoke_time_diff(self):
        return self._get_time_since(self.last_spoke_time, 3600)

    # Cap for time_since_heard - must match the largest time_since_heard in
    # the Utterance Model's training data, where confidence has faded to 0.
    TIME_SINCE_HEARD_MAX_S = 120

    @property
    def time_since_heard(self):
        return self._get_time_since(self.last_heard_time, self.TIME_SINCE_HEARD_MAX_S)

    @property
    def time_of_day(self):
        """Hour of day as a float in [0.0, 24.0) - used only by the
        Utterance Model (see Utterances), not the Robot Model's own
        get_context(). 24.0 itself never occurs (midnight is 0.0), but the
        Utterance Model's training data includes it as the range's closed
        upper end so the "late night" fade-out is anchored on both sides.
        """
        now = datetime.now()
        return now.hour + (now.minute / 60.0)

    def _get_state_phase(self, current, next):
        if current == next:
            return 1.0 if current else 0.0
        else:
            # Transitioning: 2 if just fell asleep, -1 if just woke up
            return 2.0 if next else -1.0

    def _get_time_since(self, t, max_value=None):
        seconds = int(time.time() - t)

        if max_value is not None:
            return min(seconds, max_value)

        return seconds

    def dice(self, target):
        dice = random.triangular(0, 1, 0);
        return dice > target

    def get_context(self):
        """
        Generates the input vector for the Neural Network.
        Matches training: [awake_phase, has_pending_prompt, is_thinking,
        has_pending_response, speaking, human_present]

        With human_present 0 the model won't act on pending prompts (they
        stay queued until someone is around); wake/sleep/speak are
        unaffected.

        eavesdropped_context/time_since_heard/last_spoke_time_diff are
        deliberately not part of this vector - they only ever gated the
        spontaneous "utterance" behavior (label 4), which turned out to be a
        narrow region the classifier couldn't reliably separate from the
        broad "nothing to do" rules surrounding it (StandardScaler-normalized
        MLP decision boundaries washing out fine distinctions). That decision
        is now made directly in code (see Utterances.consider() in
        utterances.py), reading these properties straight off State instead.
        """
        return np.array([[
            self.awake_phase,
            self.has_pending_prompt,
            self.is_thinking,
            self.has_pending_response,
            self.is_speaking,
            self.human_present
        ]])

    def append_eavesdrop(self, text: str):
        """Append (heard_at, text) to eavesdrop, maintaining max length limit
        automatically. Timestamped so callers can tell stale overheard chatter
        from something said moments ago (e.g. a missed wake word immediately
        followed by a successful one)."""
        self.eavesdrop.append((time.time(), text))

    def get_eavesdrop_context(self, max_age_s: float = None) -> list[str]:
        """Return eavesdrop history as a list of "[HH:MM:SS] text" strings,
        oldest first.

        max_age_s, if given, drops entries heard longer ago than that -
        callers that don't need the model reasoning over long-stale chatter
        (anything but the 'utter' free-will prompt) should pass a small
        window rather than the full buffer.
        """
        now = time.time()
        return [
            f"[{datetime.fromtimestamp(heard_at).strftime('%H:%M:%S')}] {text}"
            for heard_at, text in self.eavesdrop
            if max_age_s is None or (now - heard_at) <= max_age_s
        ]

    def set_awake(self, is_awake_next):
        self.is_awake_next = is_awake_next

    def set_last_spoke(self):
        self.last_spoke_time = time.time()

    def set_last_heard(self):
        self.last_heard_time = time.time()