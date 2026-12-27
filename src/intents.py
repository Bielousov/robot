from datetime import datetime

from utterances import Utterances

class IntentHandler:
    def __init__(self, robot):
        self.robot = robot
        self.utterances = Utterances(robot)
        self._debug("IntentHandler Initialized.", tag="System")

    def _debug(self, message, tag="Intent"):
        """Centralized logging with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] [{tag}] {message}")

    def handle(self, action):
        if action == 0:
            # Nothing more pressing to do - consider a spontaneous
            # "free will" utterance instead of just idling.
            self.utterances.consider()
            return

        # --- PHASE 1: ACTION EXECUTION ---
        if action == 1: # SLEEP
            self._debug("Action: SLEEP", tag="ROBOT")
            self._handle_sleep_intent()
        
        elif action == 2: # WAKE UP
            self._debug("Action: WAKE UP", tag="ROBOT")
            self._handle_wake_up_intent()
  
        elif action == 3: # PROMPT
            self._debug("Action: PROMPT", tag="ROBOT")
            prompts_to_process = self.robot.state.prompts[:]
            self.robot.state.prompts.clear()

            if prompts_to_process:
                self._handle_prompt_intent(prompts_to_process)
            else:
                self._debug("No prompts", tag="ROBOT")

        elif action == 4: # SPEAK
            self._debug("Action: SPEAK", tag="ROBOT")
            if self.robot.state.responses:
                message = self.robot.state.responses.pop(0)
                self._handle_speak_intent(message)
            else:
                self._debug("No response", tag="ROBOT")
        
        else:
            self._unhandled_intent(action)
    
    def _handle_sleep_intent(self): 
        self._handle_speak_intent(self.robot.quick_responses.pick("goodbye", default="Goodbye"))
        self.robot.state.is_awake = False
        self.robot.eyes.close()

    def _handle_wake_up_intent(self): 
        self.robot.state.is_awake = True
        self.robot.state.set_last_spoke()
        if not self.robot.state.prompts:
            self.robot.state.prompts.append("hello")
        self.robot.eyes.open()
          
    def _handle_prompt_intent(self, raw_prompts):
        self.robot.state.is_thinking = True

        def callback(result, error=None, done=True):
            """Callback triggered per streamed chunk, and once more on completion.

            Progressively appends each incoming chunk to the last response so
            far, creating one if none exists yet.
            """
            if error:
                self._debug(f"LLM Error: {error}", tag="Error")

            if result:
                if self.robot.state.responses:
                    self.robot.state.responses[-1] += result
                else:
                    self.robot.state.responses.append(result)

            if done:
                self.robot.state.is_thinking = False

            # Hand each clause to Voice as soon as it arrives rather than on
            # the next scheduled brain tick.
            if result or done:
                self.robot.kick_brain()

        processed_prompts = []
        for p in raw_prompts:
            if self.robot.prompts.has(p):

                # Replace key with a specific prompt from the dictionary category
                processed_prompts.append(self.robot.prompts.pick(p))
            else:
                processed_prompts.append(p)

        # 'utter' (the spontaneous "chime in on what you just heard" prompt -
        # see dictionary/prompts.json) is the only template that reasons over
        # overheard chatter at length, so it gets the full buffer. Every other
        # prompt (hello/goodbye/bless_you, direct wake-word speech) still gets
        # a short trailing window rather than nothing: a wake word the robot
        # missed is itself captured as eavesdropped speech, and the follow-up
        # wake word that actually lands should carry that near-miss along
        # rather than losing it - just not the whole (possibly stale, costly
        # to re-evaluate on CPU) buffer.
        NON_UTTERANCE_CONTEXT_WINDOW_S = 30
        is_utterance = 'utter' in raw_prompts
        heard_context = self.robot.state.get_eavesdrop_context(
            max_age_s=None if is_utterance else NON_UTTERANCE_CONTEXT_WINDOW_S
        )
        if self.robot.state.eavesdrop:
            self.robot.state.eavesdrop.clear()

        self._debug(f"Processing Prompts: {processed_prompts}", tag="ROBOT")
        self.robot.mind.think(processed_prompts, callback, context=heard_context)
        self.robot.eyes.wonder()

    def _handle_speak_intent(self, phrase):
        if not phrase:
            return
        self.robot.voice.say(phrase)
        self.robot.eyes.focus(0, 0)
        self._debug(f"Saying: {phrase}", tag="ROBOT")

    def _unhandled_intent(self, intent):
        self._debug(f"Unhandled Intent {intent}", tag="ROBOT")
        self.robot.eyes.blink()
        self.robot.eyes.blink()
        return