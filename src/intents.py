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
        self._handle_speak_intent(self.robot.conversation.goodbye())
        self.robot.state.is_awake = False
        self.robot.eyes.close()

    def _handle_wake_up_intent(self): 
        self.robot.state.is_awake = True
        self.robot.state.set_last_spoke()
        self.robot.conversation.on_wake_up()
        self.robot.eyes.open()
          
    def _handle_prompt_intent(self, raw_prompts):
        self.robot.state.is_thinking = True
        prompts, context = self.robot.conversation.prepare_prompts(raw_prompts)
        self._debug(f"Processing Prompts: {prompts}", tag="ROBOT")
        self.robot.mind.think(prompts, self.robot.conversation.on_response, context=context)
        self.robot.eyes.wonder()

    def _handle_speak_intent(self, phrase):
        if not phrase:
            return
        self.robot.voice.say(phrase)
        self.robot.conversation.on_phrase_queued(phrase)
        self.robot.eyes.focus(0, 0)
        self._debug(f"Saying: {phrase}", tag="ROBOT")

    def _unhandled_intent(self, intent):
        self._debug(f"Unhandled Intent {intent}", tag="ROBOT")
        self.robot.eyes.blink()
        self.robot.eyes.blink()
        return