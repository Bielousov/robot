from dotenv import load_dotenv
from os import getenv, path

from lib.Enum import Enum

load_dotenv()

BASE_DIR = path.dirname(path.abspath(__file__))

Name = getenv('NAME')

def _optional_float(key):
  """Float from env, or None when unset/empty (so 0 stays a real value)."""
  value = (getenv(key) or '').strip()
  return float(value) if value else None

Env = Enum (
  BrainConfidenceScore      = float(getenv('BRAIN_CONFIDENCE_THRESHOLD', '0.9')),
  BrainContextLimit         = int(getenv('CONVERSATION_HISTORY_LIMIT', '4')),
  BrainFrequencyDelta       = int(getenv('BRAIN_FREQUENCY_DELTA', '1')),
  BrainFrequencyGamma       = int(getenv('BRAIN_FREQUENCY_GAMMA', '20')),
  Debug                     = bool(int(getenv('DEBUG', '0'))),
  EavesdropHistoryLimit     = int(getenv('EAVESDROP_HISTORY_LIMIT', '8')),
  FollowUpWindow            = float(getenv('FOLLOW_UP_WINDOW_S', '8')),
  Voice                     = getenv('PIPER_MODEL_NAME', 'en_US-danny-low'),
  VoiceNoiseScale           = _optional_float('PIPER_NOISE_SCALE'),
  VoiceNoiseW               = _optional_float('PIPER_NOISE_W'),
  VoiceSampleRate           = int(getenv('PIPER_SAMPLE_RATE', '16000')),
  WhisperWakeAliases        = getenv('WHISPER_WAKE_ALIASES', 'robot'),
  WhisperModel              = getenv('WHISPER_MODEL_HEF'),
  WhisperSampleRate         = int(getenv('WHISPER_SAMPLE_RATE', '16000')),
)

# --- Model Instance Setup ---
Paths = Enum (
  Model = path.join(BASE_DIR, "models/robot/build/classifier_model.pkg"),
  ModelScaler = path.join(BASE_DIR, "models/robot/build/classifier_scaler.pkg"),
  ModelTrainingData = path.join(BASE_DIR, "models/robot/training/data/classifier_training_data.json"),

  UtteranceModel = path.join(BASE_DIR, "models/robot/build/utterance_model.pkg"),
  UtteranceModelScaler = path.join(BASE_DIR, "models/robot/build/utterance_scaler.pkg"),
  UtteranceTrainingData = path.join(BASE_DIR, "models/robot/training/data/utterance_training_data.json"),

  Matches = path.join(BASE_DIR, "dictionary/matches.json"),
  Prompts = path.join(BASE_DIR, "dictionary/prompts.json"),
  Responses = path.join(BASE_DIR, "dictionary/responses.json")
)

ClassifierModelConfig = {
    'hidden_layer_sizes': (16, 16),
    'max_iter': 100_000,
    'activation': 'relu',
    'solver': 'adam',
    'alpha': 0.01,
}

# 4-input (eavesdropped_context, time_since_heard, time_of_day, human_present)
# -> 1-output
# (confidence) regressor - a smooth surface: a rising-then-fading hump in
# time_since_heard, scaled by an eavesdropped_context multiplier and a
# time_of_day multiplier (dipped overnight) and a human_present multiplier
# (~0 with no one around), still much simpler to fit than
# the Robot Model's classification. The absolute floors
# (MIN_CONTEXT/MIN_SILENCE_S in Utterances) stay hard gates in code rather
# than model inputs - they're step conditions, and MLPs are bad at hard steps.
# (64, 64) here (up from (32, 32) for the 2-input version) because the
# 3-factor surface has more corners to trace;
UtteranceModelConfig = {
    'hidden_layer_sizes': (64, 64),
    'max_iter': 100_000,
    'activation': 'relu',
    'solver': 'adam',
    'alpha': 0.000001,
}