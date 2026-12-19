import sys
import time
from pathlib import Path

# Anchor to project root (src) so `config` and `lib` resolve like other tests.
PROJECT_PATH = Path(__file__).parent.parent.parent.resolve()
if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))

from lib.Eyes import Eyes
from lib.Threads import Threads

INTERVAL = 1 / 20 # FPS - matches the robot's awake eyes rate
ORIENTATION = -90
SPI_DEV_PORT = 0
SPI_DEV_DEVICE = 0

def main():
    eyes = Eyes(port = SPI_DEV_PORT, device = SPI_DEV_DEVICE, orientation = ORIENTATION)

    def runThread():
        # Keep the dots looping: top the queue up whenever it runs dry.
        if not eyes.animation:
            eyes.loading(restore=False)
        eyes.render()

    threads = Threads()
    eyesThread = threads.start(INTERVAL, runThread)

    try:
        while True:
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[Eyes] Stopping...")
        eyesThread.stop()
        time.sleep(0.1)

if __name__ == "__main__":
    main()
