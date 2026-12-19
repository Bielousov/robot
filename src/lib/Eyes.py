import math, numpy as np, random
from luma.core.render import canvas
from luma.led_matrix.device import max7219
from luma.core.interface.serial import spi, noop
from time import sleep

MAX_ANIMATION_LENGTH = 48

EyeBitmap = np.array([
    [0, 0, 1, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 1, 0, 0],
], np.int8)
EyeBitmap.flags.writeable = False

class Eyes:
    def __init__(self, width=8, height=8, cascaded=2, port=0, device=0, orientation=0):
        self.width = width
        self.height = height
        self.cascaded = cascaded
        self.orientation = orientation
        self.rotate = 0
        self.contrast = 64

        self.focusPoint = [0, 0]  # [x, y]
        self.openness = 0.0       # 0.0 = closed, 1.0 = open
        self.pupilSize = 3

        # Serial and device
        self.serial = spi(port = port, device = device, gpio=noop())
        self.device = max7219(
            self.serial,
            cascaded=self.cascaded,
            width=self.width,
            height=self.height,
            rotate=self.rotate,
            block_orientation=self.orientation
        )

        # Animation queue
        self.animation = []
        # What's currently on the LEDs - render() skips the redraw (pixel
        # loop + SPI transfer) while neither the frame nor contrast change.
        self._rendered_frame = None
        self._rendered_contrast = None
        # Which eye (0 = left, 1 = right) the next loading() sweep runs on.
        self._loading_eye = 0
        self.frame = EyeBitmap.copy()

        # Initialize with closed eyes
        self.__generateFrame(self.openness)

    def __del__(self):
        self.close()

    def __generateFrame(self, openness, focus=None):
      """Generate a single frame based on current openness and focus."""
      frame = EyeBitmap.copy()
      fx, fy = focus if focus else self.focusPoint

      # Compute pupil bounding box, centered around eye center + focus
      pupil_half = (self.pupilSize - 1) / 2
      x_start = int(round(self.width / 2 + fx - pupil_half))
      x_end   = int(round(self.width / 2 + fx + pupil_half + 1))
      y_start = int(round(self.height / 2 + fy - pupil_half))
      y_end   = int(round(self.height / 2 + fy + pupil_half + 1))

      # Clamp to matrix bounds
      x_start = max(0, x_start)
      x_end   = min(self.width, x_end)
      y_start = max(0, y_start)
      y_end   = min(self.height, y_end)

      for y in range(self.height):
          for x in range(self.width):
              # Draw pupil (black pixels)
              if frame[y][x] > 0 and x_start <= x < x_end and y_start <= y < y_end:
                  frame[y][x] = 0

              # Draw eyelid (mask top rows depending on openness)
              # Openness: 1.0 = fully open, 0.0 = fully closed
              eyelid_threshold = int(round((1.0 - openness) * self.height))
              if frame[y][x] > 0 and y < eyelid_threshold:
                  frame[y][x] = 0

      # Add frame to animation queue without exceeding max length
      if len(self.animation) < MAX_ANIMATION_LENGTH:
          self.animation.append(frame)

    def render(self):
        """Draw one frame from animation queue."""
        if self.animation:
            self.frame = self.animation.pop(0)

        # A frame is either one eye (width wide), mirrored onto both, or
        # both eyes side by side (2 * width wide, e.g. loading()), drawn as-is.
        mirrored = self.frame.shape[1] == self.width

        # Most ticks show the same frame (idle eyes, or a loading step held
        # for several ticks - same array object), and the display keeps
        # showing it without a redraw. Skipping those keeps this thread's
        # per-tick cost near zero instead of a Python pixel loop + SPI write
        # 20-30x a second competing with everything else for the GIL/CPU.
        if self._rendered_contrast != self.contrast:
            self.device.contrast(self.contrast)
            self._rendered_contrast = self.contrast
        if self.frame is self._rendered_frame:
            return
        self._rendered_frame = self.frame

        with canvas(self.device) as draw:
            for y in range(self.height):
                for x in range(self.frame.shape[1]):
                    fill = int(self.frame[y][x])
                    draw.point((x, y), fill)
                    if mirrored:
                        draw.point((x + self.width, y), fill)

    def set_openness(self, target, steps=8):
        """Smoothly open/close eyes to target openness (0..1)."""
        target = max(0.0, min(1.0, target))
        if target == self.openness:
            return
        step_size = (target - self.openness) / steps
        for i in range(steps):
            self.openness += step_size
            self.__generateFrame(self.openness)

    def open(self):
        self.set_openness(1.0)

    def close(self):
        self.set_openness(0.0)

    def blink(self):
        if (self.openness > 0.0):
          """Close then open smoothly."""
          self.close()
          self.open()

    def focus(self, x, y, steps=5):
        """Move pupils gradually to (x,y)."""
        dx = (x - self.focusPoint[0]) / steps
        dy = (y - self.focusPoint[1]) / steps
        for i in range(steps):
            self.focusPoint[0] += dx
            self.focusPoint[1] += dy
            self.__generateFrame(self.openness, self.focusPoint)

    # Loading animation: a 2-pixel bar sliding left to right across the
    # middle of one eye, entering and leaving at the edges - left eye first,
    # then right, then left again (the other eye stays dark).
    # Each string is one step ("x" = lit), drawn LOADING_HEIGHT rows tall.
    LOADING_STEPS = (
        "x.......",
        "xx......",
        ".xx.....",
        "..xx....",
        "...xx...",
        "....xx..",
        ".....xx.",
        "......xx",
        ".......x",
    )
    LOADING_Y = 3
    LOADING_HEIGHT = 2
    # Blank steps after each sweep, while the bar "crosses" the physical gap
    # between the two LED matrices on its way to the other eye.
    LOADING_GAP_STEPS = 2

    def loading(self, sweeps=1, hold=3, restore=True):
        """Queue the loading animation, one eye's sweep at a time,
        alternating eyes on each sweep (and across calls). To loop it,
        call again with restore=False whenever the queue runs dry.

        hold is render ticks per step: (9 steps + 2 gap steps) x 3 = 33
        frames per sweep, under MAX_ANIMATION_LENGTH (a full left+right
        cycle wouldn't fit, hence one sweep per call by default), ~1.65s
        per sweep at the awake 20Hz eyes rate.
        """
        y = self.LOADING_Y
        blank = "." * self.width
        steps = self.LOADING_STEPS + (blank,) * self.LOADING_GAP_STEPS
        for _ in range(sweeps):
            offset = self._loading_eye * self.width
            for step in steps:
                frame = np.zeros((self.height, self.width * 2), np.int8)
                for x, pixel in enumerate(step[:self.width]):
                    if pixel == "x":
                        frame[y:y + self.LOADING_HEIGHT, offset + x] = 1
                for _ in range(hold):
                    if len(self.animation) < MAX_ANIMATION_LENGTH:
                        self.animation.append(frame)
            self._loading_eye = 1 - self._loading_eye

        if restore:
            self._loading_eye = 0
            self.__generateFrame(self.openness)

    def refresh(self):
        """Queue the regular eye frame for the current openness/focus - e.g.
        to replace the loading dots, which set_openness() alone won't do if
        the openness isn't changing."""
        self.__generateFrame(self.openness)

    def wonder(self, steps=10):
        """Random eye movement: move pupil smoothly to one random point."""
        # pick a single random target
        fx = random.randint(-3, 2)
        fy = random.randint(-2, 3)
        # move pupil smoothly to that focus
        self.focus(fx, fy, steps=steps)