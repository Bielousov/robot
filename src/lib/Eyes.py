import math, numpy as np, random
from luma.core.render import canvas
from luma.led_matrix.device import max7219
from luma.core.interface.serial import spi, noop
from time import sleep

MAX_ANIMATION_LENGTH = 32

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

        with canvas(self.device) as draw:
            self.device.contrast(self.contrast)
            for y in range(self.height):
                for x in range(self.width):
                    fill = int(self.frame[y][x])
                    # draw both eyes side by side
                    draw.point((x, y), fill)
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

    # Loading animation: three 2x2 dots across the middle of each eye, one
    # of them blanked per step, cycling ".._" -> "_.." -> "._.".
    LOADING_STEPS = ((1, 1, 0), (0, 1, 1), (1, 0, 1))
    LOADING_DOT_X = (0, 3, 6)
    LOADING_DOT_Y = 3
    LOADING_DOT_SIZE = 2

    def loading(self, cycles=1, hold=6, restore=True):
        size = self.LOADING_DOT_SIZE
        y = self.LOADING_DOT_Y
        for _ in range(cycles):
            for step in self.LOADING_STEPS:
                frame = np.zeros((self.height, self.width), np.int8)
                for lit, x in zip(step, self.LOADING_DOT_X):
                    if lit:
                        frame[y:y + size, x:x + size] = 1
                for _ in range(hold):
                    if len(self.animation) < MAX_ANIMATION_LENGTH:
                        self.animation.append(frame)

        if restore:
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