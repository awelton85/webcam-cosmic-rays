"""camsettings.py: open the webcam driver's own settings dialog and watch live stats.

Stop cosmic.py first. Keep the camera covered. Run:
    .venv\\Scripts\\python camsettings.py
A driver dialog opens. Turn off anything automatic (auto exposure, RightLight,
low-light compensation, backlight compensation), then move the exposure slider.
Every second this prints the frame rate, brightest pixel, how many pixels are
above zero, and the frame-to-frame noise. Ctrl+C to quit.

What to look for:
  - fps changes when you move exposure  -> manual exposure is really taking effect
  - noise above 0 and nonzero% well above the hot-pixel level -> raw noise is getting through
"""
import time
import cv2
import numpy as np

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.read()
cap.set(cv2.CAP_PROP_SETTINGS, 1)      # pops up the DirectShow property page
prev = None; n = 0; t0 = time.time()
mx = 0; nz = 0.0; noise = 0.0
try:
    while True:
        ok, f = cap.read()
        if not ok:
            time.sleep(0.05); continue
        g = (f.max(axis=2) if f.ndim == 3 else f).astype(np.float32)
        n += 1
        mx = max(mx, int(g.max())); nz = 100.0 * float((g > 0).mean())
        if prev is not None:
            noise = float(np.median(np.abs(g - prev)))
        prev = g
        if time.time() - t0 >= 1.0:
            print(f"fps {n / (time.time() - t0):5.1f}  max {mx:3d}  nonzero {nz:6.3f}%  "
                  f"median {float(np.median(g)):5.1f}  frame-to-frame noise {noise:5.2f}  "
                  f"exposure {cap.get(cv2.CAP_PROP_EXPOSURE)}", flush=True)
            n = 0; mx = 0; t0 = time.time()
except KeyboardInterrupt:
    pass
cap.release()
