"""camprobe.py: find webcam settings that pass raw sensor noise (and so particle hits).

Run with the camera covered, and stop cosmic.py first (only one program can hold the camera):
    .venv\\Scripts\\python camprobe.py            # camera 0
    .venv\\Scripts\\python camprobe.py --camera 1

For each combination it grabs a few frames and reports frame rate, dark level,
noise, the brightest pixel and how many pixels are above zero. We want settings
where the dark frames are NOT all zeros. Results go to camprobe_results.txt.
"""
import argparse, itertools, os, time
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--camera", type=int, default=0)
ap.add_argument("--frames", type=int, default=12)
args = ap.parse_args()

def fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> 8 * k) & 0xFF) for k in range(4)) if v > 0 else "?"

def open_cam(w, h, fourcc):
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"could not open camera {args.camera}")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    return cap

out = open("camprobe_results.txt", "w", encoding="utf-8")
def say(s):
    print(s); out.write(s + "\n"); out.flush()

# What the driver reports as its defaults, before we touch anything
cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
props = ["BRIGHTNESS", "CONTRAST", "SATURATION", "SHARPNESS", "GAIN", "EXPOSURE",
         "AUTO_EXPOSURE", "BACKLIGHT", "GAMMA", "FPS", "FOURCC"]
say("driver defaults: " + ", ".join(
    f"{p}={fourcc_str(cap.get(getattr(cv2, 'CAP_PROP_' + p))) if p == 'FOURCC' else cap.get(getattr(cv2, 'CAP_PROP_' + p))}"
    for p in props))
cap.release()

say("")
say(f"{'res':>9} {'fmt':>4} {'exp':>4} {'bright':>6} {'gain':>4} | {'fps':>5} {'dark':>6} {'noise':>6} {'max':>4} {'nonzero%':>8}")
modes = [(1280, 960, "YUY2"), (640, 480, "YUY2"), (640, 480, "MJPG")]
best = None
for (w, h, fmt) in modes:
    cap = open_cam(w, h, fmt)
    rw, rh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    got_fmt = fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))
    for exp, bright, gain in itertools.product([-7, -5, -3], [None, 160, 220], [255]):
        cap.set(cv2.CAP_PROP_EXPOSURE, exp)
        cap.set(cv2.CAP_PROP_GAIN, gain)
        if bright is not None:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, bright)
        for _ in range(4):           # let the settings take effect
            cap.read()
        frames = []; t0 = time.time()
        for _ in range(args.frames):
            ok, f = cap.read()
            if ok:
                frames.append(f.max(axis=2) if f.ndim == 3 else f)
        dt = time.time() - t0
        if not frames:
            say(f"{rw}x{rh:<4} {got_fmt:>4} {exp:>4} {str(bright):>6} {gain:>4} | no frames"); continue
        a = np.stack(frames).astype(np.float32)
        dark = float(np.median(a)); noise = float(np.median(a.std(axis=0)))
        mx = int(a.max()); nz = 100.0 * float((a > 0).mean())
        say(f"{rw}x{rh:<4} {got_fmt:>4} {exp:>4} {str(bright):>6} {gain:>4} | "
            f"{len(frames) / dt:5.1f} {dark:6.1f} {noise:6.2f} {mx:4d} {nz:8.2f}")
        score = noise if dark < 60 else -1
        if best is None or score > best[0]:
            best = (score, rw, rh, got_fmt, exp, bright)
    cap.release()

say("")
if best and best[0] > 0:
    say(f"best: {best[1]}x{best[2]} {best[3]}, exposure {best[4]}, brightness {best[5]} (noise {best[0]:.2f})")
else:
    say("every setting gave all-zero dark frames: the camera is clamping black. Send this file to Claude.")
out.close()
