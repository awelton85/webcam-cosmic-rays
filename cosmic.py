"""cosmic.py: catch cosmic rays and radioactivity with a covered webcam.

Tape over the lens, cover the camera so it is completely dark, and leave it running.
Each particle that crosses the sensor lights up a few pixels for one frame. The script
learns what the dark sensor normally looks like, then saves anything that stands out
and sorts it into the three kinds from the DECO paper (Meehan et al. 2017):

  track  long and straight   usually a cosmic-ray muon
  worm   long and curvy      usually an electron from local radioactivity
  spot   small and round     gamma rays, alphas, or a cosmic ray hitting head-on

usage:
  python cosmic.py --list-cameras
  python cosmic.py                       # camera 0, runs until you press Ctrl+C (or q in the preview)
  python cosmic.py --camera 1 --hours 8 --preview
  python cosmic.py --simulate --minutes 2   # fake particles, to check that everything works

output (in runs/<date_time>/):
  events.csv     one row per particle: time, kind, size, shape numbers, picture file
  hits/          a zoomed picture of every particle
  night_map.png  every particle of the run stacked into one image
  run_log.txt    settings, calibration and a running count
"""
import argparse, csv, datetime as dt, math, os, sys, time
import numpy as np
import cv2

# ---------------------------------------------------------------- settings you might tune
K_SEED = 8.0         # a pixel must be this many noise-sigmas above normal to start a hit
K_GROW = 4.0         # neighbouring pixels this far above normal are added to the hit
MIN_JUMP = None      # ...and at least this many levels above normal. None = set from the calibration noise
HOT_SIGMA = 6.0      # pixels this bright in the dark are treated as faulty ("hot") and ignored
LIGHT_LEAK = 0.005   # if more than 0.5% of the frame lights up, it's light getting in, not particles
TRACK_LEN = 6.0      # a hit at least this long (pixels) is a track or worm, shorter is a spot
TRACK_WOBBLE = 0.6    # centre-line wobble (pixels) below this = straight (track), above = curvy (worm)


def now_iso():
    return dt.datetime.now().isoformat(timespec="microseconds")


# ---------------------------------------------------------------- camera
def open_camera(index, exposure, gain, log, width=1280, height=960):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"could not open camera {index}; try --list-cameras")
    # Best effort: every webcam supports a different subset of these.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))   # uncompressed: JPEG would smear small hits
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)     # DirectShow: 0.25 = manual
    if exposure is not None:
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)   # DirectShow: log2 seconds, e.g. -1 = 1/2 s, -3 = 1/8 s
    if gain is not None:
        cap.set(cv2.CAP_PROP_GAIN, gain)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    log(f"camera {index}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
        f"exposure={cap.get(cv2.CAP_PROP_EXPOSURE)}, gain={cap.get(cv2.CAP_PROP_GAIN)}, "
        f"auto_exposure={cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}, fps={cap.get(cv2.CAP_PROP_FPS)}")
    return cap


def list_cameras():
    found = False
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            print(f"camera {i}: {'works' if ok else 'opens but gives no frames'}"
                  + (f", {frame.shape[1]}x{frame.shape[0]}" if ok else ""))
            found = True
        cap.release()
    if not found:
        print("no cameras found")


def to_gray(frame):
    # The brightest colour channel keeps the most sensitivity (a hit may land on one colour filter).
    return frame.max(axis=2).astype(np.float32) if frame.ndim == 3 else frame.astype(np.float32)


# ---------------------------------------------------------------- fake camera for testing
class Simulator:
    """Dark noisy frames with an occasional fake track, worm or spot, plus a few hot pixels."""
    def __init__(self, w=640, h=480, rate=0.15, seed=0):
        self.w, self.h, self.rate = w, h, rate
        self.rng = np.random.default_rng(seed)
        self.hot = [(self.rng.integers(0, h), self.rng.integers(0, w)) for _ in range(12)]
        self.truth = []          # (frame_index, kind) for checking the classifier

    def read(self, i):
        img = self.rng.normal(6, 2.0, (self.h, self.w))
        for y, x in self.hot:
            img[y, x] = 200
        if i > 40 and self.rng.random() < self.rate:      # no particles during calibration
            kind = self.rng.choice(["track", "worm", "spot"])
            self.truth.append((i, kind))
            y, x = self.rng.integers(40, self.h - 40), self.rng.integers(40, self.w - 40)
            if kind == "spot":
                yy, xx = np.ogrid[-2:3, -2:3]
                img[y - 2:y + 3, x - 2:x + 3] += 120 * np.exp(-(yy ** 2 + xx ** 2) / 2.0)
            else:
                ang = self.rng.uniform(0, np.pi)
                n = int(self.rng.integers(14, 30))
                py, px = float(y), float(x)
                for s in range(n):
                    if kind == "worm":
                        ang += self.rng.normal(0, 0.5)
                    py += np.sin(ang); px += np.cos(ang)
                    iy, ix = int(round(py)), int(round(px))
                    if 1 <= iy < self.h - 1 and 1 <= ix < self.w - 1:
                        img[iy, ix] += 110
                        img[iy, ix + 1] += 40
        return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- shape classification
def classify(ys, xs, frame_w, scale=1.0):
    n = len(ys)
    if n >= 0.4 * frame_w and np.ptp(ys) <= 1:
        return "artifact", 0.0, 0.0, 0.0           # a lit-up sensor row
    if n < 3:
        return "spot", 1.0, 1.0, 0.0
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= pts.mean(0)
    cov = np.cov(pts.T) + 1e-6 * np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, 1]
    along = pts @ major
    across = pts @ vecs[:, 0]
    length = float(np.ptp(along)) + 1.0
    width = float(2 * math.sqrt(max(vals[0], 1e-9))) + 1.0
    if length < TRACK_LEN * scale or length / width < 2.0:
        return "spot", length, width, 0.0
    # Wobble of the centre line (not of every pixel), so a thick straight track still counts as straight:
    # slice the hit every pixel along its length, take the middle of each slice, and see how far
    # those middles stray from a straight line.
    bins = np.round(along).astype(int)
    centre = np.array([across[bins == b].mean() for b in np.unique(bins)])
    wobble = float(np.sqrt(np.mean((centre - centre.mean()) ** 2)))
    return ("track" if wobble < TRACK_WOBBLE * scale else "worm"), length, width, wobble


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--width", type=int, default=1280, help="frame width to request (default 1280)")
    ap.add_argument("--height", type=int, default=960, help="frame height to request (default 960)")
    ap.add_argument("--min-jump", type=float, default=MIN_JUMP, help="brightness jump needed to count a hit (default: from calibration)")
    ap.add_argument("--calibrate", type=float, default=60, help="seconds of dark frames to learn the sensor (default 60)")
    ap.add_argument("--exposure", type=float, default=-1, help="camera exposure setting (DirectShow log2 seconds, default -1); 'none' style: pass 99 to leave it alone")
    ap.add_argument("--gain", type=float, default=None, help="camera gain, if the camera supports it")
    ap.add_argument("--preview", action="store_true", help="show a live window of everything caught so far")
    ap.add_argument("--simulate", action="store_true", help="use fake particles instead of the camera")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras(); return

    run_dir = os.path.join(args.out, dt.datetime.now().strftime("%Y-%m-%d_%H%M%S") + ("_sim" if args.simulate else ""))
    hits_dir = os.path.join(run_dir, "hits")
    os.makedirs(hits_dir, exist_ok=True)
    logf = open(os.path.join(run_dir, "run_log.txt"), "a", encoding="utf-8")

    def log(msg):
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line); logf.write(line + "\n"); logf.flush()

    log(f"settings: {vars(args)}")
    if args.simulate:
        sim = Simulator()
        grab = lambda i: (True, sim.read(i))
    else:
        cap = open_camera(args.camera, None if args.exposure == 99 else args.exposure, args.gain, log, args.width, args.height)
        grab = lambda i: cap.read()

    limit = None
    if args.hours: limit = args.hours * 3600
    if args.minutes: limit = (limit or 0) + args.minutes * 60

    # ---- calibration: learn each pixel's normal dark level and noise
    log(f"calibrating for {args.calibrate:.0f} s. Keep the camera covered and dark.")
    t0 = time.time(); count = 0; mean = m2 = cal_max = None; i = 0
    while (count < 40) if args.simulate else (time.time() - t0 < args.calibrate or count < 20):
        ok, frame = grab(i); i += 1
        if not ok:
            continue
        g = to_gray(frame)
        count += 1
        if mean is None:
            mean = g.copy(); m2 = np.zeros_like(g); cal_max = g.copy()
        else:
            d = g - mean; mean += d / count; m2 += d * (g - mean); np.maximum(cal_max, g, out=cal_max)
    std = np.sqrt(m2 / max(count - 1, 1)) + 0.5
    level, spread = float(np.median(mean)), float(np.median(std))
    hot = mean > level + max(HOT_SIGMA * float(mean.std()), 20)
    log(f"calibration done: {count} frames, dark level {level:.1f}, typical noise {spread:.2f}, "
        f"{int(hot.sum())} hot pixels ignored")
    if level > 60:
        log("WARNING: the 'dark' frames are fairly bright. Light may be getting in, or exposure/gain is very high.")

    cal_secs = time.time() - t0
    h, w = mean.shape
    scale = w / 640.0          # shape rules were tuned at 640 px wide
    # The biggest jump any normal pixel made during calibration is the noise ceiling; hits must clear it.
    ceiling = float((cal_max - mean)[~hot].max()) if (~hot).any() else 0.0
    min_jump = args.min_jump if args.min_jump is not None else max(4.0, math.ceil(ceiling) + 3)
    log(f"noise ceiling {ceiling:.1f} levels, so a hit must jump at least {min_jump:.0f} levels")
    if not args.simulate:
        fps = count / max(cal_secs, 1e-9)
        msg = f"camera delivering {fps:.1f} frames per second at {w}x{h}"
        if args.exposure not in (None, 99):
            duty = min(1.0, fps * 2.0 ** args.exposure)
            msg += f"; exposure {args.exposure:g} is about 1/{2 ** -args.exposure:.0f} s, so the sensor is watching ~{100 * duty:.0f}% of the time"
            if duty < 0.5:
                msg += f". Try a longer exposure, e.g. --exposure {-round(math.log2(max(fps, 1.0)))}"
        log(msg)
        if fps < 2.0:
            log("WARNING: under 2 frames per second. A hung camera hands back old frames about once a second; "
                "unplug and replug it, then restart.")
    else:
        fps = None
    seed_thr = mean + np.maximum(K_SEED * std, min_jump)
    grow_thr = mean + np.maximum(K_GROW * std, min_jump / 2)
    night_map = np.zeros((h, w), np.float32)

    fields = ["time", "elapsed_s", "frame", "clusters_in_frame", "kind", "pixels", "peak", "total", "length", "width", "wobble", "x", "y", "picture"]
    csvf = open(os.path.join(run_dir, "events.csv"), "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(csvf, fieldnames=fields); wr.writeheader()

    counts = {"track": 0, "worm": 0, "spot": 0, "artifact": 0}
    start = time.time(); last_report = start; frames = 0; leaks = 0; rate_t0 = start; rate_n0 = 0; slow = False
    log("watching for particles. Ctrl+C to stop" + (" (or q in the preview window)" if args.preview else "") + ".")
    try:
        while limit is None or time.time() - start < limit:
            ok, frame = grab(i); i += 1
            if not ok:
                time.sleep(0.05); continue
            frames += 1
            g = to_gray(frame)
            # A hung webcam hands back stale frames about once a second (the driver's timeout), so watch
            # the frame rate. (Identical frames prove nothing: a very quiet sensor can give all-black frames.)
            if fps and time.time() - rate_t0 >= 60:
                rate = (frames - rate_n0) / (time.time() - rate_t0)
                if rate < 0.3 * fps and not slow:
                    log(f"WARNING: frame rate fell to {rate:.1f} per second (was {fps:.1f}). The camera may have hung; "
                        "unplug and replug it, then restart.")
                    slow = True
                elif rate >= 0.6 * fps and slow:
                    log(f"frame rate back to {rate:.1f} per second")
                    slow = False
                rate_t0, rate_n0 = time.time(), frames
            seeds = (g > seed_thr) & ~hot
            n_seed = int(seeds.sum())
            if n_seed == 0:
                # quiet frame: let the baseline follow slow temperature drift
                if frames % 10 == 0:
                    mean += 0.01 * (g - mean)
                    seed_thr = mean + np.maximum(K_SEED * std, min_jump)
                    grow_thr = mean + np.maximum(K_GROW * std, min_jump / 2)
            elif n_seed > LIGHT_LEAK * h * w:
                leaks += 1
                if leaks <= 5 or leaks % 100 == 0:
                    log(f"frame {i}: {n_seed} bright pixels at once, looks like light getting in (skipped)")
            else:
                grown = ((g > grow_thr) & ~hot).astype(np.uint8)
                n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
                seed_labels = set(np.unique(lab[seeds])) - {0}
                stamp = now_iso(); elapsed = time.time() - start
                for k in sorted(seed_labels):
                    ys, xs = np.nonzero(lab == k)
                    kind, length, width, wobble = classify(ys, xs, w, scale)
                    vals = g[ys, xs] - mean[ys, xs]
                    cy, cx = int(ys.mean()), int(xs.mean())
                    counts[kind] += 1
                    if kind != "artifact":
                        night_map[ys, xs] = np.maximum(night_map[ys, xs], vals)
                    # zoomed picture of the hit: a 384x384 image of the area around it, same field of view at any resolution
                    half = int(32 * scale); zoom = max(1, int(round(6 / scale)))
                    y0, x0 = max(cy - half, 0), max(cx - half, 0)
                    crop = np.clip(g[y0:y0 + 2 * half, x0:x0 + 2 * half] - mean[y0:y0 + 2 * half, x0:x0 + 2 * half], 0, None)
                    crop = (255 * crop / max(float(crop.max()), 1.0)).astype(np.uint8)
                    crop = cv2.resize(crop, (crop.shape[1] * zoom, crop.shape[0] * zoom), interpolation=cv2.INTER_NEAREST)
                    crop = cv2.applyColorMap(crop, cv2.COLORMAP_INFERNO)
                    name = f"{dt.datetime.now().strftime('%H%M%S_%f')}_{kind}.png"
                    cv2.imwrite(os.path.join(hits_dir, name), crop)
                    wr.writerow({"time": stamp, "elapsed_s": f"{elapsed:.3f}", "frame": i, "clusters_in_frame": len(seed_labels), "kind": kind,
                                 "pixels": len(ys), "peak": f"{float(vals.max()):.1f}", "total": f"{float(vals.sum()):.1f}",
                                 "length": f"{length:.1f}", "width": f"{width:.1f}", "wobble": f"{wobble:.2f}",
                                 "x": cx, "y": cy, "picture": name})
                    if kind != "artifact":
                        print(f"  {stamp[11:19]}  {kind:5s}  {len(ys):3d} px  length {length:5.1f}  at ({cx},{cy})")
                csvf.flush()

            if args.preview and frames % 5 == 0:
                view = cv2.applyColorMap(np.clip(night_map * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                txt = f"tracks {counts['track']}  worms {counts['worm']}  spots {counts['spot']}"
                cv2.putText(view, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imshow("cosmic rays (q to quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if time.time() - last_report > 600:
                hrs = (time.time() - start) / 3600
                log(f"{frames} frames, tracks {counts['track']}, worms {counts['worm']}, spots {counts['spot']} "
                    f"({sum(counts[k] for k in ('track', 'worm', 'spot')) / max(hrs, 1e-9):.1f} per hour)")
                last_report = time.time()
    except KeyboardInterrupt:
        pass

    hrs = (time.time() - start) / 3600
    nm = cv2.applyColorMap(np.clip(night_map * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(os.path.join(run_dir, "night_map.png"), nm)
    log(f"stopped after {hrs * 60:.1f} min, {frames} frames ({frames / max(hrs * 3600, 1e-9):.1f} per second). "
        f"tracks {counts['track']}, worms {counts['worm']}, spots {counts['spot']}, artifacts {counts['artifact']}, "
        f"light-leak frames {leaks}")
    log(f"results in {run_dir}")
    if args.simulate:
        truth = {}
        for _, kind in sim.truth:
            truth[kind] = truth.get(kind, 0) + 1
        log(f"simulation truth (particles injected): {truth}")
    csvf.close(); logf.close()
    if not args.simulate:
        cap.release()
    if args.preview:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
