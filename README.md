# Cosmic ray webcam

A covered webcam catches particles: cosmic-ray muons from the sky, and electrons and gamma rays from ordinary
radioactivity around you. Each one lights a few pixels for a single frame. `cosmic.py` learns what the dark
sensor normally looks like, saves every hit as a picture, and sorts it into the three kinds from the DECO
phone-detector paper (Meehan et al., 2017):

| kind  | looks like          | usually from                                     |
|-------|---------------------|--------------------------------------------------|
| track | long and straight   | a cosmic-ray muon passing through                 |
| worm  | long and curvy      | a low-energy electron from local radioactivity   |
| spot  | small and round     | gamma rays, alpha particles, or a muon head-on   |

## Setup (once)

In PowerShell:

```
cd webcam-cosmic-rays
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install numpy opencv-python
```

(Python 3.13 on purpose: OpenCV may not have packages for the newest Python yet. On Linux or macOS use `.venv/bin/python` instead of `.venv\Scripts\python`.)

Check it works with fake particles, no camera needed:

```
.venv\Scripts\python cosmic.py --simulate --minutes 1
```

## Prepare the camera

1. Cover the lens with several layers of black electrical tape.
2. Put the whole camera under a box or a folded dark cloth. After that, room lights don't matter.
3. Find its number: `.venv\Scripts\python cosmic.py --list-cameras`

## Run it

First a short test with the live window:

```
.venv\Scripts\python cosmic.py --camera 0 --preview --minutes 10
```

Look at `run_log.txt` in the new folder under `runs\`. The "dark level" should be low (under about 20).
If you see "light getting in" warnings, add tape or cover it better.

Then overnight:

```
.venv\Scripts\python cosmic.py --camera 0 --hours 8
```

In the morning: `runs\<date_time>\night_map.png` shows every particle of the night on one image, `hits\`
has a zoomed picture of each one (the file name says what kind it was judged to be), and `events.csv` lists
them all.

## Settings worth trying

- `--exposure -2` or `-1`: longer exposures catch more per frame but are noisier. Many webcams ignore
  this, which is fine.
- `--gain N`: if your camera supports gain, higher can help faint hits.
- The thresholds at the top of `cosmic.py` (`K_SEED`, `TRACK_WOBBLE` and so on) are commented.

## Experiments

- **Granite.** Granite holds traces of uranium, thorium and potassium-40, so it is mildly radioactive.
  Run one night with nothing nearby, then one with a granite offcut right next to the camera. More worms
  and spots means you're seeing the stone's radioactivity. It's harmless at this level.
- **Banana.** Bananas contain potassium-40 too, but far less than granite. Probably not detectable this
  way, which is its own lesson.
- **Upstairs vs basement.** Muons get through a house easily; some radioactivity sources don't. Compare
  tracks against worms and spots in different spots of the house.

## Random numbers from the sky

```
.venv\Scripts\python random_bits.py runs\<date_time>\events.csv
```

Particle arrivals are random, so the gaps between them are too. The script compares gaps in pairs
(longer = 1, shorter = 0) to make unbiased bits. Expect only a few bits per hour: great as a
demonstration, not something to use on its own for real keys.

## What to expect

A webcam sensor is tiny, so hits are rare: expect a handful per hour, varying by camera. Tracks (muons) are
the rarest. The classifier's biggest weakness is gently curving worms, which can look like short tracks;
the DECO paper's neural network made the same mistake most often.

## Example run (`example_run/`)

A Logitech C270 on Windows, taped over and boxed, run for 8 hours overnight at 1280x960. The settings were `--exposure -3 --gain 255`, giving about 7.3 frames per second, with the sensor watching about 92% of the time. Calibration found a dark level of 0, noise of 0.5, and no hot pixels.

Result: **7 tracks, 0 worms, 146 spots** in 480 minutes, about 19 per hour, with no light-leak frames. `night_map.png` stacks every hit from the night. `hits/` has the seven tracks and one spot. `events.csv` lists them all.

![night map](example_run/night_map.png)

Many webcams clamp black to zero by default, so a dark frame is all zeros and nothing can be seen. If `run_log.txt` shows a typical noise of 0 and no hits, run `camprobe.py`, which sweeps resolution, exposure, brightness and gain and prints dark level, noise and hot pixels for each. Or run `camsettings.py`, which opens the driver's own dialog with live stats, and turn off every automatic setting.

## Credits

Built by [@awelton85](https://github.com/awelton85) together with Claude (Anthropic), which wrote the code. Classification follows the DECO (Distributed Electronic Cosmic-ray Observatory) project, Meehan et al. 2017.
