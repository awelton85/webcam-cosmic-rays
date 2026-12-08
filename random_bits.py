"""random_bits.py: turn the arrival times of caught particles into random bits.

Particle arrivals are a random (Poisson) process, so the gaps between them are unpredictable.
Take the gaps in pairs: if the first gap is longer, write 1; if shorter, write 0; if they are
equal (both particles landed in frames the same distance apart), skip the pair.
For independent gaps this gives unbiased bits without any further correction.

usage: python random_bits.py runs/<run folder>/events.csv
Honest limits: a few bits per hour from a webcam. Arrival times are rounded to the camera's
frame times. Fine as a demo or as extra seed material; don't use it alone for real keys.
"""
import csv, sys

path = sys.argv[1] if len(sys.argv) > 1 else "events.csv"
rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["kind"] != "artifact"]
# one arrival per frame (several pieces of the same shower in one frame are one event)
times = sorted({float(r["elapsed_s"]) for r in rows})
gaps = [b - a for a, b in zip(times, times[1:])]
bits = []
skipped = 0
for g1, g2 in zip(gaps[0::2], gaps[1::2]):
    if g1 == g2:
        skipped += 1
    else:
        bits.append("1" if g1 > g2 else "0")

print(f"{len(times)} particle arrivals -> {len(gaps)} gaps -> {len(bits)} bits ({skipped} tied pairs skipped)")
if bits:
    s = "".join(bits)
    print("bits:", s)
    print(f"ones: {s.count('1')} of {len(s)}")
    if len(s) >= 8:
        whole = s[: len(s) - len(s) % 8]
        print("as hex:", "".join(f"{int(whole[i:i + 8], 2):02x}" for i in range(0, len(whole), 8)))
