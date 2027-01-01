# SPDX-License-Identifier: AGPL-3.0-or-later
"""List the LTE cells around the board in a table, with ESP-SDR burst firmware. Receive only.

A burst holds 16 MHz, so one tuning searches every 100 kHz centre in 14 MHz at once. What repeats
is then read with cell_info.py.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import contextlib
import io
import os
import random
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # before NumPy, also for the worker processes
import numpy as np
import serial

import lte_decode as lte
from cell_info import read_cell
from receive import capture, command, connect, gpio_setting

BANDS = {1: (2110, 2170), 2: (1930, 1990), 3: (1805, 1880), 4: (2110, 2155), 7: (2620, 2690), 9: (1844.9, 1879.9),
         10: (2110, 2170), 25: (1930, 1995), 30: (2350, 2360), 33: (1900, 1920), 34: (2010, 2025),
         38: (2570, 2620), 39: (1880, 1920), 40: (2300, 2400), 41: (2496, 2690), 65: (2110, 2200), 66: (2110, 2200)}
STEP = 14           # MHz between tunings: centres up to 7 MHz away are searched, a burst holds 8 on each side
SIZE = 16384        # FFT of a burst, bins of 977 Hz
NARROW = 2048       # bins kept around a centre: 2 MS/s
HALF = 500          # bins on each side that hold the 62 subcarriers and the frequency error
ERRORS = np.arange(-3, 4) * 7.5e3      # Hz, crystal error tried
LOOK_CLOSER = 0.45  # PSS match from which the SSS is checked
CLOSER = 5          # centres per burst that are checked
LOWEST = 1842       # MHz: an ESP32C6 with ESP-SDR 1e8715f says OK to a lower tuning, but does not go there


def references():
    """Spectra of the three PSS at every frequency error, on the bins -HALF..HALF. Unit energy."""
    n = np.arange(round(lte.CAPTURE_RATE / 15e3))
    k = np.r_[-31:0, 1:32]
    wave = np.exp(2j * np.pi * np.outer(n, k) * 15e3 / lte.CAPTURE_RATE)
    rows = []
    for nid2 in range(3):
        x = wave @ lte.pss(nid2)
        for f in ERRORS:
            s = np.fft.fft(x * np.exp(2j * np.pi * f * n / lte.CAPTURE_RATE), SIZE)[np.arange(-HALF, HALF + 1)]
            rows.append(s / np.linalg.norm(s))
    return np.conj(rows)


REFERENCES = references()


def pss_match(raw, shifts):
    """Best PSS match (0 to 1) at each of the centres, in Hz from the tuning."""
    x = np.fft.fft(raw[:lte.USED] - raw[:lte.USED].mean(), SIZE)
    around = np.arange(-HALF, HALF + 1)
    long = round(NARROW * lte.CAPTURE_RATE / SIZE / 15e3)          # samples in a PSS at the narrow rate
    usable = int(NARROW * lte.USED / SIZE) - long
    out = []
    for shift in shifts:
        part = x[(around + round(shift * SIZE / lte.CAPTURE_RATE)) % SIZE]
        spectra = np.zeros((len(REFERENCES) + 1, NARROW), complex)
        spectra[:-1, around] = part * REFERENCES
        spectra[-1, around] = part
        y = np.abs(np.fft.ifft(spectra, axis=1)) ** 2
        power = np.cumsum(np.r_[0, y[-1], y[-1, :long]])
        energy = (power[long:long + usable] - power[:usable]) / NARROW        # a reference holds 1 / NARROW
        energy = np.maximum(energy, 0.05 * energy.mean())
        out.append(np.sqrt((y[:-1, :usable].max(axis=0) / energy).max()))
    return np.array(out)


def look_everywhere(job):
    """Cells in one burst: (centre in Hz from the tuning as received, PCI, layout, match of the PSS)."""
    data, shifts = job
    raw = lte.unpack(data)
    match = pss_match(raw, shifts)
    seen = {}
    for i in np.argsort(-match)[:CLOSER]:
        if match[i] < LOOK_CLOSER:
            break
        f = lte.find_cell(raw, shifts[i])
        if f and f["pss"] > 0.5 and f["sss"] > 0.6 and f["sss"] > 1.3 * f["second"]:
            key = f["cell"].pci, f["cell"].layout
            if key not in seen or seen[key][-1] < f["pss"]:
                seen[key] = float(shifts[i] + f["cell"].cfo), *key, f["pss"]
    return list(seen.values())


def group(seen, least=3):
    """Sightings (Hz, PCI, layout, match) -> cells seen `least` times at one frequency: (Hz, PCI, layout, times, match)."""
    groups = defaultdict(list)
    for hz, pci, layout, match in sorted(seen):
        same = groups[pci, layout]
        if same and hz - same[-1][-1][0] < 15e3:
            same[-1].append((hz, match))
        else:
            same.append([(hz, match)])
    return [(float(np.median([h for h, _ in g])), *key, len(g), float(np.median([m for _, m in g])))
            for key, runs in groups.items() for g in runs if len(g) >= least]


def without_images(rows):
    """Leaves out the weaker of two sightings of one cell exactly a sample rate apart: it is a mirror image."""
    return [a for a in rows if not any(
        a[1:3] == b[1:3] and abs(abs(a[0] - b[0]) - lte.CAPTURE_RATE / 1e6) < 0.15 and (b[3], b[4]) > (a[3], a[4]) for b in rows)]


def on_raster(hz, ppm):
    """The carrier in MHz: a multiple of 100 kHz, once the crystal error is known."""
    return round(hz / (1 + ppm * 1e-6) / 1e5) / 10


def crystal(cells):
    """Error in ppm that puts all carriers closest to the 100 kHz raster, weighted by how often they were seen."""
    tries = np.arange(-15, 15.01, 0.1)
    hz = np.array([c[0] for c in cells])
    times = np.array([c[3] for c in cells])
    off = hz[:, None] / (1 + tries * 1e-6) / 1e5
    cost = (times[:, None] * np.abs(off - np.round(off))).sum(axis=0) + 1e-3 * np.abs(tries)     # prefer a small one
    return float(tries[np.argmin(cost)])


@contextlib.contextmanager
def receiver(args):
    with serial.Serial(args.port, 2000000, timeout=2, write_timeout=2) as port:
        count = connect(port, False, False)
        if "CAPPHASE" not in command(port, "CAPS").split() or count < lte.USED:
            raise SystemExit("cell_table.py needs newer burst firmware, see the README. On the board now: " + command(port, "VERSION?"))
        try:
            for pin, state in args.gpio:
                command(port, f"GPIO {pin} {state}")
            # Wide open, a cell 9 to 15 MHz away folds into the burst and shows up 16 MHz from where it is.
            command(port, "BANDWIDTH 12")
            yield port, count
        finally:
            port.write(b"BANDWIDTH 0\nRELEASE\n")


def listen(port, count, tune, shifts, bursts, pool):
    """Starts the search for cells `shifts` Hz from the tuning: an iterator of sightings per burst, None if it cannot tune."""
    if command(port, f"FREQ {tune}") != "OK":
        return None
    shots = []
    for n in range(bursts):
        command(port, f"CAPPHASE FIXED {500 * (n % 2)}")     # two phases, so that no edge hides a cell
        time.sleep(random.uniform(0, 0.005))
        shots.append((capture(port, count), shifts))
    return pool.map(look_everywhere, shots, chunksize=2)


def sweep(args, tunings, pool):
    jobs = []
    with receiver(args) as (port, count):
        for n, (tune, shifts) in enumerate(tunings, 1):
            found = listen(port, count, tune, shifts, args.bursts, pool)
            if found is None:
                print(f"\n{tune} MHz: cannot be tuned", flush=True)
                continue
            jobs.append((tune, found))
            print(f"\rlistened at {tune} MHz ({n} of {len(tunings)})", end="", flush=True)
    print(flush=True)
    return [(tune * 1e6 + hz, *rest) for tune, found in jobs for cells in found for hz, *rest in cells]


def image_of(below, above):
    """Where a cell really is, in MHz from where it showed up, from how often it was heard tuned 6 MHz below and above.

    Tuned below, a cell 16 MHz higher is 22 MHz away and the filter stops it; tuned above, the same for one 16 MHz lower."""
    if max(below, above) < 4 or min(below, above) * 6 > max(below, above):
        return 0
    return 16 if above > below else -16


def beside(mhz):
    """Tunings 6 MHz below and above a cell, for image_of. Closer if the radio cannot go that low."""
    below = round(mhz) - 6
    return max(below, LOWEST) if mhz >= LOWEST else below, round(mhz) + 6


def images(args, rows, pool):
    """Rows that are mirror images of a cell 16 MHz away: {row key: real MHz}."""
    jobs = []
    with receiver(args) as (port, count):
        for mhz in sorted({row[0] for row in rows}):
            heard = [listen(port, count, tune, np.array([(mhz - tune) * 1e6]), 50, pool) for tune in beside(mhz)]
            if None not in heard:
                jobs.append((mhz, [[c[1:3] for cells in found for c in cells] for found in heard]))
    out = {}
    for mhz, (below, above) in jobs:
        for row in rows:
            if row[0] == mhz and (away := image_of(below.count(row[1:3]), above.count(row[1:3]))):
                out[row[:3]] = mhz + away
    return out


def read(args, mhz, pool):
    """MIB and SIB1. Most 20 MHz cells need a tuning beside the centre, and which side depends on the cell."""
    best = {}
    for offset in (-2, 2, 0):
        found = {}
        wanted = argparse.Namespace(port=args.port, gpio=args.gpio, tune_offset_mhz=offset, bursts=60, rounds=3, si=False)
        with contextlib.redirect_stdout(io.StringIO()):
            read_cell(wanted, mhz, pool, found)
        if len(found) > len(best):
            best = found
        if "sib1" in best:
            break
        time.sleep(1)
    return best


def tunings_for(ranges):
    """(tuned MHz, centres in Hz from it): every 100 kHz centre once."""
    centres = sorted({n for low, high in ranges for n in range(round(low * 10) + 7, round(high * 10) - 6)})
    out = []
    while centres:
        tune = -(-(centres[0] + STEP * 5 - 5) // 10)
        part = [n for n in centres if n <= tune * 10 + STEP * 5]
        out.append((tune, np.array([(n - tune * 10) * 1e5 for n in part])))
        centres = centres[len(part):]
    return out


def band_or_range(text):
    if "-" in text:
        low, high = map(float, text.split("-"))
        if not 0 < high - low <= 400:
            raise argparse.ArgumentTypeError("a range is LOW-HIGH in MHz, 400 MHz at most")
        return low, high
    if int(text) not in BANDS:
        raise argparse.ArgumentTypeError(f"bands: {', '.join(map(str, BANDS))}, or give LOW-HIGH in MHz")
    return BANDS[int(text)]


def show(rows, hide, read_them):
    x = lambda value: "x" if hide else str(value)
    print(f"\n{'MHz':>7} {'band':>5} {'PCI':>4} {'type':>5} {'width':>7} {'ports':>6} {'heard':>6} {'match':>6}  details")
    for mhz, pci, layout, times, match, found in rows:
        mib, sib1 = found.get("mib"), found.get("sib1")
        width = f"{ {6: 1.4, 15: 3, 25: 5, 50: 10, 75: 15, 100: 20}.get(mib['rb'], '?')} MHz" if mib else "-"
        details = "" if not read_them else "no MIB (weak?)" if not mib else "no SIB1" if not sib1 else (
            f"PLMN {' '.join(map(x, sib1['plmns']))} TAC {x(sib1['tac'])} cell {x(sib1['cell_id'])}" + (" barred" if sib1["barred"] else ""))
        print(f"{mhz:7.1f} {sib1['band'] if sib1 else '-':>5} {x(pci):>4} {layout:>5} {width:>7} {mib['ports'] if mib else '-':>6} "
              f"{times or '-':>6} {f'{match:.2f}' if times else '-':>6}  {details}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("where", nargs="+", type=band_or_range, metavar="BAND",
                        help="band numbers (1 7 40) or ranges in MHz (2620-2690)")
    parser.add_argument("--bursts", type=int, default=100, help="bursts per 14 MHz")
    parser.add_argument("--no-details", action="store_true", help="only search, do not read MIB and SIB1")
    parser.add_argument("--hide", action="store_true", help="print x for everything that identifies a cell, to share the table")
    parser.add_argument("--gpio", action="append", type=gpio_setting, default=[], metavar="PIN=STATE",
                        help="set a spare GPIO (Z, 0 or 1) before tuning: for a board with an antenna switch")
    args = parser.parse_args()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
            cells = group(sweep(args, tunings_for(args.where), pool))
            ppm = crystal(cells) if cells else 0.0
            rows = {}
            for hz, pci, layout, times, match in cells:
                row = on_raster(hz, ppm), pci, layout, times, match, {}
                if row[:3] not in rows or rows[row[:3]][3] < times:
                    rows[row[:3]] = row
            rows = without_images([rows[key] for key in sorted(rows)])
            if rows:
                time.sleep(1)
                print("checking that each is where it seems to be", flush=True)
                mirrored = images(args, rows, pool)
                for line in sorted({f"{key[0]:.1f} MHz is a mirror image of a cell at {real:.1f} MHz" for key, real in mirrored.items()}):
                    print(line)
                rows = [row for row in rows if row[:3] not in mirrored]
            for mhz in [] if args.no_details else sorted({row[0] for row in rows}):
                print(f"reading the cell at {mhz:.1f} MHz", flush=True)
                time.sleep(1)
                found = read(args, mhz, pool)
                if "cell" not in found:
                    continue
                key = mhz, found["cell"].pci, found["cell"].layout
                if not any(row[:3] == key for row in rows):      # another cell on the same frequency
                    rows.append((*key, 0, float("nan"), {}))
                next(row for row in rows if row[:3] == key)[-1].update(found)
            rows.sort(key=lambda row: row[:3])
    except serial.SerialException as exc:
        raise SystemExit(f"Serial port {args.port}: {exc}")
    if rows:
        show(rows, args.hide, not args.no_details)
    print(f"\n{len(rows)} cells, crystal {ppm:+.1f} ppm, {time.perf_counter() - start:.0f} s" if rows else "No cell found")


if __name__ == "__main__":
    main()
