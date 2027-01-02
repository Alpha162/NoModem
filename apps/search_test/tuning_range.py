# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure between which frequencies the radio really goes where ESP-SDR burst firmware tunes it. Receive only.

ESP-SDR says OK to anything from 100 to 6000 MHz. No signal generator is needed to see what the radio makes of it:
the board's 40 MHz crystal leaks into the receiver at every multiple of 40 MHz. Tuned to 1877 MHz, a thin line
has to stand at exactly +3 MHz (1880). If it is not there, the radio is not at 1877 MHz.
"""
import argparse
import time

import numpy as np
import serial

import lte_decode as lte
from receive import capture, command, connect, gpio_setting

CRYSTAL = 40        # MHz
REACH = 7           # MHz from the tuning at which a line can still be seen, a burst holds 8 on each side
CLEAR = 8           # dB above its surroundings that make a line
SIZE = 16384        # FFT of a burst, bins of 977 Hz


def line(raws, offset_mhz):
    """How far a line at exactly this offset stands above its surroundings, in dB.

    The median over the bursts: blips turn up anywhere, but only in some of them. The crystal makes the line and
    the tuning, so its error does not move the line."""
    hz = np.fft.fftfreq(SIZE, 1 / lte.CAPTURE_RATE)
    power = np.median([np.abs(np.fft.fft((raw - raw.mean()) * np.hanning(len(raw)), SIZE)) ** 2 for raw in raws], axis=0)
    away = np.abs(hz - offset_mhz * 1e6)
    return float(10 * np.log10(power[away < 1500].max() / np.median(power[(away > 30e3) & (away < 300e3)])))


def harmonic(tune):
    return round(tune / CRYSTAL) * CRYSTAL


def main_run(seen):
    """First and last of the longest run of crystal harmonics with a line. seen: {harmonic: bool}"""
    best, run = [], []
    for h in sorted(seen):
        run = run + [h] if seen[h] else []
        best = max(best, run, key=len)
    return (best[0], best[-1]) if best else None


def edge(good, start, step):
    """Walks from `start` in steps of +-1 MHz until two tested tunings in a row fail: (last good, first bad or None)."""
    last, missed = None, []
    for tune in sorted((t for t in good if (t - start) * step >= 0), reverse=step < 0):
        if good[tune]:
            last, missed = tune, []
        else:
            missed.append(tune)
            if len(missed) == 2:
                break
    return last, missed[0] if missed else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port")
    parser.add_argument("--low", type=int, default=1700, help="MHz, where to start (default 1700)")
    parser.add_argument("--high", type=int, default=3000, help="MHz, where to stop (default 3000)")
    parser.add_argument("--bursts", type=int, default=6, help="bursts per tuning")
    parser.add_argument("--verbose", action="store_true", help="print every tuning")
    parser.add_argument("--gpio", action="append", type=gpio_setting, default=[], metavar="PIN=STATE",
                        help="set a spare GPIO (Z, 0 or 1) before tuning: for a board with an antenna switch")
    args = parser.parse_args()
    first, last = -(-args.low // CRYSTAL) * CRYSTAL, args.high // CRYSTAL * CRYSTAL
    if args.bursts < 3 or not 120 <= first < last <= 5960:
        parser.error("expected 3 bursts or more and a range inside 100 to 6000 MHz")
    start, good = time.perf_counter(), {}
    try:
        with serial.Serial(args.port, 2000000, timeout=2, write_timeout=2) as port:
            count = connect(port, False)
            print(command(port, "VERSION?"), flush=True)

            def test(tune):
                if tune in good:
                    return good[tune]
                if command(port, f"FREQ {tune}") != "OK":
                    good[tune] = False
                    return False
                db = line([lte.unpack(capture(port, count)) for _ in range(args.bursts)], harmonic(tune) - tune)
                good[tune] = db > CLEAR
                if args.verbose:
                    print(f"  {tune} MHz: {harmonic(tune)} {'in place' if good[tune] else 'not there'} ({db:.0f} dB)", flush=True)
                return good[tune]

            try:
                for pin, state in args.gpio:
                    command(port, f"GPIO {pin} {state}")
                seen = {h: any([test(h - 4), test(h + 4)]) for h in range(first, last + 1, CRYSTAL)}
                print("multiples of 40 MHz with a line:", *(h for h in seen if seen[h]))
                print("without:", *(h for h in seen if not seen[h]))
                run = main_run(seen)
                if run is None:
                    raise SystemExit("No line anywhere: this board's crystal cannot be heard, so this test says nothing")
                for h in {run[0] - CRYSTAL, run[0], run[1], run[1] + CRYSTAL} & set(seen):
                    for tune in range(h - REACH, h + REACH + 1):
                        if tune != h:                   # its own line would be at 0 Hz, where there is always something
                            test(tune)
            finally:
                port.write(b"RELEASE\n")
    except serial.SerialException as exc:
        raise SystemExit(f"Serial port {args.port}: {exc}")
    for name, step, from_ in ("lowest", -1, run[0] + REACH), ("highest", 1, run[1] - REACH):
        works, fails = edge(good, from_, step)
        print(f"{name}: {works} MHz works, " + ("the end of the range that was tested" if fails is None else f"{fails} MHz does not") +
              (" (nothing can be seen in between)" if fails and abs(fails - works) > 2 else ""))
    print(f"{time.perf_counter() - start:.0f} s. One board at one temperature: yours can differ from another.")


if __name__ == "__main__":
    main()
