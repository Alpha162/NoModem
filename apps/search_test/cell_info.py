# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read the MIB, SIB1 and SI messages of a cell with ESP-SDR burst firmware. Receive only.

One burst is hardly longer than a subframe, so it has to be aimed. CAPPHASE FIXED (ESP-SDR) sets where a burst
starts within the board's millisecond. The cell's frame clock, read from the MIB, tells in which millisecond
to ask for it.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random
import struct
import time

import numpy as np
import serial

import lte_decode as lte
from receive import capture, command, connect, gpio_setting, warn_about

AIM = 23    # where the subframe should begin in the burst, samples at 1.92 MS/s


def look_for_cell(job):
    data, shift = job
    return lte.find_cell(lte.unpack(data), shift)


def look_for_mib(job):
    data, cell = job
    x = lte.narrow(lte.unpack(data), cell.shift, cell.cfo)
    match, delay = lte.recognise(x, cell, 0, AIM)
    return lte.decode_mib(x, cell, AIM + delay) if match > 0.3 else []


def look_for_si(job):
    """(subframes away from the wanted one, decoded subframe) or None if the cell is not heard."""
    data, cell, wanted = job
    raw = lte.unpack(data)
    x = lte.narrow(raw, cell.shift, cell.cfo)
    match, delay, away = max((*lte.recognise(x, cell, (wanted + d) % 10, AIM), d) for d in (-1, 0, 1))
    if match < 0.25:
        return None
    return away, lte.decode_subframe(raw, cell, (wanted + away) % 10, AIM + delay)


class Receiver:
    """The board with one port opening: aimed and timed captures."""

    def __init__(self, port, count, pool):
        self.port, self.count, self.pool = port, count, pool
        self.base = time.perf_counter()
        self.phase = self.drift = self.clock = 0.0

    def seconds(self):
        return time.perf_counter() - self.base

    def fixed(self, offset):
        command(self.port, f"CAPPHASE FIXED {int(round(offset)) % 1000}")

    def aim(self, cell, when):
        self.fixed(self.phase + self.drift * when - (cell.pss_place + AIM) / 1.92)

    def capture(self):
        return capture(self.port, self.count)

    def find(self, shift, bursts):
        """The strongest cell, seen at least three times. Two capture phases, so that no edge hides it."""
        shots = []
        for n in range(bursts):
            offset = 500 * (n % 2)
            self.fixed(offset)
            time.sleep(random.uniform(0, 0.005))
            shots.append((self.seconds(), offset, self.capture()))
        found = self.pool.map(look_for_cell, [(data, shift) for *_, data in shots], chunksize=4)
        good = [(t, offset, f) for (t, offset, _), f in zip(shots, found)
                if f and f["pss"] > 0.5 and f["sss"] > 0.6 and f["sss"] > 1.3 * f["second"]]
        votes = Counter((f["cell"].pci, f["cell"].layout) for *_, f in good).most_common(1)
        if not votes or votes[0][1] < 3:
            return None, 0
        same = [(t, offset, f) for t, offset, f in good if (f["cell"].pci, f["cell"].layout) == votes[0][0]]
        cfo = float(np.median([f["cell"].cfo for *_, f in same]))
        # One crystal makes the carrier and the board's millisecond: Hz per MHz is also microseconds per second.
        self.drift = -cfo / self.mhz
        turns = [(f["place"] / 1.92 + offset - self.drift * t) / 1000 for t, offset, f in same]
        self.phase = np.angle(np.mean(np.exp(2j * np.pi * np.array(turns)))) / (2 * np.pi) * 1000
        return lte.Cell(votes[0][0][0], votes[0][0][1], cfo, shift), len(same)

    def frame_clock(self, cell, rounds=4, bursts=60):
        """Reads MIBs until they agree on the cell's frame clock. Returns (MIB, how many) or (None, 0)."""
        seen = []
        for _ in range(rounds):
            shots = []
            for _ in range(bursts):
                self.aim(cell, self.seconds())
                time.sleep(random.uniform(0, 0.005))
                shots.append((self.seconds(), self.capture()))
            found = self.pool.map(look_for_mib, [(data, cell) for _, data in shots], chunksize=4)
            seen += [(t, m) for (t, _), mibs in zip(shots, found) for m in mibs]
            fixed_part = Counter((m["ports"], m["rb"], m["phich"], m["ng"]) for _, m in seen)
            if not fixed_part or fixed_part.most_common(1)[0][1] < 3:
                continue
            key = fixed_part.most_common(1)[0][0]
            same = [(t, m) for t, m in seen if (m["ports"], m["rb"], m["phich"], m["ng"]) == key]
            late = np.array([m["sfn"] * 10 - t * 1e3 for t, m in same]) % 10240
            middle = np.angle(np.mean(np.exp(2j * np.pi * late / 10240))) / (2 * np.pi) * 10240
            spread = (late - middle + 5120) % 10240 - 5120
            if np.ptp(spread) < 2:
                self.clock = middle + (spread.min() + spread.max()) / 2
                return same[-1][1], len(same)
        return None, 0

    def now(self):
        """Time since the start of the cell's frame 0, in ms."""
        return self.seconds() * 1e3 + self.clock

    def capture_at(self, cell, subframe_time):
        when = (subframe_time + 0.4 - self.clock) / 1e3   # the capture waits 0 to 1 ms more: aim at the middle
        self.aim(cell, when)
        while (left := when - self.seconds()) > 0:
            if left > 0.003:
                time.sleep(left - 0.002)
        return self.capture()

    def collect(self, cell, period, window, places, bursts, rounds, sib1):
        """Captures the subframes in `places` (ms into the period, in turn) until a block has decoded twice.
        Bursts that landed outside `window` (first ms, length) are left out: they can hold another message."""
        blocks, grants = Counter(), []
        turn = 0
        for _ in range(rounds):
            shots, times = [], []
            for _ in range(bursts):
                offset = places[turn % len(places)]
                turn += 1
                earliest = self.now() + 8
                at = offset + period * np.ceil((earliest - offset) / period)
                times.append(at)
                shots.append((self.capture_at(cell, at), cell, int(at) % 10))
            seen = [(at, *s) for at, s in zip(times, self.pool.map(look_for_si, shots, chunksize=2)) if s]
            if seen and abs(shift := np.mean([away for _, away, _ in seen])) > 0.3:
                self.clock += shift      # the two clocks drift apart slowly
            for at, away, subframe in seen:
                if (at + away - window[0]) % period >= window[1]:
                    continue
                good = [b for b in subframe["blocks"] if (lte.parse_sib1(b) is not None) == sib1]
                blocks.update(good)
                if good or not subframe["blocks"]:
                    grants += subframe["grants"]
            if blocks and blocks.most_common(1)[0][1] >= 2:
                break
        return blocks, grants


def write_pcap(path, blocks):
    """BCCH-DL-SCH messages as link type 147 (user 0). See the README for the Wireshark setting."""
    with open(path, "wb") as out:
        out.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 147))
        for block in blocks:
            out.write(struct.pack("<IIII", 0, 0, len(block), len(block)) + block)


def explain(blocks, grants):
    if blocks:
        return f"decoded {sum(blocks.values())} times" + ("" if len(blocks) == 1 else f", {len(blocks)} DIFFERENT versions")
    if not grants:
        return "no grant found"
    if any(g["distributed"] for g in grants):
        return "sent on distributed resource blocks (not supported)"
    unseen = np.mean([g["unseen"] for g in grants])
    return f"{len(grants)} grants but no block" + (
        f"; {unseen:.0%} of it is outside the captured band: try --tune-offset-mhz" if unseen > 0.3 else "")


def read_cell(args, freq, pool, found=None):
    """Prints what it reads and returns the messages. `found` (a dict) gets the cell, MIB and SIB1 as they turn up."""
    found = {} if found is None else found
    tune = round(freq) + args.tune_offset_mhz
    shift = float(round((freq - tune) * 1e6))
    kept = []
    with serial.Serial(args.port, 2000000, timeout=2, write_timeout=2) as port:
        count = connect(port, False, False)
        if "CAPPHASE" not in command(port, "CAPS").split():
            raise SystemExit("The firmware on the board has no CAPPHASE command. It needs ESP-SDR b0c24f9 or later, for example from\n"
                             "https://espargos.net/espsdr/app/flash.html\nOn the board now: " + command(port, "VERSION?"))
        if count < lte.USED:
            raise SystemExit(f"This needs bursts of {lte.USED} samples, the board gives {count}")
        try:
            for pin, state in args.gpio:
                command(port, f"GPIO {pin} {state}")
            if command(port, f"FREQ {tune}") != "OK":
                raise RuntimeError("Tuning failed")
            radio = Receiver(port, count, pool)
            radio.mhz = freq
            cell, times = radio.find(shift, args.bursts)
            if cell is None:
                print(f"{freq:g} MHz: no cell in {args.bursts} bursts", flush=True)
                return kept
            found["cell"] = cell
            print(f"{freq:g} MHz: PCI {cell.pci}, {cell.layout}, {cell.cfo / freq:+.2f} ppm, in {times} of {args.bursts} bursts", flush=True)
            mib, times = radio.frame_clock(cell)
            if mib is None:
                print("  MIB: not decoded", flush=True)
                return kept
            found["mib"] = mib
            print(f"  MIB ({times} times): {mib['rb']} resource blocks, {mib['ports']} antenna ports, "
                  f"PHICH {mib['phich']} {mib['ng']:.2g}", flush=True)
            if mib["phich"] == "extended" or mib["rb"] < 15:
                print("  SIB1: not supported for this cell")
                return kept
            cell = lte.with_mib(cell, mib)
            blocks, grants = radio.collect(cell, 20, (5, 1), [5], 20, args.rounds, True)     # subframe 5 of even frames
            print(f"  SIB1: {explain(blocks, grants)}", flush=True)
            sib1 = lte.parse_sib1(blocks.most_common(1)[0][0]) if blocks else None
            if sib1 is None:
                return kept
            found["sib1"] = sib1
            kept.append(blocks.most_common(1)[0][0])
            print(f"    PLMN {', '.join(sib1['plmns'])}, TAC {sib1['tac']}, cell {sib1['cell_id']} "
                  f"({sib1['cell_id'] >> 8}/{sib1['cell_id'] & 255}), band {sib1['band']}"
                  + (", barred" if sib1["barred"] else "")
                  + (f", TDD configuration {sib1['tdd'][0]}/{sib1['tdd'][1]}" if sib1["tdd"] else ""), flush=True)
            if not args.si:
                return kept
            downlink = lte.DOWNLINK[sib1["tdd"][0] if sib1["tdd"] else None]
            for n, (frames, sibs) in enumerate(sib1["messages"]):
                start, window = n * sib1["window_ms"], sib1["window_ms"]     # 36.331 5.2.3
                usable = [ms for ms in range(start, start + window)
                          if ms % 10 in downlink and not (ms % 10 == 5 and ms // 10 % 2 == 0)]
                if not usable:
                    continue
                # The cells tried so far always use the first subframe of the window; look at the rest now and then.
                places = [ms for other in usable[1:] or usable for ms in (usable[0], usable[0], other)]
                bursts = 20 if frames <= 16 else 8
                blocks, grants = radio.collect(cell, frames * 10, (start, window), places, bursts, args.rounds, False)
                print(f"  {', '.join(sibs)}: {explain(blocks, grants)}", flush=True)
                for block in blocks:
                    print(f"    {block.hex()}")
                kept += list(blocks)
        finally:
            port.write(b"RELEASE\n")
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("mhz", nargs="+", type=float, help="cell centre in MHz, need not be a whole number")
    parser.add_argument("--si", action="store_true", help="also read the SI messages with SIB2 to SIB18 that SIB1 lists")
    parser.add_argument("--pcap", type=Path, help="write the messages for Wireshark")
    parser.add_argument("--bursts", type=int, default=80, help="bursts to find the cell")
    parser.add_argument("--rounds", type=int, default=5, help="how long to keep trying for each message")
    parser.add_argument("--tune-offset-mhz", type=int, default=0,
                        help="tune this many whole MHz away: a burst holds 16 MHz, so part of a 20 MHz cell is outside it")
    parser.add_argument("--gpio", action="append", type=gpio_setting, default=[], metavar="PIN=STATE",
                        help="set a spare GPIO (Z, 0 or 1) before tuning: for a board with an antenna switch")
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # for the worker processes
    warn_about(round(freq) + args.tune_offset_mhz for freq in args.mhz)
    kept = []
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        for n, freq in enumerate(args.mhz):
            if n:
                time.sleep(2)
            try:
                kept += read_cell(args, freq, pool)
            except serial.SerialException as exc:
                raise SystemExit(f"Serial port {args.port}: {exc}")
    if args.pcap:
        write_pcap(args.pcap, kept)


if __name__ == "__main__":
    main()
