# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic test of lte_decode.py: whole subframes with MIB, PDCCH and a SIB1, through a channel with noise.

The synthesiser takes the positions of the resource elements from the decoder, so it cannot find a wrong position:
that was checked on live cells. It checks the codes, transmit diversity, channel estimate, timing and frequency,
for every antenna count, FDD and TDD, and several bandwidths.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # before NumPy: the work is spread over processes instead
import numpy as np

import lte_decode as lte


def turbo_encode(block):
    parity = lte.crc24a(block)
    bits = np.r_[block, lte.to_bits(parity, 24)]
    size, order = len(bits), lte.turbo_interleaver(len(bits))
    coded, tails = np.zeros((3, size + 4), np.uint8), []
    coded[0, :size] = bits
    for row, sequence in ((1, bits), (2, bits[order])):
        state = 0
        for i, b in enumerate(sequence):
            coded[row, i] = lte.CHECK[state, b]
            state = lte.NEXT[state, b]
        for _ in range(3):
            tails += lte.tail_bits(state)
            state >>= 1
    coded[:, size:] = np.reshape(tails, (4, 3)).T
    return coded.ravel()


def diversity(symbols, ports):
    """36.211 6.3.4.3: symbols -> [port, element]."""
    if ports == 1:
        return symbols[None]
    out = np.zeros((ports, len(symbols)), complex)
    pairs = lte.diversity_pairs(ports)
    for j, (a, b) in enumerate(pairs):
        e = np.arange(2 * j, len(symbols), 2 * len(pairs))
        out[a, e], out[a, e + 1] = symbols[e], symbols[e + 1]
        out[b, e], out[b, e + 1] = -np.conj(symbols[e + 1]), np.conj(symbols[e])
    return out / np.sqrt(2)


def conv_match(bits, count):
    return np.resize(lte.conv_encode(bits).ravel()[lte.conv_order(len(bits))], count)


def make_grid(cell, subframe, rng, mib=None, quarter=0, grant=None, block=None, cfi=2, factor=1):
    """[port, symbol, index]"""
    count = 12 * cell.rb
    grid = np.zeros((cell.ports, 14, count), complex)

    def put(elements, bits):
        symbol, index = np.array(elements).T
        values = lte.qpsk(bits)
        # an odd pair at the end of a 4-port PDSCH is completed with two empty elements
        padded = np.r_[values, np.zeros(-len(values) % 4)]
        grid[:, symbol, index] = diversity(padded, cell.ports)[:, :len(values)]

    everything = [(l, i) for l in range(14) for i in range(count)]
    put(everything, rng.integers(0, 2, 2 * len(everything)))      # other users
    for symbol in range(14):
        i = np.arange(count)
        for ports, step in (((0, 1), (0, 4)), ((2, 3), (1,))):
            if symbol % 7 in step and cell.ports > ports[0]:
                grid[:, symbol, i[i % (6 if cell.ports == 1 else 3) == (
                    ((3 if symbol % 7 == 4 else 0) + cell.pci) % 6 if cell.ports == 1 else cell.pci % 3)]] = 0
        for port in range(cell.ports):
            if symbol % 7 in lte.crs_symbols(port):
                index, values = lte.crs(cell.pci, 2 * subframe + symbol // 7, symbol % 7, port, cell.rb)
                grid[port, symbol, index] = values
    middle = 6 * cell.rb - 36

    def sync(symbol, values):
        grid[:, symbol, middle:middle + 72] = 0
        grid[0, symbol, middle + 5:middle + 67] = values

    if subframe in (0, 5):
        sync(5 if cell.layout == "FDD" else 13, lte.sss(cell.pci, int(subframe == 5)))
        if cell.layout == "FDD":
            sync(6, lte.pss(cell.pci % 3))
    elif cell.layout == "TDD" and subframe in (1, 6):
        sync(2, lte.pss(cell.pci % 3))
    if mib is not None:
        parity = lte.crc16(mib) ^ lte.CRC_MASK[cell.ports]
        coded = conv_match(np.r_[mib, lte.to_bits(parity, 16)], 480) ^ lte.gold(cell.pci, 1920)[480 * quarter:][:480]
        put([(7 + l, middle + i) for l, i in lte.pbch_elements(cell.pci)], coded)
    if grant is not None:
        put(lte.pcfich_elements(cell), lte.CFI_CODE[cfi - 1] ^ lte.pcfich_scrambling(cell, subframe))
        elements = lte.pdcch_elements(cell, cfi, factor)
        bits = rng.integers(0, 2, 2 * len(elements)).astype(np.uint8)
        parity = lte.crc16(grant) ^ lte.SI_RNTI
        bits[:288] = conv_match(np.r_[grant, lte.to_bits(parity, 16)], 288)
        put(elements, bits ^ lte.gold(subframe * 512 + cell.pci, len(bits)))
        fields = lte.read_grant(grant, cell)
        elements = lte.pdsch_elements(cell, subframe, cfi, fields["first"], fields["blocks"])
        bits = np.resize(turbo_encode(block)[lte.turbo_order(len(block) + 24, fields["rv"])], 2 * len(elements))
        put(elements, bits ^ lte.pdsch_scrambling(cell, subframe, len(bits)))
    return grid


def make_burst(cell, grids, rng, snr_db, start_us):
    """Grids of following subframes -> one burst of ESP-SDR words that begins start_us before the second one."""
    offsets = lte.subcarriers(cell.rb)
    delay = np.array([0, 0.3e-6, 0.9e-6])
    signal = []
    paths = (rng.normal(size=(cell.ports, 3)) + 1j * rng.normal(size=(cell.ports, 3))) * [0.8, 0.4, 0.2]
    paths /= np.sqrt(np.sum(np.abs(paths) ** 2))
    channel = paths @ np.exp(-2j * np.pi * delay[:, None] * offsets * 15e3)
    for grid in grids:
        for symbol in range(14):
            f = np.zeros(2048, complex)
            f[offsets % 2048] = (grid[:, symbol] * channel).sum(0)
            s = np.fft.ifft(f)
            signal.append(np.r_[s[-(160 if symbol % 7 == 0 else 144):], s])
    x = np.concatenate(signal)                                       # 30.72 MS/s
    x = x * np.exp(2j * np.pi * (cell.cfo + cell.shift) * np.arange(len(x)) / 30.72e6)
    f = np.fft.fft(x)
    count = len(x) * 25 // 48
    f = np.r_[f[:count // 2], f[-(count // 2):]]
    x = np.fft.ifft(f)[16000 - round(16 * start_us):][:16380]
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    x += (rng.normal(size=16380) + 1j * rng.normal(size=16380)) * np.sqrt(0.5 / 10 ** (snr_db / 10))
    x = np.clip(np.stack([x.real, x.imag]) * 100, -511, 511).round().astype(np.int64) & 1023
    return ((x[0] << 10) | x[1]).astype("<u4").tobytes()


def make_grant(cell, first, blocks, mcs, rv, columns=3):
    whole = blocks - 1
    riv = cell.rb * whole + first if whole <= cell.rb // 2 else cell.rb * (cell.rb - whole) + cell.rb - 1 - first
    tdd = cell.layout == "TDD"
    parts = ((1, 1), (0, 1), (riv, lte.riv_bits(cell.rb)), (mcs, 5), (0, 4 if tdd else 3), (0, 1), (rv, 2),
             (columns - 2, 2), (0, 2 if tdd else 0))
    bits = np.concatenate([lte.to_bits(v, n) for v, n in parts if n])
    return np.r_[bits, np.zeros(lte.format_1a_size(cell) - len(bits), np.uint8)]


def case(job):
    """One burst with subframe 0 (MIB) and one with subframe 5 (system information)."""
    seed, layout, ports, rb, snr = job
    rng = np.random.default_rng(seed)
    pci = int(rng.integers(504))
    cell = lte.Cell(pci, layout, float(rng.uniform(-30e3, 30e3)), float(rng.choice([0, -200e3, 300e3, 1e6])), ports, rb, 1.0)
    mib = np.r_[lte.to_bits(lte.BANDWIDTHS.index(rb), 3), 0, 1, 0, rng.integers(0, 2, 8), np.zeros(10, int)].astype(np.uint8)
    quarter = int(rng.integers(4))
    expected = dict(ports=ports, rb=rb, phich="normal", ng=1.0, sfn=4 * lte.number(mib[6:14]) + quarter)
    # MIB. FDD: the burst begins just before subframe 0. TDD: later, so that the PSS in subframe 1 is inside.
    grids = [make_grid(cell, 9, rng), make_grid(cell, 0, rng, mib, quarter), make_grid(cell, 1, rng), make_grid(cell, 2, rng)]
    raw = lte.unpack(make_burst(cell, grids, rng, snr, 12 if layout == "FDD" else -280))
    found = lte.find_cell(raw, cell.shift)
    right_cell = bool(found) and (found["cell"].pci, found["cell"].layout, found["sf5"]) == (pci, layout, 0)
    right_mib = wrong = False
    if right_cell:
        start = found["place"] - cell.pss_place
        x = lte.narrow(raw, cell.shift, found["cell"].cfo)
        mibs = lte.decode_mib(x, found["cell"], start)
        right_mib, wrong = expected in mibs, any(m != expected for m in mibs)
        other = replace_pci(found["cell"])
        wrong = wrong or bool(lte.decode_mib(x, other, start))
    # system information; resource blocks chosen inside the captured band
    block = rng.integers(0, 2, 224).astype(np.uint8)              # transport size for I_TBS 5, three columns
    seen = np.flatnonzero(np.abs(lte.subcarriers(rb) * 15e3 + cell.shift) < 7.5e6)
    blocks = int(rng.choice([4, 6]))
    first = int(rng.integers(-(-seen[0] // 12), seen[-1] // 12 - blocks + 1))
    grant = make_grant(cell, first, blocks, 5, int(rng.integers(4)))
    assert lte.read_grant(grant, cell)["size"] == 224
    cfi = int(rng.integers({15: 3, 25: 2}.get(rb, 1), 4))         # a narrow cell needs the symbols for one grant
    factor = 1 if layout == "FDD" else int(rng.integers(3))
    grids = [make_grid(cell, 4, rng),
             make_grid(cell, 5, rng, grant=grant, block=block, cfi=cfi, factor=factor),
             make_grid(cell, 6, rng), make_grid(cell, 7, rng)]
    raw = lte.unpack(make_burst(cell, grids, rng, snr, 12))
    near = lte.replace(cell, cfo=cell.cfo + float(rng.uniform(-50, 50)))
    x = lte.narrow(raw, near.shift, near.cfo)
    scores = {s: lte.recognise(x, near, s, 23) for s in range(10)}
    subframe = max(scores, key=lambda s: scores[s][0])
    result = lte.decode_subframe(raw, near, subframe, 23 + scores[subframe][1])
    right_si = result["blocks"] == [np.packbits(block).tobytes()]
    wrong = wrong or any(b != np.packbits(block).tobytes() for b in result["blocks"])
    other = replace_pci(near)
    wrong = wrong or bool(lte.decode_subframe(raw, other, 5, 23)["grants"])
    return right_cell, right_mib, subframe == 5, right_si, wrong


def replace_pci(cell):
    return lte.replace(cell, pci=(cell.pci + 3) % 504)


def put_bits(fields):
    return np.concatenate([lte.to_bits(v, n) for v, n in fields]).astype(np.uint8)


def check_parser():
    digits = [(d, 4) for d in (0, 0, 1)]
    bits = put_bits([(0, 1), (1, 1), (0, 1), (1, 1), (0, 1), (0, 1), (1, 3)]                       # two PLMNs
                    + [(1, 1), *digits, (0, 1), (0, 4), (1, 4), (1, 1)]
                    + [(0, 1), (1, 1), (0, 4), (0, 4), (2, 4), (1, 1)]
                    + [(4660, 16), (0x1234567, 28), (1, 1), (0, 1), (0, 1), (0, 1), (8, 6), (39, 6)]
                    + [(1, 5), (0, 3), (1, 5), (0, 1), (0, 4), (3, 3), (2, 5), (0, 1), (2, 4), (0, 1), (4, 4)]
                    + [(2, 3), (6, 4), (3, 3), (9, 5)])
    got = lte.parse_sib1(np.packbits(bits).tobytes())
    assert got == dict(plmns=["001-01", "001-002"], tac=4660, cell_id=0x1234567, barred=False, min_rsrp_dbm=-124, band=40,
                       messages=[(8, ["SIB2", "SIB3"]), (64, ["SIB5", "SIB7"])], tdd=(2, 6), window_ms=10), got


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=2, help="cases per combination")
    parser.add_argument("--snr", type=float, nargs="+", default=[15.0])
    args = parser.parse_args()
    sizes = lte.source_table("cbsegm.c", "tc_cb_sizes")
    assert len(sizes) == 188
    assert all(len(set(lte.turbo_interleaver(s))) == s for s in sizes)
    assert [lte.transport_size(i, 3) for i in (0, 5, 26)] == [56, 224, 2216]
    check_parser()
    names = ("cell", "MIB", "subframe", "system information", "wrong result")
    failed = False
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        for snr in args.snr:
            combinations = [(layout, ports, rb) for layout in ("FDD", "TDD") for ports in (1, 2, 4) for rb in (15, 25, 50, 75, 100)]
            jobs = [(n * 1000 + i, *c, snr) for n in range(args.repeat) for i, c in enumerate(combinations)]
            results = list(pool.map(case, jobs))
            totals = np.sum(results, 0)
            print(f"{snr:+.0f} dB, {len(jobs)} cases: " + ", ".join(f"{n} {t}" for n, t in zip(names, totals)))
            if snr >= 10:
                # The sync signals come from one antenna only, so a rare deep fade can hide the cell.
                bad = [j for j, r in zip(jobs, results) if r[0] != r[1] or not (r[2] and r[3])]
                for job in bad:
                    print("  failed:", job)
                failed |= bool(bad) or totals[0] < 0.95 * len(jobs)
            failed |= bool(totals[4])
    if failed:
        raise SystemExit(1)
    print("lte_decode: ok")


if __name__ == "__main__":
    main()
