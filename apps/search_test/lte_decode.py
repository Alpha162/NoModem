# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode LTE broadcast information (MIB, SIB1, SI messages) from single 1 ms ESP-SDR bursts.

Receive-side maths only, numpy only. Follows 3GPP TS 36.211, 36.212 and 36.213; normal cyclic prefix.
Not supported: extended CP or PHICH duration, 6-block cells, and system information scheduled with DCI
format 1C or distributed resource blocks (such a grant is reported, not decoded).
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

CAPTURE_RATE = 16e6
USED = 16375          # samples of a burst used: becomes 1965 at 1.92 MS/s and 31440 at 30.72 MS/s
RATE = 1.92e6         # narrow signal: the 72 centre subcarriers
N = 128               # its FFT size
SYMBOL = N + 9        # symbol pitch inside a slot (the CP of a slot's first symbol is one sample longer)
SLOT = 960
SEEN_HZ = 7.95e6      # a 16 MS/s burst holds nothing further than this from the tuned frequency
SI_RNTI = 0xFFFF
CENTRE = np.r_[-36:0, 1:37]
SYNC = np.r_[-31:0, 1:32]
BANDWIDTHS = (6, 15, 25, 50, 75, 100)
CRC_MASK = {1: 0, 2: 0xFFFF, 4: 0x5555}
DOWNLINK = {  # subframes used for system information, per TDD uplink-downlink configuration
    None: tuple(range(10)), 0: (0, 5), 1: (0, 4, 5, 9), 2: (0, 3, 4, 5, 8, 9), 3: (0, 5, 6, 7, 8, 9),
    4: (0, 4, 5, 6, 7, 8, 9), 5: (0, 3, 4, 5, 6, 7, 8, 9), 6: (0, 5, 9)}


@dataclass(frozen=True)
class Cell:
    pci: int
    layout: str           # "FDD" or "TDD"
    cfo: float            # Hz, cell above the board
    shift: float = 0.0    # Hz, cell centre above the tuned frequency
    ports: int = 0        # from the MIB
    rb: int = 0
    ng: float = 0.0

    @property
    def pss_place(self):
        """Start of the PSS after the start of subframe 0 or 5 (TDD: it is in the next subframe)."""
        return 832 if self.layout == "FDD" else 2 * SLOT + 10 + 2 * SYMBOL


# ------------------------------------------------------------------ bits, codes and tables

def number(bits):
    return int("".join(map(str, bits)) or "0", 2)


def to_bits(value, count):
    return np.array([(value >> (count - 1 - i)) & 1 for i in range(count)], np.uint8)


@lru_cache(4096)
def gold(c_init, count):
    """Pseudo-random sequence, 36.211 7.2."""
    x1 = [1] + [0] * 30
    x2 = [(c_init >> i) & 1 for i in range(31)]
    for i in range(1600 + count - 31):
        x1.append(x1[i + 3] ^ x1[i])
        x2.append(x2[i + 3] ^ x2[i + 2] ^ x2[i + 1] ^ x2[i])
    return np.array(x1[1600:1600 + count], np.uint8) ^ np.array(x2[1600:1600 + count], np.uint8)


def signs(bits):
    return 1.0 - 2.0 * np.asarray(bits)


def qpsk(bits):
    return (signs(bits[::2]) + 1j * signs(bits[1::2])) / np.sqrt(2)


def crc(bits, poly, width):
    top, mask, r = 1 << (width - 1), (1 << width) - 1, 0
    for b in bits:
        r ^= int(b) << (width - 1)
        r = ((r << 1) ^ poly if r & top else r << 1) & mask
    return r


def crc16(bits):
    return crc(bits, 0x1021, 16)


def crc24a(bits):
    return crc(bits, 0x864CFB, 24)


COLUMNS = [1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30]
TURBO_COLUMNS = [0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31]


@lru_cache(None)
def block_interleaver(count):
    """Order in which the 32-column interleaver of the convolutional code reads `count` items."""
    rows = -(-count // 32)
    grid = np.r_[np.full(32 * rows - count, -1), np.arange(count)].reshape(rows, 32)[:, COLUMNS].T.ravel()
    return grid[grid >= 0]


@lru_cache(None)
def conv_order(size):
    """Circular buffer of the convolutional code: position -> index in the 3 x size coded bits."""
    order = block_interleaver(size)
    return np.concatenate([order, order + size, order + 2 * size])


CONV = (0o133, 0o171, 0o165)
PARITY = np.array([bin(i).count("1") & 1 for i in range(128)])
CONV_SIGNS = np.array([[1.0 - 2 * PARITY[g & r] for g in CONV] for r in range(128)])


def conv_encode(bits):
    state = 0
    for b in bits[-6:]:
        state = (int(b) << 5) | (state >> 1)
    out = np.zeros((3, len(bits)), np.uint8)
    for i, b in enumerate(bits):
        register = (int(b) << 6) | state
        out[:, i] = [PARITY[g & register] for g in CONV]
        state = register >> 1
    return out


def conv_decode(soft, size):
    """Rate-matched soft bits (positive = 0) -> `size` bits. Tail-biting: three times round, middle kept."""
    coded = np.zeros(3 * size)
    np.add.at(coded, np.resize(conv_order(size), len(soft)), soft)
    branch = CONV_SIGNS @ np.tile(coded.reshape(3, size), 3)
    states = np.arange(64)
    register = np.stack([states << 1, (states << 1) | 1])
    previous = register & 63
    metric = np.zeros(64)
    back = np.zeros((3 * size, 64), np.uint8)
    for i in range(3 * size):
        choice = metric[previous] + branch[register, i]
        back[i] = choice[1] > choice[0]
        metric = choice.max(0)
        metric -= metric.max()
    state = int(np.argmax(metric))
    bits = np.zeros(3 * size, np.uint8)
    for i in range(3 * size - 1, -1, -1):
        bits[i] = state >> 5
        state = previous[back[i, state], state]
    return bits[size:2 * size]


@lru_cache(None)
def source_table(file, name):
    """A constant table from this repository's PHY sources, so that there is one copy of it."""
    text = (Path(__file__).resolve().parents[2] / "components/lte_phy" / file).read_text(encoding="utf-8")
    body = re.search(name + r"\s*(?:\[[^\]]*\]\s*)+=\s*\{(.*?)\};", text, re.S).group(1)
    return tuple(int(v) for v in re.findall(r"\d+", re.sub(r"/\*.*?\*/|//[^\n]*", "", body, flags=re.S)))


def transport_size(mcs, columns):
    return source_table("tbs_tables.h", "tbs_table")[110 * mcs + columns - 1]


@lru_cache(None)
def turbo_interleaver(size):
    index = source_table("cbsegm.c", "tc_cb_sizes").index(size)
    f1 = source_table("tc_interl_lte.c", "f1_list")[index]
    f2 = source_table("tc_interl_lte.c", "f2_list")[index]
    i = np.arange(size)
    return (f1 * i + f2 * i * i) % size


@lru_cache(None)
def turbo_order(size, rv):
    """Bits read from the circular buffer for a redundancy version: index in the 3 x (size + 4) coded bits."""
    length = size + 4
    rows = -(-length // 32)
    padded = 32 * rows
    y = np.arange(padded) - (padded - length)
    first = y.reshape(rows, 32)[:, TURBO_COLUMNS].T.ravel()
    k = np.arange(padded)
    second = y[(np.array(TURBO_COLUMNS)[k // rows] + 32 * (k % rows) + 1) % padded]
    buffer = np.empty(3 * padded, int)
    buffer[:padded] = first
    buffer[padded::2] = np.where(first < 0, -1, first + length)
    buffer[padded + 1::2] = np.where(second < 0, -1, second + 2 * length)
    start = rows * (2 * -(-len(buffer) // (8 * rows)) * rv + 2)
    order = np.roll(buffer, -start)
    return order[order >= 0]


# Constituent code: NEXT and CHECK for [state][input bit], FROM for the two ways into a state.
NEXT = np.zeros((8, 2), int)
CHECK = np.zeros((8, 2), int)
for _state in range(8):
    for _bit in (0, 1):
        _r1, _r2, _r3 = _state >> 2, (_state >> 1) & 1, _state & 1
        _a = _bit ^ _r2 ^ _r3
        NEXT[_state, _bit] = (_a << 2) | (_state >> 1)
        CHECK[_state, _bit] = _a ^ _r1 ^ _r3
FROM = np.array([[(s, b) for s in range(8) for b in (0, 1) if NEXT[s, b] == t] for t in range(8)])


def tail_bits(state):
    """Input and check bit that bring the constituent encoder one step nearer to state 0."""
    return ((state >> 1) & 1) ^ (state & 1), (state >> 2) ^ (state & 1)


def constituent(systematic, check, tail):
    """Max-log a posteriori values. `tail`: three (systematic, check) pairs. Positive = 0."""
    size = len(systematic)
    gamma = (systematic[:, None, None] * np.array([1.0, -1.0]) + check[:, None, None] * signs(CHECK)) / 2
    beta = np.full(8, -1e9)
    beta[0] = 0
    for s, c in tail[::-1]:
        bits = [tail_bits(state) for state in range(8)]
        beta = np.array([beta[state >> 1] + (s * (1 - 2 * u) + c * (1 - 2 * p)) / 2 for state, (u, p) in enumerate(bits)])
    betas = np.empty((size + 1, 8))
    betas[size] = beta
    for i in range(size - 1, -1, -1):
        beta = (gamma[i] + betas[i + 1][NEXT]).max(1)
        betas[i] = beta - beta.max()
    alpha = np.full(8, -1e9)
    alpha[0] = 0
    out = np.empty(size)
    for i in range(size):
        step = alpha[:, None] + gamma[i]
        total = step + betas[i + 1][NEXT]
        out[i] = total[:, 0].max() - total[:, 1].max()
        alpha = step[FROM[:, :, 0], FROM[:, :, 1]].max(1)
        alpha -= alpha.max()
    return out


def turbo_decode(coded, size, iterations=8):
    """3 x (size + 4) soft bits -> transport block bits without the CRC, or None if the CRC is wrong."""
    order = turbo_interleaver(size)
    coded = coded * 4 / (np.mean(np.abs(coded[coded != 0])) + 1e-9)
    systematic, check1, check2 = coded[:, :size]
    t = coded[:, size:].T.ravel()   # the twelve tail bits in transmitted order
    tail1, tail2 = t[:6].reshape(3, 2), t[6:].reshape(3, 2)
    prior = np.zeros(size)
    for _ in range(iterations):
        extrinsic = 0.75 * (constituent(systematic + prior, check1, tail1) - systematic - prior)
        given = (systematic + extrinsic)[order]
        posterior = constituent(given, check2, tail2)
        prior = np.empty(size)
        prior[order] = 0.75 * (posterior - given)
        bits = np.empty(size, np.uint8)
        bits[order] = posterior < 0
        if bits.any() and crc24a(bits[:-24]) == number(bits[-24:]):
            return bits[:-24]
    return None


# ------------------------------------------------------------------ reference signals and positions

@lru_cache(None)
def pss(nid2):
    u, n = (25, 29, 34)[nid2], np.arange(62)
    return np.exp(-1j * np.pi * u * np.where(n < 31, n * (n + 1), (n + 1) * (n + 2)) / 63)


@lru_cache(None)
def sss(pci, sf5):
    nid1, nid2 = divmod(pci, 3)
    q = nid1 // 30
    q = (nid1 + q * (q + 1) // 2) // 30
    m = nid1 + q * (q + 1) // 2
    m0 = m % 31
    m1 = (m0 + m // 31 + 1) % 31

    def sequence(*taps):
        x = [0, 0, 0, 0, 1]
        for i in range(26):
            x.append(sum(x[i + t] for t in taps) % 2)
        return signs(x)

    s, c, z, n = sequence(2, 0), sequence(3, 0), sequence(4, 2, 1, 0), np.arange(31)
    s0, s1 = s[(n + m0) % 31], s[(n + m1) % 31]
    c0, c1 = c[(n + nid2) % 31], c[(n + nid2 + 3) % 31]
    z0, z1 = z[(n + m0 % 8) % 31], z[(n + m1 % 8) % 31]
    out = np.empty(62)
    out[::2] = (s1 if sf5 else s0) * c0
    out[1::2] = s0 * c1 * z1 if sf5 else s1 * c1 * z0
    return out


@lru_cache(None)
def all_sss(nid2):
    return np.array([sss(3 * nid1 + nid2, sf5) for nid1 in range(168) for sf5 in (0, 1)])


@lru_cache(8192)
def crs(pci, slot, symbol, port, rb):
    """Cell reference signal: (indices 0..12*rb-1, values)."""
    if port < 2:
        v = 3 if (symbol == 4) != (port == 1) else 0
    else:
        v = 3 * ((slot + port) % 2)
    c = gold(2 ** 10 * (7 * (slot + 1) + symbol + 1) * (2 * pci + 1) + 2 * pci + 1, 440)
    values = qpsk(c)[110 - rb:110 + rb]
    return 6 * np.arange(2 * rb) + (v + pci) % 6, values


def crs_symbols(port):
    return (0, 4) if port < 2 else (1,)


def subcarriers(rb):
    """Offset from DC, in subcarriers, of the indices 0..12*rb-1."""
    i = np.arange(12 * rb) - 6 * rb
    return np.where(i < 0, i, i + 1)


def covariance(k1, t1, k2, t2):
    """Assumed channel: delays spread evenly over -1..3 us, steady over about 2 ms."""
    dk = (np.asarray(k1)[:, None] - np.asarray(k2)[None]) * 15e3
    dt = np.asarray(t1)[:, None] - np.asarray(t2)[None]
    return np.sinc(dk * 4e-6) * np.exp(-2j * np.pi * dk * 1e-6 - (dt / 2e-3) ** 2)


def pbch_elements(pci):
    """(symbol of slot 1, position in CENTRE), leaving out the reference signals of four ports."""
    return [(l, i) for l in range(4) for i in range(72) if l > 1 or i % 3 != pci % 3]


def diversity_pairs(ports):
    return {2: [(0, 1)], 4: [(0, 2), (1, 3)]}[ports]


def undo_diversity(received, channel, weight):
    """Transmit diversity (36.211 6.3.4.3): received elements and channel [port, element] -> soft bits."""
    ports, count = channel.shape
    if ports == 1:
        x = np.conj(channel[0]) * received * weight
    else:
        x = np.zeros(count, complex)
        pairs = diversity_pairs(ports)
        for j, (a, b) in enumerate(pairs):
            e = np.arange(2 * j, count - 1, 2 * len(pairs))
            w = np.minimum(weight[e], weight[e + 1])
            h0, h1 = (channel[a][e] + channel[a][e + 1]) / 2, (channel[b][e] + channel[b][e + 1]) / 2
            x[e] = (np.conj(h0) * received[e] + h1 * np.conj(received[e + 1])) * w
            x[e + 1] = (np.conj(h0) * received[e + 1] - h1 * np.conj(received[e])) * w
    return np.stack([x.real, x.imag], 1).ravel()


# ------------------------------------------------------------------ the narrow signal: cell and MIB

def unpack(data):
    """ESP-SDR CAP words -> complex samples (same convention as cs_decimate)."""
    w = np.frombuffer(data, "<u4").astype(np.int64)
    if len(w) < USED:
        raise ValueError(f"need {USED} samples, got {len(w)}")

    def signed(v):
        return ((v & 1023) ^ 512) - 512
    return signed(w >> 10) + 1j * signed(w)


def resample(x, count):
    """The first USED samples as `count` samples: 1965 is 1.92 MS/s, 31440 is 30.72 MS/s."""
    spectrum = np.fft.fft(x[:USED] - x[:USED].mean())
    out = np.zeros(count, complex)
    half = min(count, USED) // 2
    out[:half], out[-half:] = spectrum[:half], spectrum[-half:]
    return np.fft.ifft(out) * count / USED


def rotate(x, hz, rate):
    return x * np.exp(-2j * np.pi * hz * np.arange(len(x)) / rate)


def narrow(raw, shift=0.0, cfo=0.0):
    """The centre of the cell at 1.92 MS/s. The shift comes first: it can be larger than this band."""
    raw = raw[:USED] - raw[:USED].mean()
    return resample(rotate(raw, shift + cfo, CAPTURE_RATE), 1965)


def symbol_start(start, symbol):
    """Useful part of symbol 0..13 of the subframe that begins at `start`."""
    return start + symbol // 7 * SLOT + 10 + symbol % 7 * SYMBOL


def spectrum(x, start, early=3):
    """FFT of one symbol, taken a little early (inside the CP); None if not whole."""
    s = int(round(start)) - early
    if s < 0 or s + N > len(x):
        return None
    return np.fft.fft(x[s:s + N]) / np.sqrt(N) * np.exp(2j * np.pi * np.fft.fftfreq(N) * early)


def in_time(values):
    f = np.zeros(N, complex)
    f[SYNC % N] = values
    return np.fft.ifft(f) * np.sqrt(N)


def find_cell(raw, shift=0.0):
    """Strongest PSS and its SSS. Returns None or dict(cell, pss, sss, second, sf5, place): place = PSS start."""
    x = narrow(raw, shift)
    energy = np.convolve(np.abs(x) ** 2, np.ones(N), "valid") + 1e-9
    n = np.arange(N)
    peaks = []
    for nid2 in range(3):
        reference = in_time(pss(nid2))
        for f in np.arange(-50e3, 50e3 + 1, 5e3):
            r = reference * np.exp(2j * np.pi * f * n / RATE)
            match = np.abs(np.correlate(x, r, "valid")) ** 2 / (energy * 62)
            p = int(np.argmax(match))
            peaks.append((float(match[p]), nid2, p, float(f)))
    # A faded PSS can look like another root at another frequency, so the SSS decides between the best few.
    best = None
    for strength, nid2, place, f in sorted(peaks, reverse=True)[:12]:
        part = x[place:place + N] * np.conj(in_time(pss(nid2))) * np.exp(-2j * np.pi * f * n / RATE)
        f += np.angle(part[N // 2:].sum() * np.conj(part[:N // 2].sum())) / (np.pi * N) * RATE
        y = rotate(x, f, RATE)
        seen = spectrum(y, place)
        if seen is None:
            continue
        channel = np.convolve(np.pad(seen[SYNC % N] * np.conj(pss(nid2)), 3, "edge"), np.ones(7) / 7, "valid")
        ranked = []
        for layout, back in (("FDD", SYMBOL), ("TDD", 2 * SYMBOL + N + 10)):
            s = spectrum(y, place - back)
            if s is None:
                continue
            s = s[SYNC % N] * np.conj(channel)
            scores = np.abs(all_sss(nid2) @ s) / (np.linalg.norm(s) * np.sqrt(62) + 1e-9)
            ranked += [(score, 3 * (i // 2) + nid2, i % 2, layout) for i, score in enumerate(scores)]
        if ranked:
            ranked.sort(reverse=True)
            if best is None or ranked[0][0] > best[0][0][0]:
                best = ranked[:2], strength, place, f, y
    if best is None:
        return None
    ranked, strength, place, f, y = best
    score, pci, sf5, layout = ranked[0]
    # refine the frequency from the cyclic prefixes around the PSS
    start = place - Cell(pci, layout, 0).pss_place
    prefix = 0
    for symbol in range(14):
        s = symbol_start(start, symbol)
        if s >= 7 and s + N <= len(y):
            prefix += np.vdot(y[s - 7:s], y[s - 7 + N:s + N])
    f += np.angle(prefix) / (2 * np.pi * N) * RATE
    # The best SSS can come from a trial frequency next to the right one, and a busy cell sends data beside the PSS:
    # measure the PSS again at the refined frequency, on its own subcarriers only.
    y = rotate(x, f, RATE)
    for p in range(place - 3, place + 4):
        seen = spectrum(y, p) if p >= 0 else None
        if seen is not None:
            seen = seen[SYNC % N]
            strength = max(strength, float(np.abs(np.vdot(pss(pci % 3), seen)) ** 2 / (62 * np.sum(np.abs(seen) ** 2) + 1e-9)))
    return dict(cell=Cell(pci, layout, float(f), shift), pss=strength ** 0.5, sss=float(score),
                second=float(ranked[1][0]), sf5=sf5, place=place)


def recognise(x, cell, subframe, start):
    """(match 0..1, delay in samples) of the cell's reference signals if this were that subframe."""
    total = energy = 0
    for symbol in (0, 4, 7, 11):
        seen = spectrum(x, symbol_start(start, symbol))
        if seen is None:
            continue
        for port in range(min(cell.ports or 1, 2)):
            i, values = crs(cell.pci, 2 * subframe + symbol // 7, symbol % 7, port, 6)
            h = seen[CENTRE[i] % N] * np.conj(values)
            total += np.vdot(h[:5], h[1:6]) + np.vdot(h[6:11], h[7:])
            energy += np.sum(np.abs(h) ** 2) * 10 / 12
    return abs(total) / (energy + 1e-9), -np.angle(total) / (2 * np.pi * 6) * N


def narrow_channel(x, cell, start, port, elements):
    """Channel of a port at the PBCH elements, and the noise power."""
    ks, ts, values = [], [], []
    for slot in (0, 1):
        for symbol in crs_symbols(port):
            seen = spectrum(x, symbol_start(start, 7 * slot + symbol))
            if seen is None:
                continue
            i, reference = crs(cell.pci, slot, symbol, port, 6)
            ks.append(CENTRE[i])
            ts.append(np.full(12, symbol_start(0, 7 * slot + symbol) / RATE))
            values.append(seen[CENTRE[i] % N] * np.conj(reference))
    if not ks:
        return None
    k, t, v = map(np.concatenate, (ks, ts, values))
    power, r, best = np.mean(np.abs(v) ** 2) + 1e-12, covariance(k, t, k, t), None
    for snr in 10 ** (np.arange(-10, 31, 5) / 10):    # the likeliest of a few signal to noise ratios
        signal, noise = power * snr / (1 + snr), power / (1 + snr)
        matrix = signal * r + noise * np.eye(len(k))
        solved = np.linalg.solve(matrix, v)
        likelihood = -np.linalg.slogdet(matrix)[1] - np.real(np.vdot(v, solved))
        if best is None or likelihood > best[0]:
            best = (likelihood, signal, noise, solved)
    _, signal, noise, solved = best
    where = [CENTRE[i] for _, i in elements], [symbol_start(0, 7 + l) / RATE for l, _ in elements]
    return signal * covariance(*where, k, t) @ solved, noise


def decode_mib(x, cell, start):
    """MIB of the subframe 0 that begins at `start` in the narrow signal: list of dicts (normally one or none)."""
    elements = pbch_elements(cell.pci)
    seen = [spectrum(x, symbol_start(start, 7 + l)) for l in range(4)]
    if any(s is None for s in seen):
        return []
    received = np.array([seen[l][CENTRE[i] % N] for l, i in elements])
    scrambling = signs(gold(cell.pci, 1920)).reshape(4, 480)
    found = []
    for ports in (1, 2, 4):
        estimates = [narrow_channel(x, cell, start, port, elements) for port in range(ports)]
        if any(e is None for e in estimates):
            continue
        soft = undo_diversity(received, np.array([e[0] for e in estimates]), np.ones(240) / np.mean([e[1] for e in estimates]))
        for quarter in range(4):
            bits = conv_decode(soft * scrambling[quarter], 40)
            if not bits[:24].any() or crc16(bits[:24]) ^ CRC_MASK[ports] != number(bits[24:]) or number(bits[:3]) > 5:
                continue
            found.append(dict(ports=ports, rb=BANDWIDTHS[number(bits[:3])], phich=("normal", "extended")[bits[3]],
                              ng=(1 / 6, 0.5, 1.0, 2.0)[number(bits[4:6])], sfn=4 * number(bits[6:14]) + quarter))
    return found


# ------------------------------------------------------------------ the whole subframe: PDCCH and PDSCH

@lru_cache(16)
def pilot_model(pci, rb, port, first, last):
    """Pilot positions inside first..last and the eigenvectors of their covariance. The same for every burst."""
    offsets = subcarriers(rb)
    ks, ts, symbols, indices = [], [], [], []
    for slot in (0, 1):
        for symbol in crs_symbols(port):
            i = crs(pci, slot, symbol, port, rb)[0]      # positions repeat from slot pair to slot pair
            i = i[(offsets[i] >= first) & (offsets[i] <= last)]
            ks.append(offsets[i])
            ts.append(np.full(len(i), symbol_start(0, 7 * slot + symbol) / RATE))
            symbols.append(np.full(len(i), 7 * slot + symbol))
            indices.append(i)
    k, t = np.concatenate(ks), np.concatenate(ts)
    values, vectors = np.linalg.eigh(covariance(k, t, k, t))
    inside = np.flatnonzero((offsets >= first) & (offsets <= last))
    across = covariance(offsets[inside], np.zeros(len(inside)), k, np.zeros(len(k)))
    return k, t, np.concatenate(symbols), np.concatenate(indices), np.maximum(values, 0), vectors, inside, across


class Subframe:
    """Received resource grid [symbol, index] of one subframe with its channel [port, symbol, index]."""

    def __init__(self, raw, cell, number_, start):
        self.cell, self.number = cell, number_
        wide = rotate(resample(raw, 31440), cell.shift + cell.cfo, 30.72e6)     # after resampling: nothing wraps
        offsets = subcarriers(cell.rb)
        limit = SEEN_HZ / 15e3
        first = max(offsets[0], int(np.ceil(-limit - cell.shift / 15e3)))
        last = min(offsets[-1], int(np.floor(limit - cell.shift / 15e3)))
        self.seen = (offsets >= first) & (offsets <= last)
        early = 48
        wide = np.r_[np.zeros(4096), wide, np.zeros(4096)]
        turn = np.exp(2j * np.pi * offsets * early / 2048) * self.seen / np.sqrt(2048)
        self.grid = np.empty((14, len(offsets)), complex)
        for symbol in range(14):
            s = 4096 + int(round(16 * start)) + symbol // 7 * 15360 + 160 + symbol % 7 * 2192 - early
            self.grid[symbol] = np.fft.fft(wide[s:s + 2048])[offsets % 2048] * turn
        self.channel = np.zeros((cell.ports, 14, len(offsets)), complex)
        errors = np.concatenate([self._estimate(port, first, last) for port in range(cell.ports)], 1)
        # Noise and interference across the band. The outer part also holds what folds over at 8 MHz.
        edges = np.linspace(first, last + 1, 17)
        level = [errors[1][(errors[0] >= a) & (errors[0] < b)].mean() for a, b in zip(edges[:-1], edges[1:])]
        self.weight = self.seen / np.interp(offsets, (edges[:-1] + edges[1:]) / 2, level)
        self.snr = 10 * np.log10((np.abs(self.channel) ** 2).sum(0).mean(0) @ self.weight / self.seen.sum() + 1e-9)

    def _estimate(self, port, first, last):
        cell = self.cell
        k, t, symbols, indices, values, vectors, inside, across = pilot_model(cell.pci, cell.rb, port, first, last)
        reference = np.empty(len(k), complex)
        for slot in (0, 1):
            for symbol in crs_symbols(port):
                i, r = crs(cell.pci, 2 * self.number + slot, symbol, port, cell.rb)
                here = symbols == 7 * slot + symbol
                reference[here] = r[np.isin(i, indices[here])]
        v = self.grid[symbols, indices] * np.conj(reference)
        a, best = vectors.conj().T @ v, None
        for snr in 10 ** (np.arange(-10, 31, 2.5) / 10):
            d = values * snr + 1
            noise = np.mean(np.abs(a) ** 2 / d) + 1e-12
            likelihood = -len(k) * np.log(noise) - np.log(d).sum()
            if best is None or likelihood > best[0]:
                best = (likelihood, snr)
        snr = best[1]
        solved = vectors @ (a * snr / (values * snr + 1))
        for symbol in range(14):
            fade = np.exp(-((symbol_start(0, symbol) / RATE - t) / 2e-3) ** 2)
            self.channel[port, symbol, inside] = across @ (fade * solved)
        # leave-one-out errors, so that fitting the noise does not hide it
        gain = values * snr / (values * snr + 1)
        own = np.abs(vectors) ** 2 @ gain
        return np.stack([k, np.abs(v - vectors @ (gain * a)) ** 2 / np.maximum(1 - own, 0.05)])

    def soft(self, elements):
        symbol, index = np.array(elements).T
        return undo_diversity(self.grid[symbol, index], self.channel[:, symbol, index], self.weight[index])


def element_group(cell, symbol, first, width):
    """The four data elements of a resource element group."""
    return [(symbol, i) for i in range(first, first + width) if width == 4 or i % 3 != cell.pci % 3]


def pcfich_groups(cell):
    return [(6 * (cell.pci % (2 * cell.rb)) + 6 * (q * cell.rb // 2)) % (12 * cell.rb) for q in range(4)]


def pcfich_elements(cell):
    return [e for first in pcfich_groups(cell) for e in element_group(cell, 0, first, 6)]


def pcfich_scrambling(cell, subframe):
    return gold((subframe + 1) * (2 * cell.pci + 1) * 512 + cell.pci, 32)


CFI_CODE = [np.resize(w, 32) for w in ((0, 1, 1), (1, 0, 1), (1, 1, 0))]


def pdcch_elements(cell, cfi, phich_factor):
    """Elements in the order of the PDCCH bits: groups of four, interleaver and cell shift undone."""
    taken = set(pcfich_groups(cell))
    free = [i for i in range(0, 12 * cell.rb, 6) if i not in taken]
    for group in range(phich_factor * int(np.ceil(cell.ng * cell.rb / 8))):
        for i in range(3):
            taken.add(free[(cell.pci + group + i * len(free) // 3) % len(free)])
    groups = []
    for first in range(12 * cell.rb):
        for symbol in range(cfi):
            width = 6 if symbol == 0 or (symbol == 1 and cell.ports == 4) else 4
            if first % width == 0 and not (symbol == 0 and first in taken):
                groups.append(element_group(cell, symbol, first, width))
    order = block_interleaver(len(groups))
    out = [None] * len(groups)
    for i, group in enumerate(groups):
        out[order[(i + cell.pci) % len(groups)]] = group
    return [e for group in out for e in group]


def riv_bits(rb):
    return int(np.ceil(np.log2(rb * (rb + 1) / 2)))


def format_1a_size(cell):
    size = 2 + riv_bits(cell.rb) + 13 + (3 if cell.layout == "TDD" else 0)
    return size + (size in (12, 14, 16, 20, 24, 26, 32, 40, 44, 56))


def common_grants(soft, cell):
    """Format 1A grants for system information in the common search space: [(bits, aggregation level)]."""
    size, out = format_1a_size(cell), []
    for level in (4, 8):
        for first in range(0, 16, level):
            part = soft[72 * first:72 * (first + level)]
            if len(part) < 72 * level:
                continue
            bits = conv_decode(part, size + 16)
            if bits[:size].any() and crc16(bits[:size]) ^ SI_RNTI == number(bits[size:]):
                out.append((bits[:size], level))
    return out


def read_grant(bits, cell):
    """Format 1A fields for the SI-RNTI (36.212 5.3.3.1.3, 36.213 7.1.6 and 7.1.7), or None if invalid."""
    width = riv_bits(cell.rb)
    whole, first = divmod(number(bits[2:2 + width]), cell.rb)
    length = whole + 1
    if first + length > cell.rb:
        first, length = cell.rb - 1 - first, cell.rb - whole + 1
    at = 2 + width
    mcs = number(bits[at:at + 5])
    at += 5 + (4 if cell.layout == "TDD" else 3) + 1
    if first < 0 or not 0 < length <= cell.rb - first or mcs > 26:
        return None
    return dict(first=first, blocks=length, distributed=bool(bits[1]), rv=number(bits[at:at + 2]),
                size=transport_size(mcs, 3 if bits[at + 3] else 2))


def pdsch_elements(cell, subframe, cfi, first, blocks):
    centre = range(6 * cell.rb - 36, 6 * cell.rb + 36)
    if cell.layout == "FDD":
        sync = (5, 6) if subframe in (0, 5) else ()
    else:
        sync = (13,) if subframe in (0, 5) else (2,) if subframe in (1, 6) else ()
    busy = set(sync) | ({7, 8, 9, 10} if subframe == 0 else set())
    out = []
    for symbol in range(cfi, 14):
        in_slot = symbol % 7
        for i in range(12 * first, 12 * (first + blocks)):
            if symbol in busy and i in centre:
                continue
            if cell.ports == 1:
                pilot = in_slot in (0, 4) and i % 6 == ((3 if in_slot == 4 else 0) + cell.pci) % 6
            else:
                pilot = (in_slot in (0, 4) or (in_slot == 1 and cell.ports == 4)) and i % 3 == cell.pci % 3
            if not pilot:
                out.append((symbol, i))
    return out


def pdsch_scrambling(cell, subframe, count):
    return gold(SI_RNTI * 2 ** 14 + subframe * 512 + cell.pci, count)


def decode_subframe(raw, cell, subframe, start):
    """System information in one subframe: dict(cfi, snr, grants, blocks). blocks: transport blocks as bytes."""
    grid = Subframe(raw, cell, subframe, start)
    soft = grid.soft(pcfich_elements(cell)) * signs(pcfich_scrambling(cell, subframe))
    cfi = 1 + int(np.argmax([soft @ signs(code) for code in CFI_CODE]))
    out = dict(cfi=cfi, snr=float(grid.snr), grants=[], blocks=[])
    # TDD: the number of PHICH groups depends on the uplink-downlink configuration, which SIB1 brings
    for factor in (0, 1, 2) if cell.layout == "TDD" else (1,):
        soft = grid.soft(pdcch_elements(cell, cfi, factor))
        soft = soft * signs(gold(subframe * 512 + cell.pci, len(soft)))
        found = common_grants(soft, cell)
        if found:
            break
    # a grant sent on eight control channel elements also decodes from its first four
    for bits in dict.fromkeys(bits.tobytes() for bits, _ in found):
        grant = read_grant(np.frombuffer(bits, np.uint8), cell)
        if grant is None:
            continue
        out["grants"].append(grant)
        if grant["distributed"]:
            continue
        elements = pdsch_elements(cell, subframe, cfi, grant["first"], grant["blocks"])
        grant["unseen"] = float(np.mean([not grid.seen[i] for _, i in elements]))
        if grant["unseen"] == 1:
            continue
        soft = grid.soft(elements)
        soft = soft * signs(pdsch_scrambling(cell, subframe, len(soft)))
        coded = np.zeros(3 * (grant["size"] + 28))
        np.add.at(coded, np.resize(turbo_order(grant["size"] + 24, grant["rv"]), len(soft)), soft)
        bits = turbo_decode(coded.reshape(3, -1), grant["size"] + 24)
        if bits is not None:
            out["blocks"].append(np.packbits(bits).tobytes())
    return out


# ------------------------------------------------------------------ SIB1

def parse_sib1(block):
    """The fields of a SIB1 (36.331, unaligned PER), or None if the block is something else."""
    bits, at = np.unpackbits(np.frombuffer(block, np.uint8)), 0

    def take(count):
        nonlocal at
        at += count
        return number(bits[at - count:at])

    if take(1) or not take(1):
        return None
    p_max, tdd, _ = take(1), take(1), take(1)
    csg, plmns, mcc = take(1), [], ""
    for _ in range(take(3) + 1):
        if take(1):
            mcc = "".join(str(take(4)) for _ in range(3))
        plmns.append(mcc + "-" + "".join(str(take(4)) for _ in range(take(1) + 2)))
        take(1)
    out = dict(plmns=plmns, tac=take(16), cell_id=take(28), barred=take(1) == 0)
    take(2 + 27 * csg)
    offset = take(1)
    out["min_rsrp_dbm"] = 2 * (take(6) - 70)
    take(3 * offset + 6 * p_max)
    out["band"], out["messages"] = take(6) + 1, []
    for i in range(take(5) + 1):
        period = 8 << take(3)
        sibs = [f"{'extended ' if take(1) else ''}SIB{take(4) + 3}" for _ in range(take(5))]
        out["messages"].append((period, (["SIB2"] if i == 0 else []) + sibs))
    out["tdd"] = (take(3), take(4)) if tdd else None
    out["window_ms"] = (1, 2, 5, 10, 15, 20, 40)[min(take(3), 6)]
    return out


def with_mib(cell, mib):
    return replace(cell, ports=mib["ports"], rb=mib["rb"], ng=mib["ng"])
