# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic test of the search in cell_table.py: cells anywhere in a burst, bursts of noise, and the bookkeeping."""
from concurrent.futures import ProcessPoolExecutor
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import cell_table as table
import lte_decode as lte
import tuning_range
from check_decode import make_burst, make_grid

SHIFTS = np.arange(-70, 71) * 1e5


def with_cell(seed):
    """(found at the right place, found anything else)"""
    rng = np.random.default_rng(seed)
    layout = ("FDD", "TDD")[seed % 2]
    pci, shift, error = int(rng.integers(504)), float(rng.choice(SHIFTS)), float(rng.uniform(-22e3, 22e3))
    cell = lte.Cell(pci, layout, error, shift, int(rng.choice([1, 2, 4])), int(rng.choice([25, 50, 75, 100])), 1.0)
    mib = np.r_[rng.integers(0, 2, 24)].astype(np.uint8)
    grids = [make_grid(cell, 9, rng), make_grid(cell, 0, rng, mib, 0), make_grid(cell, 1, rng), make_grid(cell, 2, rng)]
    seen = table.look_everywhere((make_burst(cell, grids, rng, 10, 12 if layout == "FDD" else -280), SHIFTS))
    right = [s for s in seen if s[1:3] == (pci, layout) and abs(s[0] - shift - error) < 1500]
    return bool(right), len(seen) > len(right)


def with_noise(seed):
    rng = np.random.default_rng(seed)
    x = np.clip(rng.normal(0, 60, (2, 16380)), -511, 511).round().astype(np.int64) & 1023
    return table.look_everywhere((((x[0] << 10) | x[1]).astype("<u4").tobytes(), SHIFTS))


def check_bookkeeping():
    for ranges in ([(2110, 2170)], [(2570, 2620), (2620, 2690)], [(2350, 2360)], [(2620.5, 2633)], [(2110, 2170), (2110, 2155)]):
        plan = table.tunings_for(ranges)
        centres = [round(tune * 10 + s / 1e5) for tune, shifts in plan for s in shifts]
        wanted = {n for low, high in ranges for n in range(round(low * 10) + 7, round(high * 10) - 6)}
        assert len(centres) == len(set(centres)) and set(centres) == wanted, ranges
        assert all(abs(shifts).max() < 7.5e6 for _, shifts in plan), ranges
    ppm = 2.3
    carriers = [(2117.6, 11), (2144.7, 12), (2630.0, 13)]
    seen = [(mhz * 1e6 * (1 + ppm * 1e-6) + d, pci, "FDD", 0.7) for mhz, pci in carriers for d in (-900, 0, 700)]
    seen += [(2.64e9, 99, "FDD", 0.7)] * 2 + [(2.65e9 + 1e5 * n, 98, "FDD", 0.7) for n in range(3)]     # too few; not one place
    cells = table.group(seen)
    assert sorted(c[1] for c in cells) == [11, 12, 13], cells
    found = table.crystal(cells)
    assert abs(found - ppm) < 0.5 and sorted(table.on_raster(c[0], found) for c in cells) == [m for m, _ in carriers], found
    rows = [(2344.0, 5, "TDD", 9, 0.6, {}), (2360.0, 5, "TDD", 12, 0.6, {}), (2376.0, 6, "TDD", 3, 0.6, {})]
    assert table.without_images(rows) == rows[1:]
    assert [table.image_of(*n) for n in ((8, 9), (0, 9), (9, 1), (2, 0), (3, 9), (0, 0))] == [0, 16, -16, 0, 0, 0]
    assert [table.beside(n) for n in (1846.7, 1850.0, 2132.3)] == [(1842, 1853), (1844, 1856), (2126, 2138)]


def check_tuning_range():
    rng = np.random.default_rng(1)
    t = np.arange(16380) / lte.CAPTURE_RATE
    noise = [rng.normal(0, 60, (2, t.size)).T @ [1, 1j] for _ in range(6)]
    for offset in (-7, -4, 1, 3, 7):
        tone = 8 * np.exp(2j * np.pi * offset * 1e6 * t)
        assert tuning_range.line([x + tone for x in noise], offset) > tuning_range.CLEAR, offset
        assert tuning_range.line([x + 5 * tone * (n < 2) for n, x in enumerate(noise)], offset) < tuning_range.CLEAR, offset     # blips
        assert tuning_range.line([x + tone for x in noise], offset + 0.1) < tuning_range.CLEAR, offset       # beside its place
    assert tuning_range.main_run({1800: False, 1840: True, 1880: True, 1920: False, 1960: True}) == (1840, 1880)
    good = {tune: tune >= 1842 or tune == 1798 for tune in range(1793, 1848) if tune % 40}
    assert tuning_range.edge(good, 1847, -1) == (1842, 1841)
    assert tuning_range.edge({2873: True, 2887: True, 2913: False, 2914: False}, 2873, 1) == (2887, 2913)
    assert tuning_range.edge({2084: True, 2086: False, 2087: True}, 2084, 1) == (2087, None)


def main():
    check_bookkeeping()
    check_tuning_range()
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as pool:
        cells = list(pool.map(with_cell, range(120), chunksize=4))
        noise = list(pool.map(with_noise, range(400), chunksize=10))
    found, wrong = np.sum(cells, 0)
    phantoms = sum(map(len, noise))
    print(f"search: {found} of {len(cells)} cells found, {wrong} bursts with a wrong one; {phantoms} in {len(noise)} bursts of noise")
    if found < 0.85 * len(cells) or wrong or phantoms:
        raise SystemExit(1)
    print("cell_table: ok")


if __name__ == "__main__":
    main()
