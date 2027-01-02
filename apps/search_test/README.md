# Experimental cell search on ESP32D0WDV3, ESP32C3 and ESP32C6

Two tests share the PSS and SSS detector from [cell_scan](../cell_scan) and a scalar FFT.
The RAM test runs on the chip. For live signals, the chip captures samples and a Linux
computer searches them. With newer ESP-SDR firmware the computer can also
[read the MIB, SIB1 and SI messages](#cell-information). Neither path uses the S3 radio
driver, calibrates the crystal, transmits LTE or attaches to a network. We tested the ESP32D0WDV3 on a Cheap Yellow Display (CYD) board using its
serial port only. Its display and touch controller are unused.

## Synthetic test on the board

Use the ESP-IDF 6.1.1 shell with esptool 5.7.0. From this directory, choose
`esp32` (ESP32D0WDV3, UART), `esp32c3` or `esp32c6` (native USB Serial/JTAG).

```sh
idf.py set-target esp32c6
idf.py build
python run.py /dev/ttyACM0
```

The loader resets the board, runs from RAM and resets again. Power cycle the ESP32C6
if it stops responding to flash commands afterward. Allow a few minutes on RISC-V.
Success prints `search_test: 0 errors`. Three noisy FDD bursts cover the three PSS
roots, both frame halves and offsets of −12, 0 and +12 kHz. The fourth contains
only noise. Timings exclude signal synthesis. This is a smaller test than the
S3 scanner's selftest.

## Live receive test

Install [ESP-SDR](https://github.com/ESPARGOS/esp-sdr) burst firmware once.
This replaces the board's flash application. From a separate ESP-SDR checkout
with the same ESP-IDF environment, choose the correct target and port.

```sh
git checkout 3ab3b65
git submodule update --init --recursive
t=esp32c6
idf.py -B build-$t -DIDF_TARGET=$t -DSDKCONFIG=build-$t/sdkconfig \
  -DSDKCONFIG_DEFAULTS=sdkconfig.defaults.$t build
idf.py -B build-$t -p /dev/ttyACM0 flash
```

Back in `apps/search_test`, use the IDF Python environment (pyserial), Make
and a host C compiler. Run the command for the connected board.

```sh
make check
python receive.py /dev/ttyACM0 2120 2140 2160 --bursts 100
python receive.py /dev/ttyACM1 2120 --bursts 100
python receive.py /dev/ttyACM0 2120.3 --bursts 100
python receive.py /dev/ttyUSB0 --slow-uart 2120 --bursts 64
```

On Windows, build in an MSYS2 UCRT64 or MINGW64 shell; ports are named `COM20`.

The client uses ESP-SDR v6's raw `CAP` command with rate code 6 (16 MS/s).
It checks the CRC of each burst before decoding. Native USB uses up to 16,380
samples. The CYD's serial bridge needed 1 Mbaud and 8,192 samples for reliable
transfers. The raw command is implementation-specific to the tested firmware.

Supply center frequencies in MHz. The radio tunes to whole MHz and the search
reaches ±50 kHz around the center. For a center in between, such as 2120.3,
the client tunes to the nearest whole MHz and the host shifts the burst by the
rest before the search. `--tune-offset-mhz 1` tunes 1 MHz further away and
shifts that too. Use it on a known cell to check the shift. Shifts up to
1.3 MHz were tried. Each burst covers at most 1.024 ms, with
gaps during transfer. The host reports the first strong identity per burst
within ±50 kHz and prints candidates repeated at least twice per frequency.
Before each capture the client waits a random 0 to 5 ms (`--jitter-ms`).
The loop time is otherwise steady, and a burst that keeps landing between
the sync signals, which repeat every 5 ms, misses them for a whole run.
The firmware looks for a command once per 1 ms tick, so a capture starts a
fixed time after a tick of the board's clock. PSS and SSS repeat every 5 ms,
so for as long as the board keeps running they land at nearly the same place
in every burst that holds them, moving only with the crystal's error (about
1 µs per second at 1 ppm). When that place is at the start or the end of the
burst nothing is found, with or without the wait: 2 of 6 runs of 40 bursts
on a cell that the other 4 found 7 or 8 times. Opening the port restarts the
board (seen with an ESP32C6 on native USB, from Windows) and its ticks with it,
so the client spreads a run over several openings: `--reopen-every`, 25 bursts
by default, 0 for one opening.

`--gpio PIN=STATE` sets a spare GPIO (`Z`, `0` or `1`) each time the port is
opened, because the restart clears them. A Seeed XIAO ESP32C6 needs
`--gpio 3=0 --gpio 14=1` for its external antenna and `--gpio 3=0 --gpio 14=0`
for the built-in one. With both pins left alone its antenna switch has no
power and one known cell was found about half as often.
An empty result can mean a missed signal. A repeated candidate still needs
broadcast-channel validation, for example with `cell_info.py` below. Keep cell identities out of public reports.

## Cell information

`cell_info.py` decodes the MIB and SIB1 of a cell, and with `--si` the SI messages that
SIB1 lists, all on the computer. It is plain Python with NumPy and pyserial: no compiler needed.
It needs native USB and ESP-SDR burst firmware with the `CAPPHASE` command (`CAPS` lists it).
ESP-SDR has it since `b0c24f9`, newer than the version above: install `1e8715f`, used here, the same way,
or use [ESP-SDR's browser flasher](https://espargos.net/espsdr/app/flash.html). Afterwards `VERSION?` should name
that revision, without `-dirty`. The firmware of `apps/standalone_rx` is older and cannot be used for this.

```sh
make check-decode
python cell_info.py /dev/ttyACM0 2120.3
python cell_info.py /dev/ttyACM0 2120.3 --si --pcap si.pcap
```

A burst of 1.024 ms is hardly longer than a 1 ms subframe, so it has to be aimed.
`CAPPHASE FIXED` sets where it starts within the board's millisecond. The MIB gives the
frame number, and from then on the client asks for each burst in the millisecond where
SIB1 or an SI window is due.

A burst holds 16 MHz, less than a 20 MHz cell. If the client reports that grants lie outside
the captured band, tune away with `--tune-offset-mhz -2` (or 2). `--gpio` works as above.

### Which frequencies to try

SIB5 lists the operator's other LTE frequencies as EARFCN:

| Band | Centre in MHz |
| --- | --- |
| 1 | 2110 + 0.1 × EARFCN |
| 3 | 1805 + 0.1 × (EARFCN − 1200) |
| 4 | 2110 + 0.1 × (EARFCN − 1950) |
| 7 | 2620 + 0.1 × (EARFCN − 2750) |
| 9 | 1844.9 + 0.1 × (EARFCN − 3800) |
| 10 | 2110 + 0.1 × (EARFCN − 4150) |
| 33 | 1900 + 0.1 × (EARFCN − 36000) |
| 38 | 2570 + 0.1 × (EARFCN − 37750) |
| 40 | 2300 + 0.1 × (EARFCN − 38650) |

### How low and how high it goes

ESP-SDR says OK to anything from 100 to 6000 MHz, also where the radio cannot follow. What you receive then comes from
somewhere else. The tools print a warning outside 1842 to 2887 MHz, and `tuning_range.py` measures the range of your
board in about a minute:

```sh
python tuning_range.py /dev/ttyACM0
```

It needs no signal generator. The board's 40 MHz crystal leaks into the receiver at every multiple of 40 MHz: tuned to
1877 MHz, a thin line has to stand at exactly +3 MHz. One ESP32C6 at room temperature:

| ESP-SDR `1e8715f` | Lowest | Highest |
| --- | --- | --- |
| as it is | 1842 MHz | 2887 MHz, and lost by 2913 (nothing can be seen in between) |
| with the lower limit changed | 1798 MHz | the same |

The lower limit is in ESP-SDR, in `rx_lo_plan()` in `main/common/rx_lo.h`. From 1842 to 2209 MHz it runs the oscillator
at 6/5 of the frequency and divides, below 1842 it does not, and the oscillator cannot go that low by itself. To try
lower, change that number before you build ESP-SDR, and measure your board again:

```sh
sed -i 's/mhz >= 1842/mhz >= 1700/' main/common/rx_lo.h
```

ESP-SDR keeps to the range its authors have checked, so below 1842 you are on your own. In band 3 only the upper part can be
received, so ask `cell_table.py` for `1842-1880` instead of `3`. This board read cells at 1846.7 and 1866.5 MHz.

## Table of the cells around you

`cell_table.py` searches whole bands and prints one line per cell. It needs the same firmware as `cell_info.py`:

```sh
python cell_table.py /dev/ttyACM0 1 7 38 40
python cell_table.py /dev/ttyACM0 2620-2690 --no-details
```

It tunes every 14 MHz and looks for every 100 kHz centre in each burst, then reads the MIB and SIB1 of what it heard
in at least three bursts. A band takes about one to two minutes. `heard` is the number of bursts that held the cell:
at most about one in five can, because the sync signals come every 5 ms. `match` goes from 0 to 1. With
`--hide` the table has an x for everything that identifies a cell, so that it can be shared.

Wide open, the receive filter lets in cells 9 to 15 MHz away, and at 16 MS/s these show up 16 MHz from where they are,
so well that SIB1 decodes. The search therefore sets `BANDWIDTH 12`, puts it back afterwards, and
listens to each cell again from 6 MHz below and above: a mirror image is only heard from one side. `cell_info.py` and
`receive.py` do not: if you find a cell with them at an unexpected place, look 16 MHz up and down too.

Not supported: extended cyclic prefix or PHICH duration, 1.4 MHz cells, and system information
scheduled with DCI format 1C or on distributed resource blocks.

`--si` reads what the main list in SIB1 announces, SIB2 to SIB18. Newer ones such as SIB24 (5G neighbours) are
announced in a second list that it does not read yet. Wireshark shows both lists in the SIB1 of the `--pcap` file.

The SI messages are printed in hexadecimal. Wireshark reads the `--pcap` file:

```sh
tshark -r si.pcap -V -o 'uat:user_dlts:"User 0 (DLT=147)","lte-rrc.bcch.dl.sch","0","","0",""'
```

The output identifies cells and so your location. Keep it out of public reports.

`make check-decode` runs synthetic subframes through the decoder and synthetic cells through the search. The synthesiser shares the
resource element positions with the decoder, so a mistake there would only show on a live cell.

Tried with Seeed XIAO ESP32C6 boards and external antennas, on Windows: eight cells of three
operators in bands 1, 3, 7 and 40, FDD and TDD, of 10, 15 and 20 MHz, all with four antenna ports.
Other antenna counts and bandwidths have only been tested on synthetic signals.

## Board report

Tested with NoModem c47d28d, ESP-IDF 6.1.1 and ESP-SDR 3ab3b65.
All three boards reported 4 MB flash and 40 MHz crystals. All passed the
four synthetic cases. The timings are for the three synthetic cells at
160 MHz CPU clock. Live results are from selected runs at 2120 MHz.

| Chip | Search and identify per burst | Live result |
| --- | ---: | --- |
| ESP32C6 v0.2 | 5.54–5.70 s | Same candidate in 3/100 bursts |
| ESP32C3 v0.4 | 10.05–10.32 s | Valid captures, no repeat in 350 bursts |
| ESP32D0WDV3 v3.1 | 0.75–0.78 s | Same candidate as ESP32C6 in 7/64 bursts |

The burst counts describe individual runs under uncontrolled RF conditions.
They do not measure relative receiver sensitivity.
