# mic8.py -- Pico side of record8.py (record8.py copies it here and keeps it current)
"""
8-microphone I2S array (INMP441 / ICS-43434) on a Raspberry Pi Pico / Pico 2.
All 8 data lines are sampled on the same SCK edge, so channels are sample-
synchronous.

  Mic     DOUT (SD) to   Pico pin   WAV channel (index)
  Mic 1   GP2            4          1 (0)
  Mic 2   GP3            5          2 (1)
  Mic 3   GP4            6          3 (2)
  Mic 4   GP5            7          4 (3)
  Mic 5   GP6            9          5 (4)
  Mic 6   GP7            10         6 (5)
  Mic 7   GP8            11         7 (6)
  Mic 8   GP9            12         8 (7)

  Shared by every mic:
  SCK (BCLK)   -> GP10       pin 14
  WS  (LRCL)   -> GP11       pin 15
  L/R (SEL)    -> GND
  VDD (3V)     -> 3V3(OUT)   pin 36
  GND          -> GND        pin 38 (or 3, 8, 13, 18, 23, 28, 33)

GP0 (pin 1) is also driven high, for harnesses that power the mics from it.
"""

import gc
import sys

import machine
import rp2
from machine import Pin

NUM_MICS = 8
PIN_DATA_BASE = 2              # Mic 1 = GP2 ... Mic 8 = GP9
PIN_SCK = 10
PIN_WS = 11
PIN_PWR_LEGACY = 0

SAMPLE_RATE = 16000
SCK_PER_FRAME = 64             # 32 bits x 2 slots
SCK_HZ = SAMPLE_RATE * SCK_PER_FRAME
CLK_SM_HZ = SCK_HZ * 4         # the clock program spends 4 SM cycles per SCK period
FS_ACTUAL = machine.freq() * 256 / round(machine.freq() * 256 / CLK_SM_HZ) / (SCK_PER_FRAME * 4)

PIO0_BASE = 0x50200000
PIO_FDEBUG = PIO0_BASE + 0x08
PIO_RXF0 = PIO0_BASE + 0x20
DREQ_PIO0_RX0 = 4

MAGIC = b"\xa5MIC8I2S"
END = b"\xa5DONE"


# SCK on side-set bit 0, WS on bit 1.  WS changes on the falling SCK edge.
# 256 state-machine cycles per frame.
@rp2.asm_pio(sideset_init=(rp2.PIO.OUT_LOW, rp2.PIO.OUT_LOW))
def i2s_clock():
    set(x, 30)                  .side(0b00)[1]   # left slot, WS = 0
    nop()                       .side(0b01)[1]
    label("left")
    nop()                       .side(0b00)[1]
    jmp(x_dec, "left")          .side(0b01)[1]
    set(x, 30)                  .side(0b10)[1]   # right slot, WS = 1
    nop()                       .side(0b11)[1]
    label("right")
    nop()                       .side(0b10)[1]
    jmp(x_dec, "right")         .side(0b11)[1]


# Reads GP2..GP9 together on every SCK rising edge of the left slot.
# `in pins, 8` puts GP(2+m) in bit m; autopush every 32 bits makes byte t of
# each frame's 32 bytes the 8 lines at SCK cycle t.
# (Pin numbers are literals: asm_pio replaces module globals while assembling.)
#
# A left slot is 32 SCK rises: cycle 0 is the I2S 1-bit delay, cycles 1..24
# are the word MSB-first, cycles 25..31 are padding.  The right slot is 32
# more rises with the mic silent.  The slots are walked by counting SCK rises
# (64 per WS period, so the phase can never drift) instead of waiting on WS:
# capture 32 rises, then swallow the next 32.
@rp2.asm_pio(autopush=True, push_thresh=32,
             in_shiftdir=rp2.PIO.SHIFT_RIGHT, fifo_join=rp2.PIO.JOIN_RX)
def i2s_rx8():
    wrap_target()
    set(x, 31)
    label("bit")
    wait(0, gpio, 10)
    wait(1, gpio, 10)
    in_(pins, 8)
    jmp(x_dec, "bit")
    set(x, 31)
    label("skip")
    wait(0, gpio, 10)
    wait(1, gpio, 10)
    jmp(x_dec, "skip")                           # right slot: skipped, not captured
    wrap()


class _PingPong:
    """Two chained DMA channels alternately filling two buffers from SM1."""

    def __init__(self, sm_index, buf_a, buf_b):
        self.buf = (buf_a, buf_b)
        self.n = len(buf_a)
        self.src = PIO_RXF0 + 4 * sm_index
        self.half = 0
        c0 = rp2.DMA()
        c1 = rp2.DMA()
        self.dma = (c0, c1)
        treq = DREQ_PIO0_RX0 + sm_index
        self.ctrl = (
            c0.pack_ctrl(size=2, inc_read=False, inc_write=True,
                         treq_sel=treq, chain_to=c1.channel),
            c1.pack_ctrl(size=2, inc_read=False, inc_write=True,
                         treq_sel=treq, chain_to=c0.channel),
        )

    def _arm(self, i, trigger=False):
        self.dma[i].config(read=self.src, write=self.buf[i],
                           count=self.n, ctrl=self.ctrl[i], trigger=trigger)

    def start(self):
        self._arm(1)
        self._arm(0, trigger=True)

    def wait(self):
        d = self.dma[self.half]
        while d.active():
            pass
        i = self.half
        self._arm(i)
        self.half = i ^ 1
        return self.buf[i]

    def close(self):
        for d in self.dma:
            d.active(0)
            d.close()


def info():
    print(NUM_MICS, PIN_DATA_BASE, PIN_SCK, PIN_WS, SAMPLE_RATE, "%.3f" % FS_ACTUAL)


def stream(seconds=10.0, chunk=1024):
    """Record and push raw frames over USB.

    Wire format: MAGIC, then u32 LE sample_rate, chunk, n_chunks, num_mics,
    data_base_gpio; then n_chunks * chunk frames of 32 bytes each; then END
    and a u32 LE stall flag (non-zero = samples were dropped).
    """
    from array import array
    out = sys.stdout.buffer
    n_chunks = max(1, -(-int(SAMPLE_RATE * seconds) // chunk))   # round up

    gc.collect()
    words = chunk * NUM_MICS                     # 8 words = 32 bytes per frame
    bufs = [array("L", bytes(4 * words)), array("L", bytes(4 * words))]
    gc.collect()

    Pin(PIN_PWR_LEGACY, Pin.OUT, value=1)
    sm_clk = rp2.StateMachine(0, i2s_clock, freq=CLK_SM_HZ,
                              sideset_base=Pin(PIN_SCK))
    sm_rx = rp2.StateMachine(1, i2s_rx8, freq=machine.freq(),
                             in_base=Pin(PIN_DATA_BASE))
    for i in range(NUM_MICS):
        Pin(PIN_DATA_BASE + i, Pin.IN, Pin.PULL_DOWN)
    while sm_rx.rx_fifo():
        sm_rx.get()
    pp = _PingPong(1, bufs[0], bufs[1])
    machine.mem32[PIO_FDEBUG] = 0x0F0F0F0F       # clear sticky flags

    out.write(MAGIC)
    for v in (SAMPLE_RATE, chunk, n_chunks, NUM_MICS, PIN_DATA_BASE):
        out.write(v.to_bytes(4, "little"))
    try:
        pp.start()
        sm_rx.active(1)
        sm_clk.active(1)
        for _ in range(n_chunks):
            out.write(pp.wait())
    finally:
        sm_clk.active(0)
        sm_rx.active(0)
        pp.close()
        for prog in (i2s_clock, i2s_rx8):
            try:
                rp2.PIO(0).remove_program(prog)
            except (ValueError, OSError):
                pass

    stalls = machine.mem32[PIO_FDEBUG] & 0x02    # RXSTALL of SM1
    out.write(END)
    out.write(stalls.to_bytes(4, "little"))
