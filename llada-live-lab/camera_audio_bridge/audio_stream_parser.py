"""Incremental parser for the camera's `astream v1` HTTP record stream.

Layout observed on Phase 8C-7B (little endian, 24-byte header + payload); there is no vendor spec on the host, so
field meanings below were established by observing an owned stream (see a6_4a_microphone_validation.md):

    off size field
      0  u16  magic 0x5AA5
      2  u8   type      1 = DATA (320 B = 40 ms G.711 A-law @ 8 kHz), 2 = CONTROL
      3  u8   flags     bit0 DISCONTINUITY, bit1 RESUME (first record of a new epoch after a pause), bit2 FIRST
      4  u16  epoch     increments on every stream (re)start / resume after playback
      6  u16  length    payload bytes
      8  u32  seq       40 ms frame counter (camera clock / 40 ms); per-epoch continuous, jumps over a pause
     12  u32  mono_ms   camera monotonic clock at capture
     16  u32  pts_us   presentation time, +40000 per frame
     20  u32  aux       opaque vendor value (constant 30 on DATA), not interpreted
    CONTROL payload byte 0: 1 = HELLO (ver, codec, channels, _, rate u16, frame_bytes u16),
                            2 = PAUSED (reason byte 1; 3 = playback),
                            3 = RESUMED (reason, gap_frames u16 @2, paused_ms u32 @4)

TCP/HTTP chunk boundaries are irrelevant: bytes are buffered and records cut by header length.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

MAGIC = 0x5AA5
HEADER = 24
TYPE_DATA, TYPE_CONTROL = 1, 2
FLAG_DISCONTINUITY, FLAG_RESUME, FLAG_FIRST = 1, 2, 4
CTL_HELLO, CTL_PAUSED, CTL_RESUMED = 1, 2, 3
MAX_PAYLOAD = 4096
MAX_BUFFER = 64 * 1024


@dataclass
class Record:
    type: int
    flags: int
    epoch: int
    seq: int
    mono_ms: int
    pts_us: int
    aux: int
    payload: bytes = field(repr=False)

    @property
    def is_data(self) -> bool:
        return self.type == TYPE_DATA

    @property
    def control_kind(self) -> int | None:
        return self.payload[0] if self.type == TYPE_CONTROL and self.payload else None

    def resumed_info(self) -> dict:
        p = self.payload
        if self.control_kind != CTL_RESUMED or len(p) < 8:
            return {}
        return {"gap_frames": struct.unpack_from("<H", p, 2)[0], "paused_ms": struct.unpack_from("<I", p, 4)[0]}


class AStreamParser:
    def __init__(self):
        self._buf = bytearray()
        self.records = 0
        self.resync_bytes = 0
        self.bad_headers = 0

    def feed(self, data: bytes) -> list[Record]:
        self._buf += data
        out: list[Record] = []
        b = self._buf
        while len(b) >= HEADER:
            magic, typ, flags, epoch, length = struct.unpack_from("<HBBHH", b, 0)
            if magic != MAGIC or length > MAX_PAYLOAD:
                self.bad_headers += 1        # lost alignment: skip to the next magic
                nxt = b.find(b"\xa5\x5a", 1)
                skip = len(b) - 1 if nxt < 0 else nxt
                self.resync_bytes += skip
                del b[:skip]
                continue
            if len(b) < HEADER + length:
                break
            seq, mono, pts, aux = struct.unpack_from("<IIII", b, 8)
            out.append(Record(typ, flags, epoch, seq, mono, pts, aux, bytes(b[HEADER:HEADER + length])))
            del b[:HEADER + length]
            self.records += 1
        if len(b) > MAX_BUFFER:              # bounded: a peer that never completes a record cannot grow memory
            self.resync_bytes += len(b)
            b.clear()
        return out
