from __future__ import annotations

from typing import Any


def parse_tcp_options(raw: bytes) -> dict[str, str]:
    values: dict[str, str] = {}
    kinds: list[str] = []
    lengths: list[str] = []
    sack_left: list[str] = []
    sack_right: list[str] = []
    offset = 0
    while offset < len(raw):
        kind = raw[offset]
        kinds.append(format(kind, "x"))
        if kind == 0:
            break
        if kind == 1:
            offset += 1
            continue
        if offset + 1 >= len(raw):
            break
        length = raw[offset + 1]
        if length < 2 or offset + length > len(raw):
            break
        option = raw[offset : offset + length]
        body = option[2:]
        lengths.append(format(length, "x"))
        if kind == 2 and length == 4:
            values["tcp.options.mss"] = option.hex()
            values["tcp.options.mss_val"] = format(int.from_bytes(body, "big"), "x")
        elif kind == 3 and length == 3:
            shift = body[0]
            values["tcp.options.wscale"] = option.hex()
            values["tcp.options.wscale.shift"] = format(shift, "x")
            values["tcp.options.wscale.multiplier"] = format(1 << shift, "x")
        elif kind == 4 and length == 2:
            values["tcp.options.sack_perm"] = option.hex()
        elif kind == 5 and length >= 10 and (length - 2) % 8 == 0:
            for block_offset in range(0, len(body), 8):
                sack_left.append(format(int.from_bytes(body[block_offset : block_offset + 4], "big"), "x"))
                sack_right.append(format(int.from_bytes(body[block_offset + 4 : block_offset + 8], "big"), "x"))
        elif kind == 8 and length == 10:
            values["tcp.options.timestamp"] = option.hex()
            values["tcp.options.timestamp.tsval"] = format(int.from_bytes(body[:4], "big"), "x")
            values["tcp.options.timestamp.tsecr"] = format(int.from_bytes(body[4:], "big"), "x")
        offset += length
    if kinds:
        values["tcp.option_kind"] = "|".join(kinds)
    if lengths:
        values["tcp.option_len"] = "|".join(lengths)
    if sack_left:
        values["tcp.options.sack_le"] = "|".join(sack_left)
        values["tcp.options.sack_re"] = "|".join(sack_right)
    return values
