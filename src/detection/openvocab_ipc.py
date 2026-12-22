"""A tiny message format for talking to the open-vocabulary model process over its stdin/stdout pipes.

Why not ``pickle`` or ``multiprocessing``?  Unpickling executes code, and ``multiprocessing`` on Windows
re-imports the parent's ``__main__`` (which, under ``streamlit run``, is Streamlit itself).  A message
here is plain data::

    [4 bytes: header length][4 bytes: payload length][JSON header][payload]

The header holds the message ``kind``, a few JSON fields and the shape/dtype of each array; the payload
is the arrays' raw bytes one after another.  Only ``uint8`` and ``float32`` arrays of bounded size are
accepted, so a damaged or hostile stream can at worst raise :class:`ProtocolError`.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

import numpy as np

_PREFIX = struct.Struct("<II")
MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 64 << 20
ALLOWED_DTYPES = ("uint8", "float32")


class ProtocolError(Exception):
    """The other side sent something that is not a valid message."""


def send_message(stream: BinaryIO, kind: str, fields: dict[str, Any] | None = None, arrays: list[np.ndarray] | None = None) -> None:
    """Write one message and flush."""
    arrays = [np.ascontiguousarray(a) for a in (arrays or [])]
    for array in arrays:
        if array.dtype.name not in ALLOWED_DTYPES:
            raise ProtocolError(f"unsupported array type {array.dtype.name}")
    header = json.dumps(
        {"kind": kind, "fields": fields or {}, "arrays": [{"shape": list(a.shape), "dtype": a.dtype.name} for a in arrays]},
        separators=(",", ":"),
    ).encode("utf-8")
    payload = b"".join(a.tobytes() for a in arrays)
    stream.write(_PREFIX.pack(len(header), len(payload)) + header + payload)
    stream.flush()


def _read_exactly(stream: BinaryIO, count: int) -> bytes | None:
    """``count`` bytes, or ``None`` if the stream ended before the first byte; a cut-off message is an error."""
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if remaining == count:
                return None
            raise ProtocolError("the stream ended in the middle of a message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(stream: BinaryIO) -> tuple[str, dict[str, Any], list[np.ndarray]] | None:
    """Read one message: ``(kind, fields, arrays)``; ``None`` when the other side closed the stream."""
    prefix = _read_exactly(stream, _PREFIX.size)
    if prefix is None:
        return None
    header_len, payload_len = _PREFIX.unpack(prefix)
    if header_len > MAX_HEADER_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError("message too large")
    header_bytes = _read_exactly(stream, header_len) if header_len else b""
    payload = _read_exactly(stream, payload_len) if payload_len else b""
    if header_bytes is None or payload is None:
        raise ProtocolError("the stream ended in the middle of a message")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
        kind, fields, specs = header["kind"], header["fields"], header["arrays"]
        if not isinstance(kind, str) or not isinstance(fields, dict) or not isinstance(specs, list):
            raise TypeError("bad header")
    except (ValueError, KeyError, TypeError) as exc:
        raise ProtocolError(f"bad message header: {exc}") from exc

    arrays: list[np.ndarray] = []
    offset = 0
    for spec in specs:
        try:
            dtype, shape = str(spec["dtype"]), tuple(int(n) for n in spec["shape"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError("bad array description") from exc
        if dtype not in ALLOWED_DTYPES or any(n < 0 for n in shape):
            raise ProtocolError("unsupported array")
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        if offset + size > len(payload):
            raise ProtocolError("the arrays are longer than the payload")
        arrays.append(np.frombuffer(payload, dtype=dtype, count=size // np.dtype(dtype).itemsize, offset=offset).reshape(shape).copy())
        offset += size
    if offset != len(payload):
        raise ProtocolError("unused bytes after the last array")
    return kind, fields, arrays
