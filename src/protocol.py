"""Length-prefixed JSON TCP messaging protocol for Master-Worker communication."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Optional

HEADER_STRUCT = struct.Struct("!I")
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap


class ProtocolError(Exception):
    """Raised when a socket message is malformed or truncated."""


def send_msg(sock: socket.socket, payload: dict[str, Any]) -> None:
    """Serialize payload as UTF-8 JSON and transmit with a 4-byte length prefix."""
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"Payload exceeds {MAX_PAYLOAD_BYTES} bytes")
    frame = HEADER_STRUCT.pack(len(encoded)) + encoded
    sock.sendall(frame)


def _recv_exact(sock: socket.socket, num_bytes: int) -> Optional[bytes]:
    """Read exactly num_bytes from sock, or return None on clean EOF before first byte."""
    chunks: list[bytes] = []
    remaining = num_bytes
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            if not chunks:
                return None
            raise ProtocolError("Unexpected EOF while reading framed message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_msg(sock: socket.socket, timeout: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Receive one length-prefixed JSON message. Returns None on clean EOF."""
    prev_timeout = sock.gettimeout()
    if timeout is not None:
        sock.settimeout(timeout)
    try:
        header = _recv_exact(sock, HEADER_STRUCT.size)
        if header is None:
            return None
        (length,) = HEADER_STRUCT.unpack(header)
        if length == 0 or length > MAX_PAYLOAD_BYTES:
            raise ProtocolError(f"Invalid frame length: {length}")
        body = _recv_exact(sock, length)
        if body is None:
            raise ProtocolError("Truncated frame body")
        return json.loads(body.decode("utf-8"))
    finally:
        if timeout is not None:
            sock.settimeout(prev_timeout)
