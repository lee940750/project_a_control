"""Read the TM control box's assigned external safeguard input over Modbus TCP."""

from ipaddress import IPv4Address
import socket
import struct
import time


class TmSfg:
    def __init__(self, host):
        if not isinstance(host, str):
            raise ValueError("sfg_host must be the TM control box IPv4 address")
        self.host = str(IPv4Address(host))
        self.socket = None
        self.transaction = 0

    def close(self):
        if self.socket is not None:
            self.socket.close()
            self.socket = None

    def read_triggered(self):
        deadline = time.monotonic() + 0.3
        try:
            if self.socket is None:
                self.socket = socket.create_connection((self.host, 502), timeout=0.3)
                # The TM table identifies SI 1 as SF3 only when its assignment is 2.
                if self._read(4, 231, 2, deadline) != b"\x00\x02":
                    raise ValueError("SI 1 [SFG] is not assigned to SF3")

            state = self._read(2, 201, 1, deadline)
            if state not in (b"\x00", b"\x01"):
                raise ValueError("SI 1 [SFG] returned an invalid state")
            return state == b"\x01"
        except (OSError, ValueError) as exc:
            self.close()
            raise RuntimeError(f"TM SFG feedback unavailable: {exc}") from exc

    def _set_timeout(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Modbus read timed out")
        self.socket.settimeout(remaining)

    def _recv(self, size, deadline):
        data = bytearray()
        while len(data) < size:
            self._set_timeout(deadline)
            chunk = self.socket.recv(size - len(data))
            if not chunk:
                raise ConnectionError("Modbus connection closed")
            data.extend(chunk)
        self._set_timeout(deadline)
        return data

    def _read(self, function, address, byte_count, deadline):
        self.transaction = (self.transaction + 1) % 65536
        self._set_timeout(deadline)
        self.socket.sendall(
            struct.pack(">HHHBBHH", self.transaction, 0, 6, 1, function, address, 1)
        )
        header = struct.unpack(">HHHB", self._recv(7, deadline))
        if header != (self.transaction, 0, byte_count + 3, 1):
            raise ValueError("Unexpected Modbus response header")
        response = self._recv(byte_count + 2, deadline)
        if response[:2] != bytes((function, byte_count)):
            raise ValueError("Unexpected Modbus response data")
        return bytes(response[2:])
