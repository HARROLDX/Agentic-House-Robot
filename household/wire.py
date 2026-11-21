"""Local simulation services. One request and one reply per Unix stream transaction."""
import io
import socket
import struct
import numpy as np

def _read(sock, n):
    parts = bytearray()
    while len(parts) < n:
        chunk = sock.recv(min(262144,n-len(parts)))
        if not chunk:
            raise EOFError("local service disconnected")
        parts.extend(chunk)
    return parts

def receive(sock):
    size, = struct.unpack("!I", _read(sock, 4))
    if size > 64_000_000:
        raise ValueError("oversize simulation packet")
    with np.load(io.BytesIO(_read(sock, size)), allow_pickle=False) as message:
        return dict(message)

def send(sock, **fields):
    buffer = io.BytesIO()
    np.savez(buffer, **fields)
    data = buffer.getvalue()
    sock.sendall(struct.pack("!I", len(data)) + data)

def serve(path):
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(None)
    server.bind(str(path))
    server.listen(1)
    return server

def connect(path):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(120)
    s.connect(str(path))
    return s
