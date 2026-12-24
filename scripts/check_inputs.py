"""Check RGB, grayscale and alpha preprocessing against two local inference servers."""
import argparse
import struct
import zlib
from compare import compare


def chunk(kind, payload):
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload)))


def png(width, height, color):
    channels = {0: 1, 2: 3, 6: 4}[color]
    data = bytearray()
    for y in range(height):
        data.append(0)
        for x in range(width):
            data.extend(bytes(((x+y) % 256, 3*x % 256, 7*y % 256, 255-x % 256))[:channels])
    head = struct.pack(">2I5B", width, height, 8, color, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
            + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cpp", type=int, default=8080)
    cli.add_argument("--python", type=int, default=8081)
    args = cli.parse_args()
    urls = [f"http://127.0.0.1:{p}/api/inference" for p in (args.cpp, args.python)]
    for w, h, mode in [(127, 91, 0), (301, 207, 2), (89, 133, 6), (224, 224, 2)]:
        result = compare(*urls, png(w, h, mode), count=1, warmup=0)
        for side in ("cpp", "python"):
            assert "phases" in result["stats"][side]
        print(w, h, mode, result["samples"][0]["cpp"]["indices"], result["max_probability_delta"])
