"""Check a .gz file block by block and report where it breaks."""
import gzip
import sys
import zlib

path = sys.argv[1]
with open(path, "rb") as raw:
    with gzip.GzipFile(fileobj=raw) as gz:
        total = 0
        try:
            while True:
                block = gz.read(1 << 20)
                if not block:
                    print(f"OK: {total / 1e9:.2f} GB decompressed, no error")
                    break
                total += len(block)
        except (zlib.error, OSError, EOFError) as e:
            print(f"BROKEN after {total / 1e9:.2f} GB decompressed; compressed position about {raw.tell():,} bytes; error: {e}")