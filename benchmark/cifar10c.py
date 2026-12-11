"""Check the official archive and stream label-free CIFAR-10-C inputs by severity."""

import argparse
import hashlib
import tarfile
from pathlib import Path

import numpy as np

CORRUPTIONS = (
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)
MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"


def checked_header(stream):
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError(f"Unexpected NPY version {version}")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != (50000, 32, 32, 3) or fortran or dtype != np.dtype(np.uint8):
        raise ValueError("Unexpected CIFAR-10-C image layout")


def verify(archive):
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != MD5:
            raise ValueError("CIFAR-10-C archive checksum mismatch")
        file.seek(0)
        with tarfile.open(fileobj=file, mode="r:") as tar:
            for family in CORRUPTIONS:
                name = f"CIFAR-10-C/{family}.npy"
                member = tar.getmember(name)
                if not member.isfile():
                    raise ValueError(f"Expected regular file {name}")
                with tar.extractfile(member) as stream:
                    checked_header(stream)
                    if stream.tell() + 50000 * 32 * 32 * 3 != member.size:
                        raise ValueError(f"Invalid payload length for {name}")
    return len(CORRUPTIONS) * 5


def image_batches(tar, corruption, severity, batch_size=64):
    """Yield original IDs and uint8 NHWC images; the caller verifies the archive once."""
    if corruption not in CORRUPTIONS or severity not in range(1, 6) or batch_size < 1:
        raise ValueError("Invalid condition or batch size")
    with tar.extractfile(f"CIFAR-10-C/{corruption}.npy") as stream:
        checked_header(stream)
        stream.seek((severity - 1) * 10000 * 3072, 1)
        for start in range(0, 10000, batch_size):
            stop = min(start + batch_size, 10000)
            raw = stream.read((stop - start) * 3072)
            images = np.frombuffer(raw, dtype=np.uint8).reshape(stop - start, 32, 32, 3)
            yield np.arange(start, stop), images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(f"Verified {verify(parser.parse_args().archive)} condition blocks.")
