"""Build and call the Ripser backend used to select topology loss edges."""

import argparse
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np


NATIVE_DIR = Path(__file__).resolve().parent / "native"
DEFAULT_RIPS_LIBRARY = NATIVE_DIR / "rips.so"
_INT_ARRAY = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_DOUBLE_ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")


def build(output=DEFAULT_RIPS_LIBRARY, compiler="c++"):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.so")
    subprocess.run(
        [compiler, "-std=c++17", "-O3", "-DNDEBUG", "-shared", "-fPIC", "-I", str(NATIVE_DIR),
         str(NATIVE_DIR / "bridge.cpp"), str(NATIVE_DIR / "ripserpy.cpp"), "-o", str(temporary)],
        check=True,
    )
    temporary.replace(output)


class NativeRips:
    def __init__(self, count, library):
        self.count = count
        capacity = count * (count - 1) // 2
        self.buffer = np.empty((4, capacity, 2), dtype=np.int32)
        self.counts = np.zeros(4, dtype=np.int32)
        self.lower_rows, self.lower_columns = np.tril_indices(count, k=-1)
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self._select = self.library.select_rips_families
        self._select.argtypes = [
            ctypes.c_int, _DOUBLE_ARRAY, _INT_ARRAY, _INT_ARRAY, ctypes.c_bool,
        ]
        self._select.restype = ctypes.c_int

    def select(self, matrix, *, strict):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (self.count, self.count) or not np.isfinite(matrix).all():
            raise ValueError("Expected a finite square distance matrix")
        lower = matrix[self.lower_rows, self.lower_columns]
        status = self._select(self.count, lower, self.buffer, self.counts, strict)
        if status:
            raise RuntimeError(f"Ripser returned status {status}")
        if (
            self.counts[0] != self.count - 1
            or np.any(self.counts < 0)
            or np.any(self.counts > self.buffer.shape[1])
        ):
            raise ValueError("Ripser returned invalid family sizes")
        if self.counts[1] != self.counts[2]:
            raise ValueError("Ripser returned unequal H1 birth and death counts")
        families = tuple(self.buffer[index, :count].copy() for index, count in enumerate(self.counts))
        if any(np.any((edges < 0) | (edges >= self.count)) for edges in families):
            raise ValueError("Ripser returned invalid edge indices")
        return families


@lru_cache(maxsize=None)
def backend(count, library):
    return NativeRips(count, library)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_RIPS_LIBRARY)
    parser.add_argument("--compiler", default="c++")
    args = parser.parse_args()
    build(args.output, args.compiler)
    print(f"Built Ripser backend at {args.output}")


if __name__ == "__main__":
    main()
