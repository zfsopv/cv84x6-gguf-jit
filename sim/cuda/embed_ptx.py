#!/usr/bin/env python3
"""Embed a compiled PTX file as a C++17 null-terminated byte array header."""
import sys


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: embed_ptx.py <input.ptx> <output.hpp>\n")
        return 2
    in_path, out_path = sys.argv[1], sys.argv[2]
    with open(in_path, "rb") as f:
        data = f.read()
    with open(out_path, "w", encoding="utf-8") as out:
        out.write("#pragma once\n")
        out.write("#include <cstddef>\n\n")
        out.write("namespace cv84x6::sim {\n")
        out.write("inline constexpr bool kHasEmbeddedCudaPtx = true;\n")
        out.write("inline constexpr unsigned char kSimCudaPtxBytes[] = {\n")
        row = []
        for b in data:
            row.append(f"0x{b:02x}")
            if len(row) == 16:
                out.write("    " + ", ".join(row) + ",\n")
                row = []
        row.append("0x00")
        out.write("    " + ", ".join(row) + "\n")
        out.write("};\n")
        out.write("inline const char* const kSimCudaPtx =\n")
        out.write("    reinterpret_cast<const char*>(kSimCudaPtxBytes);\n")
        out.write("} // namespace cv84x6::sim\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
