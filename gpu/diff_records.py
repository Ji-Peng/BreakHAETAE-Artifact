#!/usr/bin/env python3
"""Localise a divergence between two HAETAE-260 record streams.

If the GPU and CPU collectors ever disagree, "cmp says byte 918273" is close to
useless. What is needed is: which message, which field of the record, and what
the two values are -- because the field alone usually names the component. So
this prints the first differing record, decodes the record layout, and reports
which of z1rnd / pub_z2 / c / bdiag went wrong and where.

    ./diff_records.py cpu.bin gpu.bin [offset]

Record: z1rnd[L*N] | pub_z2[K*N] | c[N] | bdiag, all int32 little-endian.
"""
import sys

N, K, L = 256, 4, 7
RECI32 = (L + K + 1) * N + 1
RECBYTES = RECI32 * 4

FIELDS = [
    ("z1rnd", 0, L * N, L),
    ("pub_z2", L * N, K * N, K),
    ("c", (L + K) * N, N, 1),
    ("bdiag", (L + K + 1) * N, 1, 1),
]


def field_of(i):
    for name, start, count, npoly in FIELDS:
        if start <= i < start + count:
            off = i - start
            if npoly > 1:
                return f"{name}[poly {off // N}][coeff {off % N}]"
            return f"{name}[{off}]" if count > 1 else name
    return f"<out of range {i}>"


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    a_path, b_path = sys.argv[1], sys.argv[2]
    offset = int(sys.argv[3]) if len(sys.argv) > 3 else 0

    import struct

    fa, fb = open(a_path, "rb"), open(b_path, "rb")
    rec = 0
    ndiff_rec = 0
    while True:
        a, b = fa.read(RECBYTES), fb.read(RECBYTES)
        if not a or not b:
            if len(a) != len(b):
                print(f"streams differ in length at record {rec} "
                      f"({len(a)} vs {len(b)} trailing bytes)")
            break
        if a != b:
            ndiff_rec += 1
            if ndiff_rec <= 3:
                va = struct.unpack(f"<{RECI32}i", a)
                vb = struct.unpack(f"<{RECI32}i", b)
                bad = [i for i in range(RECI32) if va[i] != vb[i]]
                print(f"record {rec} (message {offset + rec}): "
                      f"{len(bad)}/{RECI32} words differ")
                # Which fields are involved at all -- that is the diagnosis.
                touched = {}
                for i in bad:
                    for name, start, count, _ in FIELDS:
                        if start <= i < start + count:
                            touched[name] = touched.get(name, 0) + 1
                print("  fields touched: " +
                      ", ".join(f"{k} ({v} words)" for k, v in touched.items()))
                for i in bad[:8]:
                    print(f"    {field_of(i):32s} cpu={va[i]:12d} gpu={vb[i]:12d}")
                if len(bad) > 8:
                    print(f"    ... and {len(bad) - 8} more")
                # bdiag is the branch byte; if it differs the divergence is
                # upstream in the hyperball sampler, not in the tail.
                if "bdiag" in touched:
                    print("  NOTE bdiag differs -> the divergence is in the "
                          "hyperball sampler / seed schedule, not in the "
                          "commitment or packing tail.")
                elif touched.keys() == {"pub_z2"}:
                    print("  NOTE only pub_z2 differs -> look at "
                          "reconstruct_hint_response (hint chain / NTT), not "
                          "at the signer.")
        rec += 1
    if ndiff_rec == 0:
        print(f"identical: {rec} records")
    else:
        print(f"{ndiff_rec} of {rec} records differ")
    return 1 if ndiff_rec else 0


if __name__ == "__main__":
    sys.exit(main())
