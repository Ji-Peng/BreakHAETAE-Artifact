#!/usr/bin/env python3
"""Cross-check the KAT generator's tapped challenges against the CPU
COLLECTOR's own record stream.

The KAT harness re-runs the signer loop itself in order to tap `mu` and the
packed highbits||lsb buffer, which the collector never writes out. That is
only useful if the harness is signing the SAME signatures the collector signs.
This script proves it: it runs the collector over the same message band and
compares, bit for bit, the challenge polynomial c in every record against the
one the harness recorded in kat10_realc.bin.

If these agree over a few thousand signatures, then the (highbits, lsb, mu)
triples fed into the challenge KAT are the collector's actual triples, and the
"real inputs" section of test 8 means what it says.

Record layout (collector/src/collector.c, run path), all int32 LE:
    z1rnd  L*N = 7*256
    pub_z2 K*N = 4*256
    c          = 256      <- offset (L+K)*N*4 = 11264 bytes
    bdiag      = 1
    total 3073 int32 = 12292 bytes
"""
import os
import struct
import subprocess
import sys
import tempfile

N, K, L = 256, 4, 7
REC_I32 = (L + K + 1) * N + 1
REC_BYTES = REC_I32 * 4
C_OFF = (L + K) * N * 4


def main():
    if len(sys.argv) < 4:
        print("usage: check_vs_collector.py <katdir> <collector> <keyfile>")
        return 2
    katdir, collector, keyfile = sys.argv[1], sys.argv[2], sys.argv[3]

    with open(os.path.join(katdir, "kat10_realc.bin"), "rb") as f:
        blob = f.read()
    magic, n = struct.unpack_from("<II", blob, 0)
    if magic != 0x4148414B:
        print("FATAL kat10_realc.bin bad magic")
        return 2
    packed = blob[8:8 + n * 32]
    print("kat10_realc.bin: %d signatures tapped by the harness" % n)

    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "rec.bin")
        r = subprocess.run([collector, "run", str(n), "0", keyfile, out],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0:
            print("FATAL collector exited %d (a binary built -march=native "
                  "on another host will do this; rebuild here)" % r.returncode)
            return 2
        size = os.path.getsize(out)
        if size != n * REC_BYTES:
            print("FATAL collector wrote %d bytes, expected %d "
                  "(wrong parameter set?)" % (size, n * REC_BYTES))
            return 2
        bad = 0
        badbits = 0
        with open(out, "rb") as f:
            for i in range(n):
                rec = f.read(REC_BYTES)
                coeffs = struct.unpack_from("<%di" % N, rec, C_OFF)
                cb = bytearray(32)
                for j, v in enumerate(coeffs):
                    if v not in (0, 1):
                        print("FATAL collector emitted a non-binary challenge "
                              "coefficient %d at signature %d" % (v, i))
                        return 2
                    cb[j // 8] |= (v & 1) << (j % 8)
                ref = packed[i * 32:(i + 1) * 32]
                if bytes(cb) != ref:
                    bad += 1
                    badbits += sum(bin(a ^ b).count("1")
                                   for a, b in zip(cb, ref))

    if bad:
        print("FAIL %d/%d signatures disagree (%d challenge bits)" %
              (bad, n, badbits))
        return 1
    print("PASS %d/%d signatures: the harness's tapped challenge is "
          "bit-identical to the CPU collector's emitted c "
          "(%d challenge bits compared)" % (n, n, n * 256))
    return 0


if __name__ == "__main__":
    sys.exit(main())
