/**
 * hpa_npz.h -- write an .npz that numpy.load reads back as if np.savez
 * had written it.
 *
 * WHY THIS EXISTS AT ALL
 * ----------------------
 * The GPU accumulator's whole point is that a collection process needs no
 * Python at run time. But its output is consumed by analysis/stats.py /
 * analysis/aggregate.py / analysis/merge.py, which are extremely picky on purpose:
 * they refuse files with a missing pkhash, a foreign parameter set, or a
 * band that disagrees with cnt. So the file this writes has to be
 * indistinguishable from np.savez's, FIELD BY FIELD AND DTYPE BY DTYPE,
 * not merely "loadable".
 *
 * Two dtype traps are worth naming, because both produce a file that loads
 * fine and is wrong:
 *
 *   off_lo / off_hi are uint64 and exceed 2^53. The Python accumulator
 *   has a comment about this: np.uint64 + int promotes to float64 and
 *   rounds the band edge. Here the addition is uint64_t and the descr is
 *   '<u8', so the same hazard is closed on the C side.
 *
 *   N/K/L/M/cnt/node/slot come out of np.savez as int64 ('<i8'), because
 *   np.asanyarray(<python int>) is int64 on Linux. Writing them as, say,
 *   int32 would still satisfy int(d["N"]), which is exactly why it has to
 *   be checked rather than assumed -- hpa_npz_check.py compares dtypes.
 *
 * Strings (fmt, pkhash, site) come out of np.savez as 0-d '<U<n>' arrays,
 * i.e. UCS-4 little-endian, n code points, no NUL terminator. ASCII only
 * here.
 *
 * The container is a ZIP with stored (uncompressed) entries, which is what
 * np.savez writes too. Byte-identity of the ZIP framing is neither
 * required nor claimed; byte-identity of each .npy member IS produced and
 * is checked.
 */
#ifndef HPA_NPZ_H
#define HPA_NPZ_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <string>
#include <vector>

/* ------------------------------ CRC-32 ------------------------------ */

static inline uint32_t hpa_crc32(const void *buf, size_t len,
                                  uint32_t crc)
{
    static uint32_t tab[256];
    static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++)
                c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tab[i] = c;
        }
        init = 1;
    }
    const uint8_t *p = (const uint8_t *)buf;
    crc = ~crc;
    for (size_t i = 0; i < len; i++)
        crc = tab[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

/* ----------------------------- .npy body ---------------------------- */

/* repr() of a Python tuple of the shape, which is what numpy embeds:
 * () for 0-d, (256,) for 1-d, (11, 256) for 2-d. */
static inline std::string hpa_shape_repr(const std::vector<size_t> &shape)
{
    if (shape.empty())
        return "()";
    std::string s = "(";
    char tmp[32];
    for (size_t i = 0; i < shape.size(); i++) {
        snprintf(tmp, sizeof tmp, "%zu", shape[i]);
        s += tmp;
        if (i + 1 < shape.size())
            s += ", ";
    }
    if (shape.size() == 1)
        s += ",";
    s += ")";
    return s;
}

/* Exactly numpy.lib.format._wrap_header for version (1,0):
 *   prefix   = b'\x93NUMPY' + b'\x01\x00' + uint16(hlen + padlen)
 *   hlen     = len(header) + 1
 *   padlen   = 64 - ((8 + 2 + hlen) % 64)   <-- 64, not 0, when it divides
 *   body     = header + b' '*padlen + b'\n'
 * and the dict is built from sorted keys, so descr, fortran_order, shape.
 */
static inline std::string hpa_npy(const char *descr,
                                   const std::vector<size_t> &shape,
                                   const void *data, size_t nbytes)
{
    std::string header = "{'descr': '";
    header += descr;
    header += "', 'fortran_order': False, 'shape': ";
    header += hpa_shape_repr(shape);
    header += ", }";

    size_t hlen = header.size() + 1;
    size_t padlen = 64 - ((8 + 2 + hlen) % 64);

    std::string out;
    out.append("\x93NUMPY", 6);
    out.push_back((char)1);
    out.push_back((char)0);
    uint16_t total = (uint16_t)(hlen + padlen);
    out.push_back((char)(total & 0xFF));
    out.push_back((char)((total >> 8) & 0xFF));
    out += header;
    out.append(padlen, ' ');
    out.push_back('\n');
    out.append((const char *)data, nbytes);
    return out;
}

/* ----------------------------- the writer --------------------------- */

class HpaNpz {
   public:
    void add(const char *name, const char *descr,
             const std::vector<size_t> &shape, const void *data,
             size_t nbytes)
    {
        Entry e;
        e.name = std::string(name) + ".npy";
        e.body = hpa_npy(descr, shape, data, nbytes);
        ents_.push_back(e);
    }

    void add_f8(const char *name, double v)
    {
        add(name, "<f8", std::vector<size_t>(), &v, 8);
    }
    void add_i8(const char *name, int64_t v)
    {
        add(name, "<i8", std::vector<size_t>(), &v, 8);
    }
    void add_u8(const char *name, uint64_t v)
    {
        add(name, "<u8", std::vector<size_t>(), &v, 8);
    }
    /* A 0-d numpy unicode scalar: dtype '<U<n>', payload n little-endian
     * UCS-4 code points. n is the string length, so an empty string would
     * be '<U0' -- numpy emits that too, but nothing here ever passes one.
     */
    void add_str(const char *name, const std::string &s)
    {
        char descr[32];
        snprintf(descr, sizeof descr, "<U%zu", s.size());
        std::vector<uint32_t> cp(s.size());
        for (size_t i = 0; i < s.size(); i++)
            cp[i] = (uint8_t)s[i];
        add(name, descr, std::vector<size_t>(),
            cp.empty() ? (void *)"" : (void *)&cp[0], cp.size() * 4);
    }
    void add_f8_array(const char *name, const double *v,
                      const std::vector<size_t> &shape)
    {
        size_t n = 1;
        for (size_t i = 0; i < shape.size(); i++)
            n *= shape[i];
        add(name, "<f8", shape, v, n * 8);
    }
    /* Interleaved (re, im) doubles: what complex128 is in memory. */
    void add_c16_array(const char *name, const double *reim,
                       const std::vector<size_t> &shape)
    {
        size_t n = 1;
        for (size_t i = 0; i < shape.size(); i++)
            n *= shape[i];
        add(name, "<c16", shape, reim, n * 16);
    }

    /* Write <path>, atomically: a dot-prefixed scratch name carrying the
     * pid, then rename. The dot is not cosmetic -- the aggregator globs
     * part_slot_*.npz, and a scratch file called "<out>.tmp.npz" matches
     * it, so an in-flight checkpoint would be swept up as a second copy of
     * the same band. Same reasoning, same convention, as
     * analysis/accumulator.py. */
    bool save(const char *path) const
    {
        std::string p(path);
        size_t sl = p.find_last_of('/');
        std::string dir =
            (sl == std::string::npos) ? std::string(".") : p.substr(0, sl);
        std::string base =
            (sl == std::string::npos) ? p : p.substr(sl + 1);
        char pid[32];
        snprintf(pid, sizeof pid, "%d", (int)getpid());
        std::string tmp = dir + "/." + base + "." + pid + ".tmp.npz";

        FILE *f = fopen(tmp.c_str(), "wb");
        if (!f)
            return false;

        std::vector<uint32_t> offs(ents_.size());
        std::vector<uint32_t> crcs(ents_.size());
        uint32_t here = 0;
        for (size_t i = 0; i < ents_.size(); i++) {
            const Entry &e = ents_[i];
            uint32_t crc = hpa_crc32(e.body.data(), e.body.size(), 0);
            offs[i] = here;
            crcs[i] = crc;
            uint8_t h[30];
            put32(h + 0, 0x04034b50);
            put16(h + 4, 20); /* version needed */
            put16(h + 6, 0);  /* flags */
            put16(h + 8, 0);  /* stored */
            put16(h + 10, 0); /* mod time */
            put16(h + 12,
                  0x21); /* mod date: 1980-01-01, as zipfile's floor */
            put32(h + 14, crc);
            put32(h + 18, (uint32_t)e.body.size());
            put32(h + 22, (uint32_t)e.body.size());
            put16(h + 26, (uint16_t)e.name.size());
            put16(h + 28, 0);
            if (fwrite(h, 1, 30, f) != 30)
                goto fail;
            if (fwrite(e.name.data(), 1, e.name.size(), f) !=
                e.name.size())
                goto fail;
            if (fwrite(e.body.data(), 1, e.body.size(), f) !=
                e.body.size())
                goto fail;
            here += 30 + (uint32_t)e.name.size() + (uint32_t)e.body.size();
        }
        {
            uint32_t cdoff = here, cdsize = 0;
            for (size_t i = 0; i < ents_.size(); i++) {
                const Entry &e = ents_[i];
                uint8_t h[46];
                memset(h, 0, sizeof h);
                put32(h + 0, 0x02014b50);
                put16(h + 4, 20);
                put16(h + 6, 20);
                put16(h + 8, 0);
                put16(h + 10, 0);
                put16(h + 12, 0);
                put16(h + 14, 0x21);
                put32(h + 16, crcs[i]);
                put32(h + 20, (uint32_t)e.body.size());
                put32(h + 24, (uint32_t)e.body.size());
                put16(h + 28, (uint16_t)e.name.size());
                put32(h + 42, offs[i]);
                if (fwrite(h, 1, 46, f) != 46)
                    goto fail;
                if (fwrite(e.name.data(), 1, e.name.size(), f) !=
                    e.name.size())
                    goto fail;
                cdsize += 46 + (uint32_t)e.name.size();
            }
            uint8_t eo[22];
            memset(eo, 0, sizeof eo);
            put32(eo + 0, 0x06054b50);
            put16(eo + 8, (uint16_t)ents_.size());
            put16(eo + 10, (uint16_t)ents_.size());
            put32(eo + 12, cdsize);
            put32(eo + 16, cdoff);
            if (fwrite(eo, 1, 22, f) != 22)
                goto fail;
        }
        if (fflush(f) != 0)
            goto fail;
        fclose(f);
        if (rename(tmp.c_str(), path) != 0) {
            remove(tmp.c_str());
            return false;
        }
        return true;
    fail:
        fclose(f);
        remove(tmp.c_str());
        return false;
    }

   private:
    struct Entry {
        std::string name;
        std::string body;
    };
    std::vector<Entry> ents_;

    static void put16(uint8_t *p, uint16_t v)
    {
        p[0] = (uint8_t)(v & 0xFF);
        p[1] = (uint8_t)(v >> 8);
    }
    static void put32(uint8_t *p, uint32_t v)
    {
        p[0] = (uint8_t)(v & 0xFF);
        p[1] = (uint8_t)((v >> 8) & 0xFF);
        p[2] = (uint8_t)((v >> 16) & 0xFF);
        p[3] = (uint8_t)((v >> 24) & 0xFF);
    }
};

#endif /* HPA_NPZ_H */
