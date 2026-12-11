"""Load a PSP PRX-style relocatable ELF (BOOT.BIN), relocate it to a fixed base,
and expose what the recompiler needs: the relocated image, the code range, every
relocated pointer, and the imported functions (stub address -> library, NID).

PSP relocation (section type 0x700000A0) = Elf32_Rel with
  r_info & 0xFF        MIPS type (2 = 32, 4 = 26, 5 = HI16, 6 = LO16)
  (r_info >> 8) & 0xFF  segment whose vaddr is added to r_offset
  (r_info >> 16) & 0xFF segment whose load address is added to the value
"""
import struct
from dataclasses import dataclass, field

LOAD_BASE = 0x08804000          # where the PSP loads the first user module

R_MIPS_32, R_MIPS_26, R_MIPS_HI16, R_MIPS_LO16 = 2, 4, 5, 6


def s16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


@dataclass
class Module:
    base: int
    image: bytearray                       # relocated memory image, starts at base
    sections: dict                         # name -> (addr, size)
    entry: int
    text: tuple                            # (start, end) absolute
    pointers: dict = field(default_factory=dict)   # location -> target (absolute), from R_MIPS_32
    code_refs: dict = field(default_factory=dict)  # hi/lo-built addresses: lo location -> target
    jal_targets: set = field(default_factory=set)
    imports: dict = field(default_factory=dict)    # stub addr -> (library, nid)
    exports: dict = field(default_factory=dict)    # nid -> addr  (module_start etc.)
    module_name: str = ''
    gp: int = 0

    def word(self, addr):
        return struct.unpack_from('<I', self.image, addr - self.base)[0]

    def cstr(self, addr):
        o = addr - self.base
        return self.image[o:self.image.index(0, o)].decode('ascii', 'replace')


def load(path, base=LOAD_BASE):
    d = open(path, 'rb').read()
    assert d[:4] == b'\x7fELF', 'not an ELF (decrypt EBOOT first, or use BOOT.BIN)'
    (_, etype, _, _, entry, phoff, shoff, _, _, phentsz, phnum,
     shentsz, shnum, shstrndx) = struct.unpack_from('<16sHHIIIIIHHHHHH', d, 0)
    phs = [struct.unpack_from('<8I', d, phoff + i * 32) for i in range(phnum)]
    seg_vaddr = [p[2] for p in phs]
    size = max(p[2] + p[5] for p in phs)
    image = bytearray(size)
    for p in phs:
        if p[0] == 1:
            image[p[2]:p[2] + p[4]] = d[p[1]:p[1] + p[4]]
    shs = [struct.unpack_from('<10I', d, shoff + i * 40) for i in range(shnum)]
    so = shs[shstrndx][4]
    name = lambda o: d[so + o:d.index(b'\0', so + o)].decode()
    sections = {}
    for s in shs:
        n = name(s[0])
        if n and s[1] != 0x700000A0 and s[3] or n == '.text':
            sections[n] = (base + s[3], s[5])

    m = Module(base=base, image=image, sections=sections, entry=base + entry,
               text=(base + sections['.text'][0] - base,
                     base + sections['.text'][0] - base + sections['.text'][1]))
    m.text = (sections['.text'][0], sections['.text'][0] + sections['.text'][1])

    # gather relocations from every PRX reloc section
    rels = []
    for s in shs:
        if s[1] == 0x700000A0:
            for i in range(s[5] // 8):
                off, info = struct.unpack_from('<II', d, s[4] + i * 8)
                rels.append((off + seg_vaddr[(info >> 8) & 0xFF], info & 0xFF,
                             base + seg_vaddr[(info >> 16) & 0xFF]))

    rd = lambda o: struct.unpack_from('<I', image, o)[0]
    wr = lambda o, v: struct.pack_into('<I', image, o, v & 0xFFFFFFFF)
    # HI16 needs the paired LO16 (the next LO16 after it) to know the carry
    pending_hi = []
    for idx, (loc, typ, delta) in enumerate(rels):
        w = rd(loc)
        if typ == R_MIPS_32:
            wr(loc, w + delta)
            m.pointers[base + loc] = (w + delta) & 0xFFFFFFFF
        elif typ == R_MIPS_26:
            tgt = ((w & 0x03FFFFFF) << 2) + delta
            wr(loc, (w & 0xFC000000) | ((tgt >> 2) & 0x03FFFFFF))
            if (w >> 26) == 3:
                m.jal_targets.add(tgt)
        elif typ == R_MIPS_HI16:
            pending_hi.append((loc, w, delta))
        elif typ == R_MIPS_LO16:
            lo = s16(w)
            for hloc, hw, hdelta in pending_hi:
                full = ((hw & 0xFFFF) << 16) + lo + hdelta
                wr(hloc, (hw & 0xFFFF0000) | (((full + 0x8000) >> 16) & 0xFFFF))
            if pending_hi:
                hw = pending_hi[-1][1]
                m.code_refs[base + loc] = (((hw & 0xFFFF) << 16) + lo + delta) & 0xFFFFFFFF
            else:   # LO16 without HI: relative to the last pair's high half (rare)
                pass
            wr(loc, (w & 0xFFFF0000) | ((lo + delta) & 0xFFFF))
            pending_hi = []
        else:
            raise ValueError(f'unsupported relocation type {typ} at {loc:#x}')
    assert not pending_hi, 'unpaired HI16 relocation at end'

    # module info -> imports/exports
    mi = sections['.rodata.sceModuleInfo'][0] - base
    m.module_name = image[mi + 4:mi + 32].split(b'\0')[0].decode()
    m.gp, ent_top, ent_end, stub_top, stub_end = struct.unpack_from('<5I', image, mi + 32)
    o = stub_top - base
    while o < stub_end - base:
        lib_name, ver, attr, entsz, varcnt, funccnt, nids, stubs = struct.unpack_from('<IHHBBHII', image, o)
        lib = m.cstr(lib_name) if lib_name else '?'
        for k in range(funccnt):
            nid = struct.unpack_from('<I', image, nids - base + 4 * k)[0]
            m.imports[stubs + 8 * k] = (lib, nid)
        o += entsz * 4
    o = ent_top - base
    while o < ent_end - base:
        lib_name, ver, attr, entsz, varcnt, funccnt, table = struct.unpack_from('<IHHBBHI', image, o)
        n = funccnt + varcnt
        for k in range(n):
            nid = struct.unpack_from('<I', image, table - base + 4 * k)[0]
            m.exports[nid] = struct.unpack_from('<I', image, table - base + 4 * (n + k))[0]
        o += entsz * 4
    return m


if __name__ == '__main__':
    import sys
    from collections import Counter
    m = load(sys.argv[1])
    print(f'module {m.module_name}  base {m.base:#x}  entry {m.entry:#x}  gp {m.gp:#x}')
    print(f'text {m.text[0]:#x}-{m.text[1]:#x}  image {len(m.image):#x} bytes')
    print(f'pointers {len(m.pointers)}  hi/lo refs {len(m.code_refs)}  jal targets {len(m.jal_targets)}')
    t0, t1 = m.text
    print('R_MIPS_32 into text:', sum(t0 <= v < t1 for v in m.pointers.values()),
          ' hi/lo into text:', sum(t0 <= v < t1 for v in m.code_refs.values()))
    print('imports', len(m.imports), Counter(l for l, _ in m.imports.values()).most_common(5))
    print('exports', {hex(k): hex(v) for k, v in m.exports.items()})
    bad = [t for t in m.jal_targets if not (t0 <= t < t1 or t in m.imports)]
    print('jal targets outside text/stubs:', len(bad))
