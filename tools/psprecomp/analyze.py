"""Function and label discovery for a relocated PSP module.

Function starts: module entry/exports, jal targets, hi/lo-built code addresses and
code pointers stored in data (vtables, callbacks), except pointers that belong to
a switch jump table: those become labels inside the function that owns the jr.
A function spans from its start to the next start.
"""
import bisect
import struct
from dataclasses import dataclass, field


@dataclass
class Func:
    start: int
    end: int
    labels: set = field(default_factory=set)       # in-function branch targets
    jr_tables: dict = field(default_factory=dict)  # jr pc -> list of case targets


def _w(m, a):
    return struct.unpack_from('<I', m.image, a - m.base)[0]


def find_jump_tables(m):
    """Return {jr_pc: [targets]} for register jumps that use a relocated table."""
    t0, t1 = m.text
    tables = {}
    for pc in range(t0, t1, 4):
        w = _w(m, pc)
        if w >> 26 == 0 and w & 0x3F == 8 and (w >> 21) & 31 != 31:
            for back in range(1, 16):              # find the %lo(table) load feeding the jr
                ref = m.code_refs.get(pc - 4 * back)
                if ref is not None and not (t0 <= ref < t1):
                    limit = None                           # case count from 'slti/sltiu at, idx, N'
                    for b2 in range(1, 32):
                        w2 = _w(m, pc - 4 * b2)
                        if w2 >> 26 in (0x0A, 0x0B):
                            limit = w2 & 0xFFFF
                            break
                    targets, a = [], ref
                    while (a in m.pointers and t0 <= m.pointers[a] < t1 and abs(m.pointers[a] - pc) < 0x40000
                           and (limit is None or len(targets) < limit)):
                        targets.append(m.pointers[a])
                        a += 4
                    if targets:
                        tables[pc] = targets
                        break
    return tables


def discover(m):
    t0, t1 = m.text
    tables = find_jump_tables(m)
    table_targets = {t for ts in tables.values() for t in ts}
    starts = {m.entry} | {a for a in m.exports.values() if t0 <= a < t1}
    starts |= {a for a in m.jal_targets if t0 <= a < t1}
    starts |= {a for a in m.code_refs.values() if t0 <= a < t1}
    starts |= {v for v in m.pointers.values() if t0 <= v < t1 and v not in table_targets}
    # j (not jal) to a far address is a tail call into another function
    for pc in range(t0, t1, 4):
        w = _w(m, pc)
        if w >> 26 == 2:
            tgt = (pc & 0xF0000000) | ((w & 0x03FFFFFF) << 2)
            if t0 <= tgt < t1 and abs(tgt - pc) > 0x8000:
                starts.add(tgt)
    starts.add(t0)
    order = sorted(s for s in starts if s % 4 == 0)
    funcs = []
    for i, s in enumerate(order):
        funcs.append(Func(s, order[i + 1] if i + 1 < len(order) else t1))
    fstarts = [f.start for f in funcs]

    def owner(a):
        return funcs[bisect.bisect_right(fstarts, a) - 1]
    for jr_pc, ts in tables.items():
        f = owner(jr_pc)
        f.jr_tables[jr_pc] = [t for t in ts if f.start <= t < f.end]
        f.labels |= set(f.jr_tables[jr_pc])
    return funcs, tables


def _branch_targets(m, f):
    """(target, is_call) for every direct branch/jump/call in f."""
    for pc in range(f.start, f.end, 4):
        w = _w(m, pc)
        op, rt = w >> 26, (w >> 16) & 31
        off = (w & 0xFFFF) - 0x10000 if w & 0x8000 else w & 0xFFFF
        btgt = (pc + 4 + (off << 2)) & 0xFFFFFFFF
        if op in (4, 5, 6, 7, 0x14, 0x15, 0x16, 0x17):
            yield btgt, False
        elif op == 1 and rt in (0, 1, 2, 3):
            yield btgt, False
        elif op == 1 and rt in (0x10, 0x11, 0x12, 0x13):
            yield btgt, True
        elif op == 0x11 and (w >> 21) & 31 == 8:
            yield btgt, False
        elif op in (2, 3):
            yield (pc & 0xF0000000) | ((w & 0x03FFFFFF) << 2), op == 3


def build_clusters(m, funcs):
    """Merge functions that branch into each other's middle (hand-written asm with
    shared tails) into clusters; collect mid-function call targets as extra entries.
    Returns list of (members, entries) with entries = addresses callable from outside."""
    fstarts = [f.start for f in funcs]
    idx = {f.start: i for i, f in enumerate(funcs)}
    parent = list(range(len(funcs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    mid_entries = set()
    t0, t1 = m.text
    for i, f in enumerate(funcs):
        for tgt, is_call in _branch_targets(m, f):
            if not (t0 <= tgt < t1) or f.start <= tgt < f.end and not is_call:
                continue
            j = bisect.bisect_right(fstarts, tgt) - 1
            if tgt == funcs[j].start:
                continue
            if is_call:
                mid_entries.add(tgt)                       # bal/jal into a function's middle
                if j != i:
                    parent[find(i)] = find(j)
            else:
                parent[find(i)] = find(j)                  # shared tail: same C function
    groups = {}
    for i in range(len(funcs)):
        groups.setdefault(find(i), []).append(funcs[i])
    clusters = []
    for members in groups.values():
        members.sort(key=lambda f: f.start)
        entries = {f.start for f in members} | {e for e in mid_entries
                                                if any(f.start <= e < f.end for f in members)}
        clusters.append((members, entries))
    clusters.sort(key=lambda c: c[0][0].start)
    return clusters


if __name__ == '__main__':
    import sys
    from . import elf
    m = elf.load(sys.argv[1])
    funcs, tables = discover(m)
    sizes = sorted(f.end - f.start for f in funcs)
    print(f'functions {len(funcs)}  jump tables {len(tables)} (of 126 jr-reg sites)')
    print(f'size median {sizes[len(sizes)//2]}  max {sizes[-1]}')
    lost = sum(len(ts) - len(f.jr_tables.get(pc, [])) for f in funcs for pc, ts in tables.items() if pc in f.jr_tables)
    print('table targets outside owning function:', lost)
