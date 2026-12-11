"""Translate MIPS Allegrex functions into C.

Each guest function becomes `void f_XXXXXXXX(Ctx *c)`. Guest registers live in
Ctx; guest memory is reached through the MEM_* helpers in runtime/recomp.h.
Calls (jal/jalr) are C calls, `jr $ra` is `return`, branch delay slots are
executed in order after the branch condition has been captured.
"""
import struct

GPR = ['zero', 'at', 'v0', 'v1', 'a0', 'a1', 'a2', 'a3', 't0', 't1', 't2', 't3', 't4', 't5', 't6', 't7',
       's0', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 't8', 't9', 'k0', 'k1', 'gp', 'sp', 'fp', 'ra']


class Unsupported(Exception):
    pass


def R(n):
    return '0u' if n == 0 else f'c->r[{n}]'


def S(n):
    return '0' if n == 0 else f'(int32_t)c->r[{n}]'


def setr(n, expr):
    return '' if n == 0 else f'c->r[{n}] = (uint32_t)({expr});'


def s16(v):
    return v - 0x10000 if v & 0x8000 else v


class FuncGen:
    """Generates one cluster: usually a single function; several when hand-written
    code shares tails, in which case one C function has several entry points."""

    def __init__(self, mod, members, entries, func_starts, imports, stats):
        self.m = mod
        self.members = members
        self.entries = entries
        self.f = members[0]
        self.starts = func_starts            # every callable guest address
        self.imports = imports               # stub addr -> index
        self.stats = stats
        self.labels = set().union(*(f.labels for f in members))
        self.jr_tables = {}
        for f in members:
            self.jr_tables.update(f.jr_tables)
        self.member_starts = {f.start for f in members}

    def in_cluster(self, a):
        return any(f.start <= a < f.end for f in self.members)

    def word(self, a):
        return struct.unpack_from('<I', self.m.image, a - self.m.base)[0]

    # ------------------------------------------------------------ helpers
    def callee(self, tgt):
        if tgt in self.imports:
            return f'imp_{tgt:08x}(c);'
        if tgt in self.starts:
            return f'f_{tgt:08x}(c);'
        self.stats['bad_call'] += 1
        return f'recomp_bad_call(c, 0x{tgt:08x}u);'

    def chk(self, ret):
        """After a call: the guest may have returned somewhere other than the
        instruction after it (exit code reached by bltzal that pops the frame,
        longjmp). Unwind C frames until one expected that address."""
        unwind = '{ uint32_t t = c->ret_to; @@RET@@ return; }' if self.multi else 'return;'
        return f'if (c->ret_to != 0x{ret:08x}u) {unwind}'

    def goto(self, tgt):
        """Jump to tgt: local label, or tail call into another function."""
        if self.in_cluster(tgt):
            self.labels.add(tgt)
            return f'goto L_{tgt:08x};'
        if tgt in self.starts or tgt in self.imports:
            return f'{{ {self.callee(tgt)} return; }}'
        self.stats['bad_branch'] += 1
        return f'{{ recomp_bad_branch(c, 0x{tgt:08x}u); return; }}'

    # ------------------------------------------------------------ simple ops
    def simple(self, pc, w):
        """Translate a non-control-flow instruction; returns C statement(s)."""
        op = w >> 26
        rs, rt, rd, sa, fn = (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31, (w >> 6) & 31, w & 63
        imm, simm = w & 0xFFFF, s16(w & 0xFFFF)
        addr = f'{R(rs)} + {simm}'
        if op == 0:
            if fn == 0x00:
                return '' if w == 0 else setr(rd, f'{R(rt)} << {sa}')
            if fn == 0x02:
                return setr(rd, f'ROTR32({R(rt)}, {sa})' if rs & 1 else f'{R(rt)} >> {sa}')
            if fn == 0x03:
                return setr(rd, f'{S(rt)} >> {sa}')
            if fn == 0x04:
                return setr(rd, f'{R(rt)} << ({R(rs)} & 31)')
            if fn == 0x06:
                return setr(rd, f'ROTR32({R(rt)}, {R(rs)} & 31)' if sa & 1 else f'{R(rt)} >> ({R(rs)} & 31)')
            if fn == 0x07:
                return setr(rd, f'{S(rt)} >> ({R(rs)} & 31)')
            if fn == 0x0A:
                return '' if rd == 0 else f'if ({R(rt)} == 0) c->r[{rd}] = {R(rs)};'
            if fn == 0x0B:
                return '' if rd == 0 else f'if ({R(rt)} != 0) c->r[{rd}] = {R(rs)};'
            if fn == 0x0C:
                return f'recomp_syscall(c, 0x{pc:08x}u, 0x{(w >> 6) & 0xFFFFF:x}u);'
            if fn == 0x0D:
                return f'recomp_break(c, 0x{pc:08x}u);'
            if fn == 0x0F:
                return ''                                   # sync
            if fn == 0x10:
                return setr(rd, 'c->hi')
            if fn == 0x11:
                return f'c->hi = {R(rs)};'
            if fn == 0x12:
                return setr(rd, 'c->lo')
            if fn == 0x13:
                return f'c->lo = {R(rs)};'
            if fn == 0x16:
                return setr(rd, f'CLZ32({R(rs)})')
            if fn == 0x17:
                return setr(rd, f'CLZ32(~{R(rs)})')
            if fn == 0x18:
                return f'{{ int64_t p = (int64_t){S(rs)} * {S(rt)}; c->lo = (uint32_t)p; c->hi = (uint32_t)(p >> 32); }}'
            if fn == 0x19:
                return f'{{ uint64_t p = (uint64_t){R(rs)} * {R(rt)}; c->lo = (uint32_t)p; c->hi = (uint32_t)(p >> 32); }}'
            if fn == 0x1A:
                return f'recomp_div(c, {S(rs)}, {S(rt)});'
            if fn == 0x1B:
                return f'recomp_divu(c, {R(rs)}, {R(rt)});'
            if fn in (0x1C, 0x1D, 0x2E, 0x2F):                # madd maddu msub msubu
                signed = fn in (0x1C, 0x2E)
                sign = '+' if fn in (0x1C, 0x1D) else '-'
                mul = f'(int64_t){S(rs)} * {S(rt)}' if signed else f'(uint64_t){R(rs)} * {R(rt)}'
                return (f'{{ uint64_t acc = ((uint64_t)c->hi << 32) | c->lo; acc = acc {sign} (uint64_t)({mul}); '
                        f'c->lo = (uint32_t)acc; c->hi = (uint32_t)(acc >> 32); }}')
            if fn in (0x20, 0x21):
                return setr(rd, f'{R(rs)} + {R(rt)}')
            if fn in (0x22, 0x23):
                return setr(rd, f'{R(rs)} - {R(rt)}')
            if fn == 0x24:
                return setr(rd, f'{R(rs)} & {R(rt)}')
            if fn == 0x25:
                return setr(rd, f'{R(rs)} | {R(rt)}')
            if fn == 0x26:
                return setr(rd, f'{R(rs)} ^ {R(rt)}')
            if fn == 0x27:
                return setr(rd, f'~({R(rs)} | {R(rt)})')
            if fn == 0x2A:
                return setr(rd, f'{S(rs)} < {S(rt)}')
            if fn == 0x2B:
                return setr(rd, f'{R(rs)} < {R(rt)}')
            if fn == 0x2C:
                return setr(rd, f'{S(rs)} > {S(rt)} ? {R(rs)} : {R(rt)}')
            if fn == 0x2D:
                return setr(rd, f'{S(rs)} < {S(rt)} ? {R(rs)} : {R(rt)}')
            raise Unsupported(f'SPECIAL fn {fn:#x}')
        if op in (0x08, 0x09):
            return setr(rt, f'{R(rs)} + {simm}')
        if op == 0x0A:
            return setr(rt, f'{S(rs)} < {simm}')
        if op == 0x0B:
            return setr(rt, f'{R(rs)} < 0x{simm & 0xFFFFFFFF:x}u')
        if op == 0x0C:
            return setr(rt, f'{R(rs)} & 0x{imm:x}u')
        if op == 0x0D:
            return setr(rt, f'{R(rs)} | 0x{imm:x}u')
        if op == 0x0E:
            return setr(rt, f'{R(rs)} ^ 0x{imm:x}u')
        if op == 0x0F:
            return setr(rt, f'0x{imm << 16:08x}u')
        if op == 0x20:
            return setr(rt, f'(int8_t)MEM_R8({addr})')
        if op == 0x21:
            return setr(rt, f'(int16_t)MEM_R16({addr})')
        if op == 0x22:
            return '' if rt == 0 else f'c->r[{rt}] = MEM_LWL(c->r[{rt}], {addr});'
        if op in (0x23, 0x30):                                 # lw, ll
            return setr(rt, f'MEM_R32({addr})')
        if op == 0x24:
            return setr(rt, f'MEM_R8({addr})')
        if op == 0x25:
            return setr(rt, f'MEM_R16({addr})')
        if op == 0x26:
            return '' if rt == 0 else f'c->r[{rt}] = MEM_LWR(c->r[{rt}], {addr});'
        if op == 0x28:
            return f'MEM_W8({addr}, (uint8_t){R(rt)});'
        if op == 0x29:
            return f'MEM_W16({addr}, (uint16_t){R(rt)});'
        if op == 0x2A:
            return f'MEM_SWL({addr}, {R(rt)});'
        if op == 0x2B:
            return f'MEM_W32({addr}, {R(rt)});'
        if op == 0x2E:
            return f'MEM_SWR({addr}, {R(rt)});'
        if op == 0x38:                                         # sc: always succeeds (single core)
            return f'MEM_W32({addr}, {R(rt)}); ' + setr(rt, '1')
        if op == 0x2F:
            return ''                                          # cache
        if op == 0x31:
            return f'c->f[{rt}].u = MEM_R32({addr});'
        if op == 0x39:
            return f'MEM_W32({addr}, c->f[{rt}].u);'
        if op == 0x1F:                                         # SPECIAL3
            if fn == 0x00:                                     # ext
                size = rd + 1
                mask = (1 << size) - 1
                return setr(rt, f'({R(rs)} >> {sa}) & 0x{mask:x}u')
            if fn == 0x04:                                     # ins
                size = rd - sa + 1
                mask = ((1 << size) - 1) << sa
                return setr(rt, f'({R(rt)} & 0x{~mask & 0xFFFFFFFF:x}u) | (({R(rs)} << {sa}) & 0x{mask:x}u)')
            if fn == 0x20:
                if sa == 0x10:
                    return setr(rd, f'(int8_t){R(rt)}')
                if sa == 0x18:
                    return setr(rd, f'(int16_t){R(rt)}')
                if sa == 0x02:
                    return setr(rd, f'WSBH32({R(rt)})')
                if sa == 0x03:
                    return setr(rd, f'BSWAP32({R(rt)})')
                if sa == 0x14:
                    return setr(rd, f'BITREV32({R(rt)})')
            raise Unsupported(f'SPECIAL3 fn {fn:#x} sa {sa:#x}')
        if op == 0x11:
            return self.cop1(w)
        if op in (0x12, 0x18, 0x19, 0x1B, 0x34, 0x35, 0x36, 0x37, 0x3C, 0x3D, 0x3E, 0x3F, 0x32, 0x3A):
            self.stats['vfpu'] += 1
            return f'vfpu_exec(c, 0x{pc:08x}u, 0x{w:08x}u);'
        if op == 0x1C:                                         # SPECIAL2: halt/mfic/mtic
            if fn == 0x24:
                return setr(rt, 'c->ic')
            if fn == 0x26:
                return f'c->ic = {R(rt)};'
            return f'recomp_special2(c, 0x{pc:08x}u, 0x{w:08x}u);'
        if op == 0x10:
            self.stats['cop0'] += 1
            return f'recomp_cop0(c, 0x{pc:08x}u, 0x{w:08x}u);'
        raise Unsupported(f'opcode {op:#x}')

    def cop1(self, w):
        fmt, ft, fs, fd, fn = (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31, (w >> 6) & 31, w & 63
        if fmt == 0x00:
            return setr(ft, f'c->f[{fs}].u')                   # mfc1
        if fmt == 0x02:
            return setr(ft, f'recomp_cfc1(c, {fs})')           # cfc1
        if fmt == 0x04:
            return f'c->f[{fs}].u = {R(ft)};'                  # mtc1
        if fmt == 0x06:
            return f'recomp_ctc1(c, {fs}, {R(ft)});'
        if fmt == 0x10:                                        # .s
            F = lambda n: f'c->f[{n}].f'
            if fn == 0x00:
                return f'{F(fd)} = {F(fs)} + {F(ft)};'
            if fn == 0x01:
                return f'{F(fd)} = {F(fs)} - {F(ft)};'
            if fn == 0x02:
                return f'{F(fd)} = {F(fs)} * {F(ft)};'
            if fn == 0x03:
                return f'{F(fd)} = {F(fs)} / {F(ft)};'
            if fn == 0x04:
                return f'{F(fd)} = sqrtf({F(fs)});'
            if fn == 0x05:
                return f'{F(fd)} = fabsf({F(fs)});'
            if fn == 0x06:
                return f'c->f[{fd}].u = c->f[{fs}].u;'
            if fn == 0x07:
                return f'{F(fd)} = -{F(fs)};'
            if fn in (0x0C, 0x0D, 0x0E, 0x0F):
                mode = {0x0C: 'round', 0x0D: 'trunc', 0x0E: 'ceil', 0x0F: 'floor'}[fn]
                return f'c->f[{fd}].u = (uint32_t)cvt_w_{mode}({F(fs)});'
            if fn == 0x24:
                return f'c->f[{fd}].u = (uint32_t)cvt_w_cur(c, {F(fs)});'
            if fn >= 0x30:
                return f'c->fcc = fcmp(c->f[{fs}].f, c->f[{ft}].f, {fn & 15});'
            raise Unsupported(f'cop1.s fn {fn:#x}')
        if fmt == 0x14 and fn == 0x20:                         # cvt.s.w
            return f'c->f[{fd}].f = (float)(int32_t)c->f[{fs}].u;'
        raise Unsupported(f'cop1 fmt {fmt:#x} fn {fn:#x}')

    # ------------------------------------------------------------ control flow
    def branch_cond(self, w):
        """Return (C condition, likely) for a conditional branch, or None."""
        op = w >> 26
        rs, rt = (w >> 21) & 31, (w >> 16) & 31
        if op in (0x04, 0x14):
            return f'{R(rs)} == {R(rt)}', op == 0x14
        if op in (0x05, 0x15):
            return f'{R(rs)} != {R(rt)}', op == 0x15
        if op in (0x06, 0x16):
            return f'{S(rs)} <= 0', op == 0x16
        if op in (0x07, 0x17):
            return f'{S(rs)} > 0', op == 0x17
        if op == 0x01:
            if rt in (0x00, 0x02, 0x10, 0x12):
                return f'{S(rs)} < 0', rt in (0x02, 0x12)
            if rt in (0x01, 0x03, 0x11, 0x13):
                return f'{S(rs)} >= 0', rt in (0x03, 0x13)
        if op == 0x11 and (w >> 21) & 31 == 0x08:              # bc1f/bc1t(l)
            nd, tf = (w >> 17) & 1, (w >> 16) & 1
            return ('c->fcc' if tf else '!c->fcc'), bool(nd)
        if op == 0x12 and (w >> 21) & 31 == 0x08:              # bvf/bvt (VFPU cc)
            imm3, tf, nd = (w >> 18) & 7, (w >> 16) & 1, (w >> 17) & 1
            return (f'{"" if tf else "!"}vfpu_cc(c, {imm3})'), bool(nd)
        return None

    def is_link_branch(self, w):
        return w >> 26 == 0x01 and ((w >> 16) & 31) in (0x10, 0x11, 0x12, 0x13)

    def prepass_labels(self):
        """Every in-cluster branch target must be known before emitting."""
        for f in self.members:
            for pc in range(f.start, f.end, 4):
                w = self.word(pc)
                tgt = None
                if self.branch_cond(w) is not None and not self.is_link_branch(w):
                    tgt = (pc + 4 + (s16(w & 0xFFFF) << 2)) & 0xFFFFFFFF
                elif w >> 26 == 2:
                    tgt = (pc & 0xF0000000) | ((w & 0x03FFFFFF) << 2)
                if tgt is not None and self.in_cluster(tgt):
                    self.labels.add(tgt)
        if len(self.members) > 1 or self.entries != {self.f.start}:
            self.labels |= self.entries

    def gen_member(self, f):
        self.f = f
        body = []
        pc = f.start
        last_flow_ends = False
        while pc < f.end:
            w = self.word(pc)
            op = w >> 26
            stmt = None
            delay = None
            ends = False
            try:
                bc = self.branch_cond(w)
                if bc is not None:
                    cond, likely = bc
                    tgt = (pc + 4 + (s16(w & 0xFFFF) << 2)) & 0xFFFFFFFF
                    dslot = self.slot(pc + 4)
                    link = f'c->r[31] = 0x{pc + 8:08x}u; ' if self.is_link_branch(w) else ''
                    if link:                                    # bltzal & co: conditional call
                        stmt = (f'{{ int t = ({cond}); {link}{dslot} if (t) {{ {self.callee(tgt)} {self.chk(pc + 8)} }} }}')
                    elif likely:
                        stmt = f'if ({cond}) {{ {dslot} {self.goto(tgt)} }}'
                    else:
                        stmt = f'{{ int t = ({cond}); {dslot} if (t) {self.goto(tgt)} }}'
                    delay = pc + 4
                    ends = cond in ('0u == 0u', '0 >= 0') and not likely and not link
                elif op == 0x02:                                # j
                    tgt = (pc & 0xF0000000) | ((w & 0x03FFFFFF) << 2)
                    stmt = f'{self.slot(pc + 4)} {self.goto(tgt)}'
                    delay, ends = pc + 4, True
                elif op == 0x03:                                # jal
                    tgt = (pc & 0xF0000000) | ((w & 0x03FFFFFF) << 2)
                    if self.multi and self.in_cluster(tgt) and pc + 8 < f.end:
                        # hand-written asm calls helpers that share its code and keep
                        # ra in other registers: model the call as the CPU does
                        self.labels |= {tgt, pc + 8}
                        self.ret_sites.add(pc + 8)
                        stmt = f'c->r[31] = 0x{pc + 8:08x}u; {self.slot(pc + 4)} goto L_{tgt:08x};'
                    else:
                        stmt = f'c->r[31] = 0x{pc + 8:08x}u; {self.slot(pc + 4)} {self.callee(tgt)} {self.chk(pc + 8)}'
                    delay = pc + 4
                elif op == 0 and (w & 63) == 0x08:              # jr
                    rs = (w >> 21) & 31
                    if rs == 31 and self.multi:
                        stmt = f'{{ uint32_t t = c->r[31]; {self.slot(pc + 4)} @@RET@@ c->ret_to = t; return; }}'
                    elif rs == 31:
                        stmt = f'{{ uint32_t t = c->r[31]; {self.slot(pc + 4)} c->ret_to = t; return; }}'
                    else:
                        tl = sorted(set(self.jr_tables.get(pc, [])))
                        cases = ''.join(f'case 0x{t:08x}u: goto L_{t:08x}; ' for t in tl)
                        self.labels |= set(tl)
                        stmt = (f'{{ uint32_t t = {R(rs)}; {self.slot(pc + 4)} {"@@RET@@ " if self.multi else ""}switch (t) {{ {cases}'
                                f'default: if (t == entry_ra) {{ c->ret_to = t; return; }} recomp_call_indirect(c, t); return; }} }}')
                        self.uses_entry_ra = True
                    delay, ends = pc + 4, True
                elif op == 0 and (w & 63) == 0x09:              # jalr
                    rs, rd = (w >> 21) & 31, (w >> 11) & 31
                    stmt = (f'{{ uint32_t t = {R(rs)}; {setr(rd, f"0x{pc + 8:08x}u")} {self.slot(pc + 4)} '
                            f'recomp_call_indirect(c, t); {self.chk(pc + 8)} }}')
                    delay = pc + 4
                else:
                    stmt = self.simple(pc, w)
            except Unsupported as e:
                self.stats['unsupported'] += 1
                self.stats.setdefault('unsupported_kinds', {}).setdefault(str(e), 0)
                self.stats['unsupported_kinds'][str(e)] += 1
                stmt = f'recomp_unhandled(c, 0x{pc:08x}u, 0x{w:08x}u);'
            body.append((pc, stmt))
            last_flow_ends = ends
            if delay is not None:
                if delay in self.labels and delay < f.end:
                    body.append((None, f'goto L_{delay + 4:08x};'))
                    self.labels.add(delay + 4)
                    body.append((delay, self.slot(delay)))
                pc = delay + 4
            else:
                pc += 4
        end_label = f.end in self.labels and not self.in_cluster(f.end)
        if last_flow_ends and not end_label:
            tail = ''
        elif self.in_cluster(f.end):                            # falls into next cluster member
            self.labels.add(f.end)
            tail = f'goto L_{f.end:08x};'
        elif f.end in self.starts:                              # falls into the next function
            tail = f'{self.callee(f.end)} return;'
        else:
            tail = 'return;'
        return body, end_label, tail

    def gen(self):
        self.prepass_labels()
        single = len(self.members) == 1 and self.entries == {self.members[0].start}
        self.multi = not single
        self.ret_sites = set()
        parts = [(f, *self.gen_member(f)) for f in self.members]
        rcases = ''.join(f'case 0x{r:08x}u: goto L_{r:08x}; ' for r in sorted(self.ret_sites))
        ret = f'switch (t) {{ {rcases}default: break; }}' if rcases else ''
        parts = [(f, [(a, st.replace('@@RET@@', ret) if st else st) for a, st in body],
                  el, tail) for f, body, el, tail in parts]
        name = f'f_{self.members[0].start:08x}' if single else f'cl_{self.members[0].start:08x}'
        lines = [f'void {name}(Ctx *c) {{' if single else f'static void {name}(Ctx *c, uint32_t entry) {{']
        if getattr(self, 'uses_entry_ra', False):
            # hand-written code may keep its return address in another register
            # (e.g. mthi ra ... mfhi t; jr t): a jr to the caller's ra is a return
            lines.append('    const uint32_t entry_ra = c->r[31];')
        if not single:
            cases = ''.join(f'case 0x{e:08x}u: goto L_{e:08x}; ' for e in sorted(self.entries))
            lines.append(f'    switch (entry) {{ {cases}default: recomp_bad_call(c, entry); return; }}')
        for f, body, end_label, tail in parts:
            for a, s in body:
                if a is not None and a in self.labels:
                    lines.append(f'L_{a:08x}:;')
                if s:
                    lines.append('    ' + s)
            if end_label:
                lines.append(f'L_{f.end:08x}:;')
            if tail:
                lines.append('    ' + tail)
        lines.append('}')
        if not single:
            for e in sorted(self.entries):
                lines.append(f'void f_{e:08x}(Ctx *c) {{ {name}(c, 0x{e:08x}u); }}')
        return '\n'.join(lines)

    def slot(self, a):
        """Translate the delay-slot instruction at a."""
        if a >= self.f.end + 4:
            return ''
        w = self.word(a)
        if self.branch_cond(w) is not None or w >> 26 in (2, 3) or (w >> 26 == 0 and (w & 63) in (8, 9)):
            self.stats['branch_in_delay'] += 1
            return f'recomp_unhandled(c, 0x{a:08x}u, 0x{w:08x}u);'
        try:
            return self.simple(a, w)
        except Unsupported as e:
            self.stats['unsupported'] += 1
            return f'recomp_unhandled(c, 0x{a:08x}u, 0x{w:08x}u);'
