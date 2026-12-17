"""Neighborhood masks and counts on an NVIDIA card (compute capability 8.0 or higher).

Uses the CUDA driver through ctypes, so no CUDA toolkit or compiler is needed. All counts are
integers and equal those of ranking.blocks; see tests/test_ndnit.py.
"""
import ctypes as ct
import sys
from contextlib import ExitStack
from functools import lru_cache

import numpy as np

# PTX 8.0: one warp per packed word or per (feature pair, sample).
# Counts stay integer; the host uses the original float64 entropy/greedy code.
_PTX = b"""
.version 8.0
.target sm_80
.address_size 64
.visible .entry masks(.param .u64 A, .param .u64 B, .param .u64 M, .param .u32 NA, .param .u32 NB, .param .u32 W, .param .u32 NW, .param .f64 R) {
    .reg .b64 %x<8>;
    .reg .b32 %r<21>;
    .reg .f64 %d<6>;
    .reg .pred %p<6>;
    ld.param.u64 %x0,[A];
    ld.param.u64 %x1,[B];
    ld.param.u64 %x2,[M];
    ld.param.u32 %r0,[NA];
    ld.param.u32 %r1,[NB];
    ld.param.u32 %r2,[W];
    ld.param.u32 %r3,[NW];
    ld.param.f64 %d0,[R];
    mov.u32 %r4,%tid.x;
    mov.u32 %r5,%ctaid.x;
    mov.u32 %r6,%ntid.x;
    mad.lo.u32 %r7,%r5,%r6,%r4;
    shr.u32 %r8,%r7,5;
    setp.ge.u32 %p0,%r8,%r3;
    @%p0 bra FIN;
    and.b32 %r9,%r7,31;
    div.u32 %r10,%r8,%r2;
    rem.u32 %r11,%r8,%r2;
    div.u32 %r12,%r10,%r0;
    mad.lo.u32 %r13,%r11,32,%r9;
    mad.lo.u32 %r14,%r12,%r1,%r13;
    setp.lt.u32 %p1,%r13,%r1;
    mul.wide.u32 %x3,%r10,8;
    add.u64 %x3,%x3,%x0;
    mul.wide.u32 %x4,%r14,8;
    add.u64 %x4,%x4,%x1;
    ld.global.f64 %d1,[%x3];
    mov.f64 %d2,0d0000000000000000;
    @%p1 ld.global.f64 %d2,[%x4];
    sub.rn.f64 %d3,%d1,%d2;
    abs.f64 %d3,%d3;
    setp.le.f64 %p2,%d3,%d0;
    and.pred %p3,%p1,%p2;
    vote.sync.ballot.b32 %r15,%p3,0xffffffff;
    // Match numpy.packbits (big endian bit order within a byte).
    brev.b32 %r16,%r15;
    prmt.b32 %r15,%r16,%r16,0x0123;
    mul.wide.u32 %x5,%r8,4;
    add.u64 %x5,%x5,%x2;
    setp.eq.u32 %p4,%r9,0;
    @%p4 st.global.u32 [%x5],%r15;
FIN: ret;
}
.visible .entry intersect(.param .u64 M, .param .u64 P, .param .u64 O, .param .u32 NA, .param .u32 W, .param .u32 Q) {
    .reg .b64 %x<11>;
    .reg .b32 %r<32>;
    .reg .pred %p<5>;
    ld.param.u64 %x0,[M];
    ld.param.u64 %x1,[P];
    ld.param.u64 %x2,[O];
    ld.param.u32 %r0,[NA];
    ld.param.u32 %r1,[W];
    ld.param.u32 %r2,[Q];
    mov.u32 %r3,%tid.x;
    mov.u32 %r4,%ctaid.x;
    mov.u32 %r5,%ntid.x;
    mad.lo.u32 %r6,%r4,%r5,%r3;
    shr.u32 %r7,%r6,5;
    setp.ge.u32 %p0,%r7,%r2;
    @%p0 bra FIN;
    div.u32 %r8,%r7,%r0;
    rem.u32 %r9,%r7,%r0;
    and.b32 %r10,%r6,31;
    mul.wide.u32 %x3,%r8,8;
    add.u64 %x3,%x3,%x1;
    ld.global.v2.u32 {%r11,%r12},[%x3];
    mad.lo.u32 %r13,%r11,%r0,%r9;
    mad.lo.u32 %r14,%r12,%r0,%r9;
    mad.lo.u32 %r15,%r13,%r1,%r10;
    mad.lo.u32 %r16,%r14,%r1,%r10;
    mul.wide.u32 %x4,%r15,4;
    mul.wide.u32 %x5,%r16,4;
    add.u64 %x4,%x4,%x0;
    add.u64 %x5,%x5,%x0;
    mov.u32 %r17,0;
    mov.u32 %r18,%r10;
LOOP:
    setp.ge.u32 %p1,%r18,%r1;
    @%p1 bra REDUCE;
    ld.global.u32 %r19,[%x4];
    ld.global.u32 %r20,[%x5];
    and.b32 %r21,%r19,%r20;
    popc.b32 %r22,%r21;
    add.u32 %r17,%r17,%r22;
    add.u32 %r18,%r18,32;
    add.u64 %x4,%x4,128;
    add.u64 %x5,%x5,128;
    bra LOOP;
REDUCE:
    redux.sync.add.u32 %r23,%r17,0xffffffff;
    mul.wide.u32 %x6,%r7,4;
    add.u64 %x6,%x6,%x2;
    setp.eq.u32 %p2,%r10,0;
    @%p2 st.global.u32 [%x6],%r23;
FIN: ret;
}
"""
_ptr = ct.c_void_p
_u32 = ct.c_uint32


class _Driver:
    def __init__(self):
        self.dll = ct.WinDLL('nvcuda.dll') if sys.platform == 'win32' else ct.CDLL('libcuda.so.1')
        self.call('cuInit', 0)
        self.ctx = _ptr()
        self.call('cuDevicePrimaryCtxRetain', ct.byref(self.ctx), 0)
        self.call('cuCtxSetCurrent', self.ctx)
        self.module = _ptr()
        self.call('cuModuleLoadData', ct.byref(self.module), _PTX)
        self.kernels = {}
        for name in ['masks', 'intersect']:
            fn = _ptr()
            self.call('cuModuleGetFunction', ct.byref(fn), self.module, name.encode())
            self.kernels[name] = fn
        name = ct.create_string_buffer(128)
        self.call('cuDeviceGetName', name, len(name), 0)
        self.name = name.value.decode('utf-8')

    def call(self, name, *args):
        code = getattr(self.dll, name)(*args)
        if code:
            err = ct.c_char_p()
            self.dll.cuGetErrorString(code, ct.byref(err))
            raise RuntimeError(f'{name}: CUDA {code}: {err.value}')

    def alloc(self, stack, size):
        buf = _ptr()
        self.call('cuMemAlloc_v2', ct.byref(buf), ct.c_size_t(size))
        stack.callback(self.call, 'cuMemFree_v2', buf)
        return buf

    def upload(self, stack, a):
        buf = self.alloc(stack, a.nbytes)
        self.call('cuMemcpyHtoD_v2', buf, _ptr(a.ctypes.data), ct.c_size_t(a.nbytes))
        return buf

    def fetch(self, out, buf):
        self.call('cuMemcpyDtoH_v2', _ptr(out.ctypes.data), buf, ct.c_size_t(out.nbytes))

    def launch(self, name, nwarps, *args):
        if not (0 < nwarps < 2**27):
            raise ValueError(f'CUDA warp count out of range: {nwarps}')
        argv = (_ptr * len(args))(*(ct.addressof(arg) for arg in args))
        self.call('cuLaunchKernel', self.kernels[name], (nwarps + 7) // 8, 1, 1,
                  256, 1, 1, 0, _ptr(), argv, _ptr())


@lru_cache(maxsize=1)
def device():
    return _Driver()


def available():
    try:
        device()
        return True
    except (OSError, RuntimeError):
        return False


def blocks(groups, radius):
    """Same result as ranking.blocks."""
    if len(groups) != 2 or min(map(len, groups)) < 1:
        raise ValueError('Both classes must be present')
    gpu = device()
    gpu.call('cuCtxSetCurrent', gpu.ctx)
    d = groups[0].shape[1]
    pairs = np.ascontiguousarray(np.stack(np.tril_indices(d), axis=1), np.uint32)
    counts = [[None, None], [None, None]]
    masks = [None, None]
    with ExitStack() as outer:
        data = [gpu.upload(outer, np.ascontiguousarray(x.T, dtype=np.float64)) for x in groups]
        for k, a in enumerate(groups):
            na = len(a)
            for j, b in enumerate(groups):
                nb = len(b)
                words = 2 * ((nb + 63) // 64)
                nw = d * na * words
                with ExitStack() as stack:
                    mask = gpu.alloc(stack, nw * 4)
                    # The kernel index has 32 bits, so large masks are built in groups of columns.
                    per = na * words
                    step = max(1, 2**26 // per)
                    for c in range(0, d, step):
                        n = min(step, d - c) * per
                        gpu.launch('masks', n, _ptr(data[k].value + c*na*8),
                                   _ptr(data[j].value + c*nb*8), _ptr(mask.value + c*per*4),
                                   _u32(na), _u32(nb), _u32(words), _u32(n), ct.c_double(radius))
                    if j != k:
                        masks[k] = np.empty((d, na, words // 2), dtype=np.uint64)
                        gpu.fetch(masks[k], mask)
                    arr = np.empty((len(pairs), na), dtype=np.int32)
                    # Bound each launch and temporary buffer on display GPUs.
                    batch = 256
                    dst = gpu.alloc(stack, batch * na * 4)
                    for offset in range(0, len(pairs), batch):
                        with ExitStack() as part:
                            pp = gpu.upload(part, pairs[offset:offset+batch])
                            chunk = arr[offset:offset+batch]
                            gpu.launch('intersect', chunk.size, mask, pp, dst,
                                       _u32(na), _u32(words), _u32(chunk.size))
                            gpu.fetch(chunk, dst)
                    counts[k][j] = arr
    return counts, masks
