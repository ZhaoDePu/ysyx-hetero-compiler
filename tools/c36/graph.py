"""Stage-local descriptors and expected write sizes over one resident native weight pool."""
import ctypes as ct
import numpy as np

from tools.c30.schedule import tc, transfer
from tools.c32.g64_tile import CFG, TC_OUT, WEIGHT
from tools.c33.quant_case import DDR
from tools.c35.records import ReplayGraph
from tools.c36.pool import HIGH_SIZE, align


class StageGraph(ReplayGraph):
    aperture = HIGH_SIZE

    def __init__(self, raw, pool, pcs, *, wide_projection=None):
        super().__init__(raw, pool.scratch)
        self.pool = pool
        self.pcs = pcs
        self.wide_projection = wide_projection
        self.wide = []

    def external(self, data, alignment=64):
        start = align(self.pool.constants+len(self.init),alignment)
        if start+len(data) > self.pool.scratch:
            raise ValueError("stage constants overlap reusable scratch")
        self.init.extend(bytes(start-self.pool.constants-len(self.init)))
        self.init.extend(data)
        return start

    def weight_load(self,name,addr,pitch,groups):
        return transfer(name,0,addr,WEIGHT,pitch).descriptor

    def project(self, name, image, row, x, act, cast_entry):
        offset, size, n, k, group, fmt = row
        groups, tiles = k//64, n//32
        pitch = groups*1152
        if (n % 32 or k % 64 or (group,fmt)!=(64,2) or size!=pitch*tiles
                or not 0 < offset < offset+size <= self.pool.weights):
            raise ValueError("invalid native projection in C31L")
        image.seek(offset)
        weight = image.read(size)
        if len(weight)!=size:
            raise ValueError("short native projection")
        raw = np.empty(n,"<i4")
        self.raw(ct.create_string_buffer(weight),n,k,64,x.ctypes.data,raw.ctypes.data)
        lo, hi = int(raw.min()), int(raw.max())
        wide = name == self.wide_projection or lo < -(1<<22) or hi >= 1<<22
        if wide:
            if "wide" not in self.pcs:
                raise ValueError(f"{name} exceeds the fast cast at {lo}, {hi}")
            cast_entry = self.pcs["wide"]
            self.wide.append(name)
        self.mail.extend(raw[::32].tobytes())
        gold = raw.astype("<f4")*np.float32(2**-16)
        dest = self.output(gold.tobytes())
        self.stages.append(dict(name=name,output_channels=n,tiles=tiles,native_ddr=offset,
                                output_ddr=dest,s32_min=lo,s32_max=hi,wide=wide))
        job = tc(name,1,64,groups,dict(weight=[WEIGHT,WEIGHT+pitch],
            configuration=[CFG,CFG+groups*192],b0_stride_lines=18,b1_stride_lines=18),TC_OUT).descriptor
        job = (job & ~(((1<<22)-1)<<22)) | act<<22
        for first in range(0,tiles,252):
            count=min(252,tiles-first)
            addr=DDR+offset+first*pitch
            ld=self.weight_load(name,addr,pitch,groups)
            cfg=transfer(name,1,addr+1024,CFG,128,groups,1152,192).descriptor
            self.stepped(count,pitch,ld,cfg,3,job)
            self.vc(cast_entry,count,TC_OUT,10,2)
            self.vc(cast_entry,count,TC_OUT+64,10,2)
            self.sync(16)
            self.tma(2,dest+first*128,TC_OUT,128,count,128,256)
            self.sync(4)
        return dest, gold
