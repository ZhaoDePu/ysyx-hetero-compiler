"""Read, validate and optionally replay C28 cases using the P2B mapped loader."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def digest(data):
    return hashlib.sha256(data).hexdigest()


def order(p):
    for prefix,index in (("step1",1),("step2",2),("tc-",3),("vc-",4)):
        if p.name.startswith(prefix):
            return index,p.name
    if p.name in {"real-q35-tc-qkv","real-q35-vc-dn-row"}:
        return 5,p.name
    return 6,p.name


def load_case(case):
    m=json.loads((case/"case.json").read_text())
    if (m["ddr_base"],m["ddr_aperture_bytes"])!=("0x800000000",262144):
        raise ValueError("unexpected P2B aperture")
    payload=(case/"ddr_input.bin").read_bytes()
    inputs=bytearray(m["ddr_aperture_bytes"])
    cursor=0
    ddr_tail=0
    for row in m["ddr_writes"]:
        off,n,j=(row[k] for k in ("offset","bytes","payload_offset"))
        if off<ddr_tail or cursor!=j or n<=0 or (off|n)%64 or off+n>len(inputs) or j+n>len(payload):
            raise ValueError("invalid sparse DDR write")
        inputs[off:off+n]=payload[j:j+n]
        cursor=j+n
        ddr_tail=off+n
    if cursor!=len(payload):
        raise ValueError("unreferenced DDR input bytes")
    gold=(case/"ddr_golden.bin").read_bytes()
    cursor=0
    for row in m["ddr_outputs"]:
        off,n=row["offset"],row["bytes"]
        if off<0 or n<=0 or (off|n)%64 or off+n>len(inputs) or cursor+n>len(gold):
            raise ValueError("invalid DDR oracle extent")
        blob=gold[cursor:cursor+n]
        if digest(blob)!=row["sha256"]:
            raise ValueError("DDR output SHA-256 mismatch")
        inputs[off:off+n]=blob
        cursor+=n
    if cursor!=len(gold) or digest(inputs)!=m["ddr_final_sha256"]:
        raise ValueError("expected DDR aperture SHA-256 mismatch")
    inputs[:]=bytes(len(inputs))
    for row in m["ddr_writes"]:
        off,n,j=(row[k] for k in ("offset","bytes","payload_offset"))
        inputs[off:off+n]=payload[j:j+n]
    for file,expected in ((case/"npc.bin","npc_sha256"),(case/"vc.bin","vc_sha256"),
                          (case/"ddr_input.bin","ddr_input_sha256"),(case/"ddr_golden.bin","ddr_golden_sha256")):
        if digest(file.read_bytes())!=m[expected]:
            raise ValueError(f"{file}: hash mismatch")
    return m,inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--case")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--loader",type=Path)
    p.add_argument("--mmio-device")
    p.add_argument("--mmio-offset",default="0")
    p.add_argument("--ddr-device")
    p.add_argument("--ddr-offset")
    p.add_argument("--out",type=Path)
    p.add_argument("--serial",action="store_true")
    p.add_argument("--clock-mhz",type=float,default=200.)
    a=p.parse_args()
    if a.execute and not all((a.loader,a.mmio_device,a.ddr_device,a.ddr_offset,a.out)):
        p.error("explicit loader, P2B MMIO and reserved uncached DDR mappings, and output are required")
    if not 0<a.clock_mhz<=1000:
        p.error("invalid Tile frequency")
    cases=[v for v in sorted(a.directory.iterdir(),key=order) if (v/"case.json").exists()]
    if a.case:
        if not re.fullmatch(r"[A-Za-z0-9._-]+",a.case):
            p.error("invalid case name")
        cases=[v for v in cases if v.name==a.case]
    if not cases:
        p.error("no matching case")
    if a.execute:
        a.out.mkdir()
    for case in cases:
        m,inputs=load_case(case)
        result={"case":case.name,"verified":True}
        if a.execute:
            init=a.out/f"{case.name}.input.bin"
            dump=a.out/f"{case.name}.dump.bin"
            init.write_bytes(inputs)
            args=[str(a.loader.resolve()),a.mmio_device,a.mmio_offset,a.ddr_device,a.ddr_offset,
                  str(init),str(case/"npc.bin"),str(case/"vc.bin"),str(dump),str(int(a.serial))]
            result.update(json.loads(subprocess.check_output(args)))
            bytes_=sum(x["size"] for job in m["jobs"] for x in job["accesses"] if x["space"]=="ddr")
            if result["cycles"] and bytes_:
                result["payload_GBs_including_start"]=bytes_*a.clock_mhz/1000/result["cycles"]
            data=dump.read_bytes()
            for row in m["ddr_outputs"]:
                off,n=row["offset"],row["bytes"]
                if digest(data[off:off+n])!=row["sha256"]:
                    raise ValueError(f"{case.name}: failed DDR output at offset {off:#x}")
            if digest(data)!=m["ddr_final_sha256"]:
                raise ValueError(f"{case.name}: failed DDR aperture hash")
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
