"""Replay two adjacent full DeltaNet layers with live hidden-state forwarding."""
import argparse
from pathlib import Path

from tools.c33.quant_case import fixture
from tools.c34.delta import DeltaLayer
from tools.c34.layers import data
from tools.c35.records import APERTURE, ReplayGraph


class DeltaPairLayer(DeltaLayer):
    aperture = APERTURE


def build(table, weights, first, second, native, wave2, obj, out):
    stages = [DeltaPairLayer(table, weights, trace, native, wave2, layer=i)
              for i, trace in enumerate((first,second))]
    if (stages[0].code != stages[1].code or
            data(stages[0].x["layer_out"]) != data(stages[1].x["layer_input"])):
        raise ValueError("DeltaNet chain does not match the real Wave2 trace")
    g = ReplayGraph(stages[0].g.raw, 0x6000000)
    current = None
    layer_outputs = []
    for layer in stages:
        layer.g = g
        current, conv, dn = layer.run_layer(current)
        layer_outputs.append(dict(hidden_ddr=current, hidden_bytes=4096, conv_ddr=conv,
                                  conv_bytes=73728, dn_ddr=dn, dn_bytes=1048576))
    fixture(out,g.image(obj),stages[0].code,bytes(g.init),bytes(g.gold),g.counts,
            output_offset=g.result,mailbox=bytes(g.mail),scope="complete DeltaNet L0 → L1 live hidden chain",
            layers=layer_outputs, final_ddr=current,final_bytes=4096)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("table","weights","first","second","native","wave2","obj","out"):
        p.add_argument(name,type=Path)
    build(**vars(p.parse_args()))


if __name__=="__main__":
    main()
