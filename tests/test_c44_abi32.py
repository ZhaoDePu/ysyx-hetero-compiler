from hashlib import sha256
import struct
import unittest

from tools.c43.abi import compile_program, unpack_program
from tools.c44.aux_dir import make, validate, AUX_MAGIC, DN_BYTES, CONV_BYTES
from tools.c44.binding import compose
from tools.c44.fixtures import layer_program
from test_c42_gen3 import example_manifest


class ABI32(unittest.TestCase):
    def test_aux_geometry(self):
        desc={}
        data=bytearray()
        pattern=["linear_attention"]*3+["full_attention"]
        def tensor(name,size):
            desc["model.language_model."+name]={"offset":len(data),"bytes":size}
            data.extend(bytes(size))
        for i in range(24):
            base=f"layers.{i}."
            tensor(base+"input_layernorm.weight",4096)
            tensor(base+"post_attention_layernorm.weight",4096)
            if i%4!=3:
                for name,size in (("A_log",64),("dt_bias",64),("conv1d.weight",98304),("norm.weight",512)):
                    tensor(base+"linear_attn."+name,size)
            else:
                tensor(base+"self_attn.q_norm.weight",1024)
                tensor(base+"self_attn.k_norm.weight",1024)
        tensor("norm.weight",4096)
        cfg={"text_config":{
            "hidden_size":1024,"intermediate_size":3584,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":256,"linear_num_value_heads":16,
            "num_hidden_layers":24,"linear_conv_kernel_dim":4,"layer_types":pattern*6,
            "rms_norm_eps":1e-6,"rope_parameters":{"partial_rotary_factor":.25,"rope_theta":10000000}}}
        meta={"aux":desc,"files":{"aux.bin":{"sha256":sha256(data).hexdigest()}}}
        blob,info=make(cfg,meta,data,128)
        self.assertEqual(struct.unpack_from("<Q",blob)[0],AUX_MAGIC)
        self.assertEqual(info["layers"][1][7],DN_BYTES+CONV_BYTES)
        self.assertEqual(info["layers"][7][9],128*1088)
        self.assertEqual(struct.unpack_from("<f",blob,info["layers"][0][1])[0],1.0)
        self.assertEqual(info["layers"][24][0],2)
        corrupt=bytearray(blob)
        corrupt[64]^=1
        with self.assertRaisesRegex(ValueError,"directory"):
            validate(corrupt,info)

    def test_binding_and_isolated_replay(self):
        p,_=compile_program(example_manifest(),dual=False,m=1)
        for kind in (0,3,255):
            sub=layer_program(p,kind,1)
            _,ops,_=unpack_program(sub)
            self.assertEqual(ops[0].waits,0)
            self.assertTrue(all(op.layer==kind for op in ops[:-1]))
            self.assertEqual(ops[-1].prefix,1)
        image=compose(p,b"\x73\x00\x10\x00")
        self.assertEqual(len(image),16384)
        binding=struct.unpack_from("<18I",image,0x3b00)
        self.assertEqual(binding[:7],(0x32424e47,0xa0000000,0xa0000010,0xa0000014,0xa0000010,
                                     0xa0000100,0x30002))
        self.assertEqual(binding[9:],(0,)*9)
