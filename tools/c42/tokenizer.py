"""Read the official NFC/ByteLevel BPE locally using its own Unicode split regex."""
import ctypes as ct
import json
import unicodedata

from tools.c11_qwen_tokenizer import bytes_to_chars


class Tokenizer:
    def __init__(self, path):
        doc=json.loads(path.read_bytes())
        split,byte=doc["pre_tokenizer"]["pretokenizers"]
        if (doc["normalizer"]!={"type":"NFC"} or split["behavior"]!="Isolated"
            or split["invert"] or byte["use_regex"] or byte["add_prefix_space"]
            or doc["model"]["type"]!="BPE"):
            raise ValueError("unexpected Qwen BPE configuration")
        self.tokens=doc["model"]["vocab"]
        self.special={x["content"]:x["id"] for x in doc["added_tokens"]}
        self.rank={tuple(p.split(" ") if isinstance(p,str) else p):i
                   for i,p in enumerate(doc["model"]["merges"])}
        self.chars=bytes_to_chars()
        self.lib=ct.CDLL("libpcre2-8.so.0")
        v=ct.c_void_p; n=ct.c_size_t
        args={
            "compile":([ct.c_char_p,n,ct.c_uint,ct.POINTER(ct.c_int),ct.POINTER(n),v],v),
            "match_data_create_from_pattern":([v,v],v),"match":([v,ct.c_char_p,n,n,ct.c_uint,v,v],ct.c_int),
            "get_ovector_pointer":([v],ct.POINTER(n)),"match_data_free":([v],None),
            "code_free":([v],None),
        }
        for name,(ar,ret) in args.items():
            f=getattr(self.lib,"pcre2_"+name+"_8")
            f.argtypes=ar; f.restype=ret
        pat=split["pattern"]["Regex"].encode()
        err=ct.c_int(); at=n()
        self.re=self.lib.pcre2_compile_8(pat,len(pat),0x00080000,ct.byref(err),ct.byref(at),None)
        if not self.re:
            raise ValueError(f"bad official regex at {at.value}: {err.value}")
        self.match=self.lib.pcre2_match_data_create_from_pattern_8(self.re,None)
        if not self.match:
            self.close()
            raise MemoryError("unable to allocate tokenizer match data")

    def close(self):
        self.lib.pcre2_match_data_free_8(self.match)
        self.lib.pcre2_code_free_8(self.re)
        self.match=self.re=None

    def plain(self,text):
        text=unicodedata.normalize("NFC",text).encode("utf-8")
        start=0
        result=[]
        while start<len(text):
            if self.lib.pcre2_match_8(self.re,text,len(text),start,0,self.match,None)<1:
                raise ValueError(f"official split left unmatched text at byte {start}")
            left,right=self.lib.pcre2_get_ovector_pointer_8(self.match)[:2]
            if left!=start or right<=left:
                raise ValueError("tokenizer split gap")
            atoms=[self.chars[x] for x in text[left:right]]
            while len(atoms)>1:
                rank,at=min((self.rank.get(pair,1<<32),i)
                            for i,pair in enumerate(zip(atoms,atoms[1:])))
                if rank==1<<32:
                    break
                atoms[at:at+2]=[atoms[at]+atoms[at+1]]
            result.extend(self.tokens[x] for x in atoms)
            start=right
        return result

    def prompt(self,question):
        return ([self.special["<|im_start|>"]]+self.plain("user\n"+question)
                +[self.special["<|im_end|>"]]+self.plain("\n")+[self.special["<|im_start|>"]]
                +self.plain("assistant\n")+[self.special["<think>"]]+self.plain("\n\n")
                +[self.special["</think>"]]+self.plain("\n\n"))
