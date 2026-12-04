"""C36 shared DDR pool ABI. Offsets are independent of the DDR physical window."""
from dataclasses import dataclass

MIB = 1 << 20
LOW_LIMIT = 496 * MIB
LOW_SIZE = 512 * MIB
HIGH_SIZE = 1536 * MIB
KV = 1088
KV_CHUNK = 15
KV_HEAD_FLOAT = 1024
INLINE_HISTORY = 8
PAGE = 4096


def align(n, multiple=PAGE):
    return (n+multiple-1)//multiple*multiple


@dataclass(frozen=True)
class Pool:
    weights: int
    context: int
    hidden_bytes: int = 4096
    heads: int = 16

    def __post_init__(self):
        if (self.weights <= 0 or self.weights % 64 or not 1 <= self.context <= (128 if self.hidden_bytes == 4096 else 512)
                or not 0 < self.hidden_bytes <= 8192 or not 0 < self.heads <= 32
                or self.peak > (LOW_LIMIT if self.hidden_bytes == 4096 else HIGH_SIZE)):
            raise ValueError("model exceeds the C36 board pool")

    @property
    def hidden(self):
        return align(self.weights)

    @property
    def dn_bytes(self):
        return self.heads * 128 * 128 * 4

    @property
    def conv_bytes(self):
        return self.heads * 128 * 3 * 3 * 4

    @property
    def state(self):
        return align(self.hidden + self.hidden_bytes)

    def dn(self, bank, layer):
        if bank not in (0,1) or not 0 <= layer < 18:
            raise ValueError("invalid DeltaNet state slot")
        return self.state + (18*bank+layer) * (self.dn_bytes+self.conv_bytes)

    def conv(self, bank, layer):
        return self.dn(bank, layer) + self.dn_bytes

    def kv(self, layer, token):
        if not 0 <= layer < 6 or not 0 <= token < self.context:
            raise ValueError("invalid attention cache slot")
        return self.state + 36*(self.dn_bytes+self.conv_bytes) + (layer*self.context+token)*KV

    @property
    def constants(self):
        return align(self.kv(5, self.context-1)+KV)

    @property
    def scratch(self):
        return self.constants + 2*MIB

    def view(self, head, past):
        if not 0 <= head < 4 or not 0 <= past < self.context:
            raise ValueError("invalid decoded cache window")
        return self.scratch+3*MIB+(head*self.context+past)*KV_HEAD_FLOAT

    @property
    def peak(self):
        return self.scratch + 4*MIB
