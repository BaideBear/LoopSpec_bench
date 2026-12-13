"""CPU checks for all BF16 words, ordering and packet boundaries on n33."""
import numpy as np
from rank_codec import AXES,SHAPE,rank,unrank,encode,decode,generic,pack,unpack


def test():
    a=np.arange(65536,dtype=np.uint16)
    assert np.array_equal(unrank(rank(a)),a) and np.array_equal(rank(unrank(a)),a)
    for w in range(1,17):
        x=a&((1<<w)-1)
        assert np.array_equal(unpack(pack(x,w),w),x)
    rng=np.random.default_rng(3365)
    cases=[np.resize(a,SHAPE),rng.integers(65536,size=SHAPE,dtype=np.uint16),
           np.full(SHAPE,32768,dtype=np.uint16),np.zeros(SHAPE,dtype=np.uint16)]
    for x in cases:
        for axis in AXES:
            blob=generic(x) if axis=="generic" else encode(x,axis)
            assert not len(blob)%64 and np.array_equal(decode(blob),x)
            for corrupt in (blob[:-1],bytes([2])+blob[1:]):
                try:
                    decode(corrupt)
                except AssertionError:
                    pass
                else:
                    raise AssertionError("accepted bad packet")
    print("Checked the bijection, 16 widths, 16 packets and 32 corruptions.")


if __name__=="__main__":
    test()
