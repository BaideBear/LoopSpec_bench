"""Address permutations within a single logical slot.

A's last two unresolved inputs already own [24,16] loops. Lend its
second band to the visitor's fourth. After a match, the first and
third are available too. Prelude is fixed, coda follows the short lane.
"""


def initial(i):
    return [132*i+2+32*k for k in range(4)]


def successor(bands):
    # Visitor B0 -> A3, B1 -> A0, B2 -> A2, B3 -> A1.
    return [bands[k] for k in (3,0,2,1)]


def pages(i,layout,lane):
    assert sorted(layout)==initial(i) and 0<=lane<=8
    out=[132*i,132*i+1]
    for start in layout:
        out.extend(range(start,start+32))
    base=132*lane+130 if lane<8 else 132*8
    return out+[base,base+1]


def validate(layouts,lanes):
    assert len(layouts)==8 and sorted(lanes)==list(range(9))
    live=[p for i,layout in enumerate(layouts) for p in pages(i,layout,lanes[i])]
    unused=pages(0,initial(0),lanes[8])[-2:]
    assert sorted(live+unused)==list(range(132*8+2))
