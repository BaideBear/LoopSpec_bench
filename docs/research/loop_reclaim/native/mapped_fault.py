"""Force both kinds of R16 error on all six recurrent/short-lane permutations."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys

import torch
from frontier_bench import history
from mapped_engine import MappedEngine
from mapped_memory import MappedPool
from mapped_runtime import serve
from retiring_fault import force
from rotation_bench import replace,select,warm
from rotation_memory import Tail
from rotation_readout import Readout
from traffic import setup
from traffic_memory import snapshot

HERE=Path(__file__).parent
ROTATIONS=(0,2,3,4,5,7)


class Inspect(MappedPool):
    def reset(self):
        super().reset()
        self.inspected=[]

    def check(self,slot,user,start):
        bank,index=self.history(user)
        results=[]
        target=self.layouts[slot][1]
        for gpu,host in zip(self.e.att.prefix,bank,strict=True):
            actual=gpu[target:target+32].cpu()
            expected=host[index*132+start:index*132+start+32]
            assert torch.equal(actual,expected)
            results.append(actual.numel()*actual.element_size())
        assert sum(results)==32*self.bpb
        self.inspected.append([slot,user,start,target,*results])

    def stage(self,i,a,j,r):
        super().stage(i,a,j,r)
        if self.inspect_load:
            self.timeline[-1][2].synchronize()
            self.check(i,j,98)

    def fence(self):
        inspect=self.recovery is not None
        super().fence()
        if inspect:
            i,a,j=self.repairs[-1]
            self.check(i,a,34)


def rotate(pool,originals,i,n):
    # Prepare a noncanonical layout through real full checkpoint admissions.
    pool.mode="relay"
    pool.inspect_load=False
    pool.reset()
    current=i
    for step in range(n):
        j=i if step+1==n else (8 if step%2==0 else 15)
        assert j!=current
        b=deepcopy(originals[j])
        b.idx=8
        pool.stage(i,current,j,b)
        pool.follow(i,current,j)
        b.idx=i
        pool.admit(i,current,j,b,[3,2,1,0])
        pool.load.synchronize()
        current=j
    pool.finish()
    assert current==i
    pool.verify(list(range(8)))


@torch.inference_mode()
def test(source,output):
    assert not output.exists()
    prior=json.loads(source.read_text())
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    c=prior["cfg"]
    assert c["length"]==1024 and c["seed"]==141 and prior["status"]=="ok"
    b,_=history(48,1024,141)
    assert b.fingerprints()==prior["inputs"]
    groups=[select(b,list(range(j,j+8))) for j in (0,8)]
    e=MappedEngine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=groups[-1],
                   request_slots=8,final_band=True)
    e.capture()
    banks,states,requests,refs=([None]*2 for _ in range(4))
    for idx in (1,0):
        if idx==0:
            replace(e,groups[0],8)
        stops=prior["stops"][idx*8:idx*8+8]
        banks[idx],states[idx],requests[idx],refs[idx]=warm(e,8,12,8,8,stops)
    originals=sum(requests,[])
    references=sum(refs,[])
    for j,r in enumerate(originals[:9]):
        assert r.outputs==prior["base"][j] and r.depths()==prior["initial"][j]
        assert references[j]==prior["reference"][j][:len(references[j])]
    pool=Inspect(e,8,banks,states,originals)
    # Build a real alternative R16 checkpoint for the visitor. Its R24 root
    # and all its earlier history are unchanged. The invalid deeper guesses
    # are not needed and are removed before packing this alternative.
    alt=deepcopy(originals[8])
    alt.idx=0
    alt.path=alt.path[:2]
    assert alt.depths()==[3,2] and alt.path[1].token==references[8][len(alt.outputs)]
    states[1].restore()
    for gpu,cpu in zip(e.att.prefix,banks[1],strict=True):
        gpu[:132].copy_(cpu[:132],non_blocking=True)
    force(e,alt,(alt.path[1].token+1)%1000)
    alternative=Tail(pool.tx)
    snapshot(alternative,e,alt,pool.tx,True)
    torch.cuda.synchronize()
    normal=pool.seeds[8]
    read=Readout(e)
    cases=[]
    for turns in ROTATIONS:
        for bad in ("none","outgoing","incoming"):
            donor=0
            pool.seeds[8]=normal
            rs=setup(originals[:9],[6]*9)
            pool.init(rs,c)
            rotate(pool,originals,donor,turns)
            layout=pool.layouts[0][:]
            lanes=e.lanes[:]
            pool.inspect_load=bad!="outgoing"
            a=rs[0]
            n=len(a.outputs)
            a.path=a.path[:2]
            a.limit=n+2
            assert a.depths()==[3,2] and a.path[1].token==references[0][n]
            if bad=="outgoing":
                force(e,a,(a.path[1].token+1)%1000)
            elif bad=="incoming":
                pool.seeds[8]=alternative
                rs[8]=deepcopy(alt)
                rs[8].tied=True
                rs[8].sent=[]
                rs[8].limit=len(alt.outputs)+6
            guesses=[rs[j].path[1].token for j in (0,8)]
            torch.cuda.synchronize()
            read.attach("direct",pool.start)
            row=serve(e,pool,rs,c,"relay",[0]*9)
            read.report()
            pool.verify(row["final"])
            for j,r in enumerate(rs):
                assert r.outputs==references[j][:r.limit] and len(r.outputs)==r.limit
            assert row["repairs"]==([[0,0,8]] if bad=="outgoing" else [])
            if bad=="outgoing":
                assert any(x[:3]==[0,0,34] for x in pool.inspected)
            else:
                assert row["stats"]["early"]==1
            actions=[op for _,ops,*_ in row["events"] for op in ops]
            path=[p for _,_,_,_,_,rows,_ in row["events"] for i,p,k in rows if i==0 and k]
            if bad=="incoming":
                assert path[2]==[0]
            cases.append(dict(turns=turns,bad=bad,layout=layout,lanes=lanes,guesses=guesses,
                              final=row["final"],after=row["layouts"][0],private=row["lanes"],
                              repairs=row["repairs"],seen=pool.inspected,actions=actions,
                              early=row["stats"].get("early",0),path=path,tokens=row["tokens"]))
            print("PASS",turns,bad,row["repairs"],layout,lanes[0])
    sources={k:sha256((HERE/k).read_bytes()).hexdigest()
             for k in [*prior["sources"],Path(__file__).name,"retiring_fault.py"]}
    output.write_text(json.dumps(dict(status="ok",fixture=True,inputs=b.fingerprints()[:16],
                           sources=sources,cases=cases),indent=2)+"\n")


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        test(Path(sys.argv[1]),Path(sys.argv[2]))
