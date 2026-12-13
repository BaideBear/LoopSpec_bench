"""A correctness fixture only. Force a real R16 proposal to disagree with R32."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import torch
from frontier_bench import history
from retiring_engine import BorrowEngine
from retiring_memory import BorrowPool
from retiring_runtime import serve
from rotation_bench import replace,select,warm
from rotation_readout import Readout
from traffic import setup

HERE=Path(__file__).parent
DONORS=(0,3,6)


class Inspect(BorrowPool):
    def reset(self):
        super().reset()
        self.inspected=[]

    def check(self,slot,user,start):
        bank,index=self.history(user)
        results=[]
        for gpu,host in zip(self.e.att.prefix,bank,strict=True):
            # Compare every element of K and V at the reused address.
            actual=gpu[slot*132+34:slot*132+66].cpu()
            expected=host[index*132+start:index*132+start+32]
            assert torch.equal(actual,expected)
            results.append(actual.numel()*actual.element_size())
        assert sum(results)==32*self.bpb
        self.inspected.append([slot,user,start,*results])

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


def force(e,r,token):
    # Compute a consistent alternative token's own state. We never change
    # the first position, its committed prefix, or its R32 prediction.
    assert r.depths()==[3,2]
    r.path[1].token=token
    pos=(r.idx,len(r.outputs)+2,token)
    e.run("pre",[(*pos,0)])
    for layer in (2,18,34,50):
        e.run("core",[(*pos,layer)])
    e.run("head",[(*pos,130)])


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
    e=BorrowEngine(meta,tail=64,width=4,defer=True,joint=True,stream_batch=groups[-1],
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
    read=Readout(e)
    log=[]
    for donor in DONORS:
        for wrong,inspect in ((False,True),(True,True),(True,False)):
            rs=setup(originals[:9],[6]*9)
            pool.init(rs,c)
            pool.inspect_load=inspect
            a=rs[donor]
            n=len(a.outputs)
            a.path=a.path[:2]
            a.limit=n+2
            assert a.depths()==[3,2] and a.path[1].token==references[donor][n]
            if wrong:
                force(e,a,(a.path[1].token+1)%1000)
            guess=a.path[1].token
            torch.cuda.synchronize()
            read.attach("direct",pool.start)
            row=serve(e,pool,rs,c,"execute",[0]*9)
            read.report()
            pool.verify(row["final"])
            for j,r in enumerate(rs):
                assert r.outputs==references[j][:r.limit] and len(r.outputs)==r.limit
            assert row["repairs"]==([[donor,donor,8]] if wrong else [])
            if wrong:
                assert any(x[:3]==[donor,donor,34] for x in pool.inspected)
            else:
                assert row["stats"]["early"]==1
            actions=[op for _,ops,*_ in row["events"] for op in ops]
            path=[p for _,_,_,_,_,rows,_ in row["events"] for i,p,k in rows if i==donor and k]
            assert path[:5]==[[3,2],[0],[1],[2],[3]] if wrong else path[:2]==[[3,2],[3]]
            log.append(dict(donor=donor,wrong=wrong,inspect=inspect,guess=guess,actions=actions,
                            seen=pool.inspected,repairs=row["repairs"],tokens=row["tokens"],
                            early=row["stats"].get("early",0),depth=path[:5 if wrong else 2]))
            print("PASS",donor,wrong,inspect,row["repairs"],pool.inspected)
    sources={k:sha256((HERE/k).read_bytes()).hexdigest() for k in [*prior["sources"],Path(__file__).name]}
    output.write_text(json.dumps(dict(status="ok",fixture=True,inputs=b.fingerprints()[:16],
                           sources=sources,cases=log),indent=2)+"\n")


if __name__=="__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        test(Path(sys.argv[1]),Path(sys.argv[2]))
