"""Reference checks for novel work crossing a prefill boundary. Cluster CPU only."""
from types import SimpleNamespace
from collections import Counter
import unittest
from document_prompt import PromptBatch, serial_reference


class Fake:
    width, n, joint, defer, tail = 4, 4, True, True, 64

    def __init__(self, mispredict):
        self.batch = SimpleNamespace(suffixes=[list(range(size)) for size in (2,3,5,7)])
        self.lengths = [len(p)-1 for p in self.batch.suffixes]
        self.seeds = self.lengths[:]
        self.mispredict = mispredict

    def reset_stats(self):
        self.packs, self.calls, self.counts = Counter(),Counter(),Counter()
        self.state, self.coda = {},{}

    def run(self,stage,rows):
        assert len(rows) <= (self.n if stage=="pre" else self.n*self.width)
        self.counts[stage] += len(rows)
        self.calls[stage] += 1
        result = []
        for rid,length,token,layer in rows:
            key = (rid,length)
            if stage=="pre":
                self.state[key] = token,0
                self.coda.pop(key,None)
            elif stage=="core":
                age = (layer-2)//16
                assert self.state[key] == (token,age)
                if length>1:
                    assert self.state[rid,length-1][1] > age
                self.state[key] = token,age+1
            else:
                final = self.state[key][1] == 8
                floor=getattr(self,"head_skip",{}).get(rid,0)
                assert not final or not floor
                if length>floor+1:
                    assert (rid,length-1) in self.coda
                    assert not final or self.coda[rid,length-1]
                if final and not getattr(self,"allow_wrong",False):
                    assert token==length-1
                self.coda[key] = final
                bad = not final and self.mispredict and (rid+length)%self.mispredict==0
                result.append(length+int(bad)+100*int(token!=length-1 and final))
        return result


class Tests(unittest.TestCase):
    def test_every_token(self):
        for error in [0,1,2,3,7]:
            engine=Fake(error)
            ref=serial_reference(engine,12)
            for gate,freeze,limit in [(32,False,False),(8,False,False),(16,False,False),
                                      (8,True,False),(8,False,True)]:
                probe=PromptBatch(engine,gate,freeze=freeze,limit=limit)
                row=probe.bench([0]*4,12,lambda:None)
                self.assertEqual(row["tokens"],ref)
                self.assertEqual(row["prefill_traces"]["final_prompt"],17)
                if gate==32:
                    self.assertEqual(row["prefill_traces"]["starts_with_child"],0)
                if gate==8 and not limit:
                    self.assertEqual(row["prefill_traces"]["starts_with_child"],4)

    def test_hard_limit(self):
        for error in (0,1,3):
            for gate in (16,32):
                engine=Fake(error)
                engine.batch.suffixes=[list(range(4)) for _ in range(4)]
                engine.seeds=engine.lengths=[3]*4
                ref=serial_reference(engine,12)
                trial=PromptBatch(engine,gate,protect=True)
                run=trial.bench([0]*4,12,lambda:None)
                self.assertEqual(run["tokens"],ref)
                self.assertEqual(run["calls"]["core"],run["ticks"])
                if gate==16:
                    self.assertGreater(run["prefill_traces"]["reclaimed"],0)
                    self.assertGreater(run["not_started"],0)

    def test_no_head_without_work(self):
        trial=PromptBatch(Fake(0),16,protect=True,piggyback=True)
        row=trial.bench([0]*4,12,lambda:None)
        self.assertEqual(row["prefill_traces"]["starts_with_child"],0)
        self.assertGreater(row["prefill_traces"]["head_denied"],0)

    def test_window_never_applies_to_final(self):
        for width in (1,2,4):
            engine=Fake(3)
            expected=serial_reference(engine,12)
            r=PromptBatch(engine,16,window=width).bench([0]*4,12,lambda:None)
            self.assertEqual(r["tokens"],expected)
            self.assertTrue(r["prefill_traces"]["provisional_rows_omitted"])
            self.assertEqual(engine.head_skip,{})

    def test_paired_commit_or_discard(self):
        for mask in range(16):
            for gate in (16,32):
                for protect in (False,True):
                    engine=Fake(3)
                    engine.allow_wrong=True
                    expected=serial_reference(engine,12)
                    guesses=[len(p)+int(bool(mask & 1<<i)) for i,p in enumerate(engine.batch.suffixes)]
                    r=PromptBatch(engine,gate,priors=guesses,protect=protect).bench([0]*4,12,lambda:None)
                    self.assertEqual(r["tokens"],expected)
                    if gate==32 and not protect:
                        self.assertEqual(r["discarded_finals"],mask.bit_count())
                        for i,t in enumerate(r["emitted_ms"]):
                            self.assertEqual(t[0]==t[1],not (mask & 1<<i))

    def test_first_review_ablation(self):
        for mask in range(16):
            for hold,stop in [(True,False),(False,True),(False,False)]:
                engine=Fake(2)
                engine.allow_wrong=True
                expected=serial_reference(engine,12)
                guesses=[len(p)+int(bool(mask & 1<<i)) for i,p in enumerate(engine.batch.suffixes)]
                trial=PromptBatch(engine,16,priors=guesses,hold_first=hold,stop_at_first=stop)
                row=trial.bench([0]*4,12,lambda:None)
                self.assertEqual(row["tokens"],expected)
                self.assertTrue(all(d["applied"]!=hold for d in row["disagreements"]))
                if hold:
                    self.assertEqual(row["discarded_finals"],mask.bit_count())

    def test_head_work(self):
        a,b=[PromptBatch(Fake(0),8,freeze=f).bench([0]*4,10,lambda:None) for f in (False,True)]
        self.assertEqual(a["physical"]["head"] - b["physical"]["head"],26)
        self.assertEqual(a["physical"]["core"],b["physical"]["core"])


if __name__ == "__main__":
    unittest.main()
