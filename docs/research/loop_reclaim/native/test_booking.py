"""Deterministic decision checks. Run on n33 with the GPU hidden."""
from itertools import product
import unittest
from booking import ARMS,assign,latest,releases,schedule

CFG=dict(tick_ms=40.,copy_ms=200/3)
P=[3,2,1,0]


def query(work,mode="joint",now=100.,p=P,allowed=True):
    return schedule(now,[(work,3)]*8,{8:(0.,p,[])},CFG,mode,allowed)[1]


class Test(unittest.TestCase):
    def test_counts(self):
        for size in range(1,4):
            plan=query(8+size)
            self.assertEqual(plan["count"],size)
            self.assertEqual(plan["before"],0)
            self.assertEqual(plan["after"],1)
            self.assertLessEqual(plan["finish"],plan["opening"])
            self.assertLessEqual(plan["opening"],plan["latest"])
            self.assertEqual(query(8+size,"individual"),plan)
        for work in (8,12):
            self.assertIsNone(query(work))
        self.assertIsNone(query(10,"limited"))
        self.assertIsNone(query(10,"slots"))
        self.assertIsNone(query(10,allowed=False))
        self.assertEqual(query(10,"nearest")["count"],1)
        self.assertEqual(query(10,"eager")["count"],3)
        self.assertIsNone(query(9,p=[3]))
        self.assertIsNone(query(10,p=[0],now=300.))

    def test_aging_and_replanning(self):
        q={8:(0,P,[]),9:(1200,P,[]),10:(1200,[0],[])}
        for mode in ARMS[1:]:
            order,opt=schedule(1250,[(1,3)]*8,q,CFG,mode,True)
            self.assertEqual(order,[8,10,9])
            self.assertIsNone(opt)
        # First visible output is timely, delaying the next cutoff.
        for ts in ([419],[502]):
            order,opt=schedule(510,[(0,0)]*8,{8:(0,P[1:],ts),9:(250,P,[])},CFG,"joint",False)
            self.assertIsNone(opt)
            self.assertEqual(order,[9,8])
        q={8:(0,P[1:],[400]),9:(200,P,[])}
        self.assertEqual(schedule(460,[(0,0)]*8,q,CFG,"joint",False)[0],[8,9])
        self.assertEqual(schedule(490,[(0,0)]*8,q,CFG,"joint",False)[0],[9,8])

    def test_competing_jobs(self):
        # A later slot only helps if another request can actually use the first.
        res=[(7,3),(9,3)]+[(30,3)]*6
        q={8:(0,P,[]),9:(10,P,[])}
        order,v=schedule(100,res,q,CFG,"joint",True)
        self.assertEqual(order,[8,9])
        self.assertEqual((v["job"],v["before"],v["after"],v["count"]),(8,1,2,1))
        self.assertEqual(releases(0,[(0,0),(1,3),(2,1)],40,60),[0,60,160])

    def test_deadlines(self):
        for i,j,k in product(range(5),repeat=3):
            at={8:0,9:40,10:80}
            due={u:latest(a,P[n:],n,40,200/3) for (u,a),n in zip(at.items(),(i,j,k))}
            order,met=assign([400,480,560],at,due)
            self.assertEqual(sorted(order),list(at))
            self.assertTrue(all(t<=due[b] for b,t in met.items()))


if __name__=="__main__":
    unittest.main()
