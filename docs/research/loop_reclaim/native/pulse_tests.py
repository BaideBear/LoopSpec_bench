import unittest
from threading import Thread,Event
from pulse_policy import config,decision,ARMS
from pulse_gate import Gate


class Tests(unittest.TestCase):
    def test_config(self):
        for n in range(97,100):
            keys=config(n,0)["arms"]
            self.assertEqual(keys,config(n,1)["arms"][::-1])
            self.assertEqual(set(ARMS),set(keys))

    def test_boundary(self):
        at=[0.,0.,0.]
        def test(path=[3],k=1,flag=True,left=28,wait=True,arm="depth"):
            return decision(arm,42,7,435.,[[0,1,path,k],[1,2,[2],0],[2,0,[3,1],2]],
                            [0] if flag else [],[left,32,32],at,wait)
        self.assertEqual(test(),(2,[[1,2],[2,0]]))
        self.assertEqual(test(flag=False,left=1)[0],2)
        for kw in [dict(flag=False),dict(path=[2]),dict(path=[3,2]),dict(k=0),dict(wait=False)]:
            self.assertEqual(test(**kw),(-1,[]))
        self.assertEqual(test(path=[3,1],arm="stop")[0],2)
        self.assertEqual(test(path=[2,1],arm="due")[0],2)
        self.assertEqual(test(arm="fixed8")[0],8)
        self.assertEqual(decision("fixed8",42,7,435.,[[0,1,[3],0]],[0],[1],at,True),(-1,[]))

    def test_wait(self):
        g=Gate()
        g.begin(1,[[8,2]])
        g.grant(9,0,0)
        g.grant(8,2,0)
        fired=Event()
        def run():
            g.grant(9,0,8)
            fired.set()
        worker=Thread(target=run)
        worker.start()
        self.assertFalse(fired.wait(.03))
        g.begin(-1,[])
        worker.join(2)
        self.assertTrue(fired.is_set())
        self.assertEqual([x[3] for x in g.grants],[0,0,1])
        self.assertEqual(g.blocked,1)


if __name__=="__main__":
    unittest.main()
