"""Hand-computed deadline ties and capacity checks for n33 CPU."""
import unittest
from rolling import one,tightest


class Rolling(unittest.TestCase):
    def test_arrival_ties(self):
        d={"arrivals":[0,250,251]}
        r={"times":[[1,751],[600,1100],[751,801]]}
        # At s=1 all three must publish in (1,751]. The time at s
        # does not count, a publication exactly at s+750 does count.
        self.assertEqual(tightest(d,r),(1,[0,1,2],[0,1,2]))

    def test_finished_removed(self):
        d={"arrivals":[0,0,251,251]}
        r={"times":[[1],[2],[752],[751]]}
        self.assertEqual(tightest(d,r),(1,[1,2,3],[1,3]))

    def test_whole(self):
        d={"arrivals":[0]*24,"cfg":{"length":1536},"allocation":{"slots":8}}
        r={"times":[[100,1800]]*24}
        result=one(d,r)
        self.assertEqual(result["whole_GB"],round((16*132-96)*21120*1536/1e9,6))
        self.assertEqual(result["min_missed_if_whole"]["56"],6)


if __name__=="__main__":
    unittest.main()
