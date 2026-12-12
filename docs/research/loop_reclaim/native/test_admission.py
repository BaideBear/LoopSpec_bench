import unittest

from admission_forecast import first_if_waiting


class Admission(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(first_if_waiting(1,40,66,[(1,3)],{}),({},{}))

    def test_maturity(self):
        # The two different roots release their slots at 40 and 160.
        solo,pred=first_if_waiting(0,40,66,[(1,0),(1,3)],{8:(0,20,3),9:(0,20,0)})
        self.assertEqual(solo,{8:98,9:266})
        # R0 has an earlier last possible start than the R24 request.
        self.assertEqual(pred,{8:218,9:266})

    def test_copy_serialization(self):
        _,pred=first_if_waiting(0,40,66,[(1,3),(1,3)],{8:(0,20,3),9:(0,20,3)})
        self.assertEqual(pred,{8:98,9:164})

    def test_aging(self):
        solo,pred=first_if_waiting(1230,40,66,[(1,3)],{8:(0,20,0),9:(1200,20,3)})
        self.assertEqual(solo[9],1328)
        self.assertGreater(pred[9],1700)
        self.assertEqual(pred[8],1496)

    def test_existing_loans(self):
        # An earlier second delivery must beat a new request, even when
        # the unserved request would be selected first by the age rule.
        _,pred=first_if_waiting(1230,40,66,[(1,3)],{8:(0,20,0),9:(1200,20,3)},{9:1950})
        self.assertEqual(pred[9],1328)
        self.assertGreater(pred[8],1700)

    def test_offers(self):
        from frontier import Node,Stream
        from traffic_reserve import dispatch
        cfg=dict(tick_ms=40,copy_ms=66,initial=2,hot=1)
        rs=[Stream(j,16,[Node(33,depth=6)]) for j in range(4)]
        for stream in rs[:2]:
            stream.outputs=[3]*3
            stream.sent=[100,140,180]
        # Slot 0 releases after one tick. Slot 1 is the only donor.
        rs[0].limit=4
        def choose(mode,when):
            return dispatch(cfg,mode,rs,[0,0,0,when],[0,1],[0,0],[15,15],200,{},3)
        self.assertEqual(choose("pledge",500),[(1,2)])
        self.assertEqual(choose("need",500),[])
        # One free slot for two eligible jobs. Only the later one
        # is predicted to miss if the active streams drain in place.
        self.assertEqual(choose("need",150),[(1,3)])
        self.assertEqual(choose("needfull",150),[(1,3)])
        self.assertEqual(choose("solo",150),[])
        rs[0].limit=40
        self.assertEqual(choose("need",150),[])

    def test_future_rejected(self):
        with self.assertRaises(AssertionError):
            first_if_waiting(300,40,66,[(1,3)],{8:(301,20,3)})


if __name__=="__main__":
    unittest.main()
