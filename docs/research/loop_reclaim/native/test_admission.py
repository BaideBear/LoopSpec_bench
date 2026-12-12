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

    def test_future_rejected(self):
        with self.assertRaises(AssertionError):
            first_if_waiting(300,40,66,[(1,3)],{8:(301,20,3)})


if __name__=="__main__":
    unittest.main()
