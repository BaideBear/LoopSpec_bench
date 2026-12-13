"""CPU checks, with virtual time and explicit publication of recorded events."""
import unittest
from pace_fifo import Feeder,Ticket,plan


class Tests(unittest.TestCase):
    def test_issue(self):
        for cap in (0,20,32):
            t=[38.]
            data=[]
            def delay(dt):
                t[0]+=dt
            def send(n):
                data.append(n)
                delay(.09 if len(data)==2 else .0001)
                return n
            f=Feeder(cap,send,lambda:t[0],delay)
            for size in [90000000,692060160,692060160,692060160]:
                f.put(size)
            f.finish()
            self.assertEqual(data,[v[-1] for v in f.log])
            for a,b in zip(f.log,f.log[1:]):
                budget=a[3]/(cap*1e9) if cap else 0.
                self.assertAlmostEqual(b[1],max(a[1]+budget,a[2]))

    def test_error(self):
        f=Feeder(20,lambda n:1/0)
        f.put(1)
        with self.assertRaises(RuntimeError):
            f.finish()

    def test_tickets(self):
        ticket=Ticket()
        self.assertFalse(ticket.query())
        class Device:
            done=False
            def query(self):
                return self.done
            def synchronize(self):
                self.done=True
        ticket.publish(Device())
        self.assertFalse(ticket.query())
        ticket.synchronize()
        self.assertTrue(ticket.query())
        self.assertEqual(sorted(plan(95)),sorted(plan(96)))


if __name__=="__main__":
    unittest.main()
