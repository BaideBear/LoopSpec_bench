"""Gate the optional row on observed completion of the next recurrent KV band."""
import torch
from split_window import SplitPool, POLICY as BASE, target

CHECK={"predict_first":0,"predict_both":1,"predict_idle_first":0,"predict_idle_both":1}
ARMS=("joint_fifo","guarded_first","lead_guarded","predict_guarded",*CHECK)
POLICY={**BASE,**dict.fromkeys(CHECK,"guarded")}


class GatePool(SplitPool):
    def reset(self):
        super().reset()
        self.checks=[]
        self.avoided=[]
        if self.mode in CHECK:
            self.e.listener=self

    def masks(self):
        result=super().masks()
        self.last_masks=result
        return result

    def available(self):
        index=self.partial_copy
        if self.mode not in CHECK or index is None or self.in_buffer is None:
            return super().available()
        if self.active_ref.depths()[0]!=self.e.window:
            # The caller is about to replace a bad prediction. The copy
            # stream serializes overwrites. This branch never issues a read.
            return super().available()
        h=CHECK[self.mode]
        ready=self.waves[index][4][h][-1].query()
        seen=torch.cuda.Event(enable_timing=True)
        seen.record()
        self.checks.append((index,self.e.calls["head"],h,ready,seen))
        # SplitPool.before still inserts both device waits even if the
        # host saw half 0 complete. Half 1 may be in flight.
        return ready

    def after(self,h):
        if not h and self.mode.startswith("predict_idle_") and self.e.window==3:
            r=self.active_ref
            future=target(self.mode,3,r.depths(),len(r.sent))
            if future is not None and any(m!=15 for m in self.last_masks):
                # Only suppress a speculative successor at confirmation.
                # Guaranteed R0/R8/R16 advances still use split uploads.
                self.avoided.append([self.in_buffer,self.e.calls["head"],future,self.last_masks])
                self.future=None
                self.parts=[]
                return
        super().after(h)

    def extra(self):
        return dict(**super().extra(),avoided=self.avoided,
                    gate_checks=[[i,t,h,ok,self.start.elapsed_time(e)]
                                 for i,t,h,ok,e in self.checks])
