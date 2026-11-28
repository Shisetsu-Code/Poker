from pathlib import Path
import struct
import subprocess
import numpy as np
import pyopencl as cl


class MonteCarlo:
    def __init__(self, context, queue):
        self.ctx, self.queue = context, queue
        self.kernel = cl.Program(context, Path(__file__).with_name("rollout.cl").read_text()).build().rollout
        self.decisions = self.samples = 0

    def evaluate(self, payloads, seeds, trials):
        # Bound the output allocation even at large trial counts.
        result = []
        chunk = max(1, (1 << 20) // trials)
        for start in range(0, len(payloads), chunk):
            parts = payloads[start:start+chunk]
            offsets = np.cumsum([0] + [len(p)//4 for p in parts[:-1]], dtype=np.int32)
            flags = cl.mem_flags
            def upload(data):
                return cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=data)
            args = [upload(b"".join(parts)),upload(offsets),upload(np.array(seeds[start:start+chunk],dtype="<u8"))]
            values = np.empty((len(parts),trials,4),dtype="<f8")
            out = cl.Buffer(self.ctx, flags.WRITE_ONLY, values.nbytes)
            self.kernel(self.queue,(len(parts)*trials,),None,*args,np.int32(trials),out)
            cl.enqueue_copy(self.queue,values,out)
            weights=np.exp(values[:,:,0]-values[:,:,0].max(axis=1,keepdims=True))
            ev=(weights[:,:,None]*values[:,:,1:3]).sum(axis=1)/weights.sum(axis=1,keepdims=True)
            if not np.isfinite(ev).all():raise RuntimeError("Invalid GPU Monte Carlo result")
            result.append(ev.tobytes())
        self.decisions+=len(payloads)
        self.samples+=len(payloads)*trials
        return b"".join(result)

    def batch(self, command, trials):
        with subprocess.Popen([*command,"gpu"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
            try:
                def read(n):
                    data=worker.stdout.read(n)
                    if len(data)!=n:raise RuntimeError("Rust worker ended during GPU batch")
                    return data
                while True:
                    count,=struct.unpack("<I",read(4))
                    if not count:break
                    payloads,seeds=[],[]
                    for _ in range(count):
                        words,seed=struct.unpack("<IQ",read(12))
                        payloads.append(read(words*4));seeds.append(seed)
                    worker.stdin.write(self.evaluate(payloads,seeds,trials))
                    worker.stdin.flush()
                data=worker.stdout.read()
                if worker.wait():raise RuntimeError("Rust trajectory generation failed")
                return data
            finally:
                if worker.poll() is None:worker.kill()
