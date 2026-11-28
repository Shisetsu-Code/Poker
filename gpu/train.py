"""Local OpenCL trainer for PKNN002. Requires numpy and pyopencl."""
import argparse
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

import numpy as np
import pyopencl as cl

ROOT = Path(__file__).resolve().parents[1]
INPUTS, PARAMETERS = 232, 17223
HEADER = struct.pack("<8sI", b"PKNN002\0", PARAMETERS)


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def checkpoint(weights):
    return HEADER + weights.astype("<f4", copy=False).tobytes()


class Accelerator:
    def __init__(self, match):
        devices = [d for platform in cl.get_platforms() for d in platform.get_devices()
                   if d.type & cl.device_type.GPU and match.lower() in (d.vendor+" "+d.name).lower()]
        if not devices:
            raise RuntimeError(f"No matching OpenCL GPU: {match!r}")
        device = devices[0]
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(self.context)
        program = cl.Program(self.context, Path(__file__).with_name("train.cl").read_text()).build()
        self.backward = program.backward
        self.gradient = program.gradient
        self.weights = cl.Buffer(self.context, cl.mem_flags.READ_ONLY, PARAMETERS*4)
        self.result = cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, PARAMETERS*4)
        print(f"GPU: {device.vendor} {device.name}, {device.global_mem_size/2**30:.2f} GiB", flush=True)

    def compute(self, w, rows, imitation):
        count = len(rows)
        mf = cl.mem_flags
        x = cl.Buffer(self.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=rows)
        cache = cl.Buffer(self.context, mf.READ_WRITE, count*199*4)
        cl.enqueue_copy(self.queue, self.weights, w, is_blocking=False)
        self.backward(self.queue, (64*count,), (64,), self.weights, x, cache, np.int32(imitation))
        self.gradient(self.queue, (PARAMETERS,), None, x, cache, self.result, np.int32(count))
        g = np.empty_like(w)
        cl.enqueue_copy(self.queue, g, self.result)
        if not np.isfinite(g).all():
            raise ValueError("Non-finite GPU gradients")
        return g


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    for name, default in [("hands", 6144), ("trials", 24), ("workers", 4),
                          ("batch", 256), ("players", 6), ("seed", 81721)]:
        ap.add_argument("--"+name, type=int, default=default)
    ap.add_argument("--gpu", default="")
    ap.add_argument("--target-hands", type=int, help="Extend the RL phase to this cumulative hand count")
    ap.add_argument("--mc", choices=["cpu","gpu"], default="cpu", help="Monte Carlo continuation backend")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if min(args.hands,args.trials,args.workers,args.batch)<1 or not 2<=args.players<=6 or not 0<=args.seed<2**64:
        ap.error("Invalid hand, worker, trial, batch, player count or seed")
    if args.target_hands is not None and args.target_hands < args.hands:
        ap.error("target-hands must be at least hands")
    directory=args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state=directory/"training.npz"
    config=json.dumps({k:getattr(args,k) for k in ("hands","trials","workers","batch","players","seed")},sort_keys=True)
    if args.resume != state.is_file():
        ap.error("Use --resume for a previous run, or choose a new directory")
    lock=directory/"active.lock"
    # OS lock releases on process exit, including an interrupted run.
    with lock.open("a+b") as lease:
        if os.name=="nt":
            import msvcrt
            lease.seek(0)
            msvcrt.locking(lease.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,directory,state,config)


def run(args,directory,state,config):
    subprocess.run(["cargo","build","--offline","--locked","--release","--example","gpu_batch"],cwd=ROOT,check=True)
    meta=json.loads(subprocess.check_output(["cargo","metadata","--offline","--no-deps","--format-version","1"],cwd=ROOT))
    exe=Path(meta["target_directory"])/"release"/"examples"/("gpu_batch.exe" if os.name=="nt" else "gpu_batch")
    model=directory/"model.pknn"
    half=args.hands//2
    target=args.target_hands or args.hands
    if args.resume:
        with np.load(state,allow_pickle=False) as data:
            if data["config"].item()!=config: raise ValueError("Resume options differ from stored run")
            w,m,v=(data[k].copy() for k in ("w","m","v"))
            done,step,decisions=(int(data[k].item()) for k in ("done","step","decisions"))
    else:
        # An interrupted first batch can leave an initial model without optimizer state.
        if model.exists(): raise FileExistsError(model)
        initial=subprocess.check_output([exe,"init",str(args.seed)])
        if initial[:12]!=HEADER or len(initial)!=12+4*PARAMETERS: raise ValueError("Unsupported Rust architecture")
        w=np.frombuffer(initial[12:],dtype="<f4").copy()
        m=np.zeros_like(w); v=np.zeros_like(w)
        done=step=decisions=0
    if not args.resume:
        data=io.BytesIO()
        np.savez(data,config=config,w=w,m=m,v=v,done=done,step=step,decisions=decisions)
        atomic_write(state,data.getvalue())
    atomic_write(model,checkpoint(w))
    accel=Accelerator(args.gpu)
    mc=None
    if args.mc=="gpu":
        from montecarlo import MonteCarlo
        mc=MonteCarlo(accel.context,accel.queue)
    checked=set()
    while done<target:
        imitation=done<half
        phase="teacher" if imitation else "rl"
        hands=min(args.batch,(half if imitation else target)-done)
        seed=(args.seed+0x9e3779b97f4a7c15*(done+1))%(2**64)
        verify=phase not in checked
        t=time.perf_counter()
        command=[exe,phase,model,str(hands),str(args.trials),str(args.workers),
                                     str(seed),str(args.players),str(verify).lower()]
        raw=mc.batch(command,args.trials) if mc else subprocess.check_output(command)
        simulation=time.perf_counter()-t
        if mc: print(f"OpenCL MC decisions={mc.decisions} trials={mc.samples}",flush=True)
        n,inputs=struct.unpack_from("<II",raw)
        end=8+4*n*(inputs+2)
        if inputs!=INPUTS or len(raw)!=end+(4*PARAMETERS if verify else 0): raise ValueError("Invalid Rust batch")
        rows=np.frombuffer(raw[8:end],dtype="<f4").reshape(n,inputs+2)
        elapsed=0.
        if n:
            t=time.perf_counter()
            g=accel.compute(w,rows,imitation)
            elapsed=time.perf_counter()-t
            if verify:
                oracle=np.frombuffer(raw[end:],dtype="<f4")
                error=float(np.max(np.abs(g-oracle))/n)
                if not np.allclose(g/n,oracle/n,atol=3e-6,rtol=2e-4):
                    raise RuntimeError(f"{phase} gradient mismatch: {error}")
                print(f"{phase} Rust/GPU max mean gradient error {error:.3g}",flush=True)
                checked.add(phase)
            if not imitation and done==half:
                m.fill(0);v.fill(0);step=0
            g/=n
            g/=max(1.0,float(np.linalg.norm(g)))
            step+=1
            m*=0.9;m+=0.1*g
            v*=0.999;v+=0.001*g*g
            lr=.001 if imitation else .0002
            w-=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            if not np.isfinite(w).all() or np.max(np.abs(w))>100: raise ValueError("Invalid weights")
        done+=hands;decisions+=n
        data=io.BytesIO()
        np.savez(data,config=config,w=w,m=m,v=v,done=done,step=step,decisions=decisions)
        atomic_write(state,data.getvalue())
        atomic_write(model,checkpoint(w))
        if done==half: atomic_write(directory/"teacher.pknn",checkpoint(w))
        print(f"{phase} hands={done}/{target} decisions={decisions} batch_sim={simulation:.3f}s gpu={elapsed*1000:.2f}ms",flush=True)


if __name__=="__main__":
    main()
