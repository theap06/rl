from __future__ import annotations
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from torchrl.data.datasets import openx

def open_cache(root, mode, version):
    steps = [
        {"observation": {"state": [version * 10 + i]}, "action":[i], "reward":float(i == 2),
         "is_first":i == 0,"is_last":i==2,"is_terminal":i==2} for i in range(3)
    ]
    steps.append(dict(steps[-1],reward=0.0))
    loader=SimpleNamespace(load_dataset=lambda *a, **kw: [{"data.pickle":{"steps":steps}}])
    with patch.dict(sys.modules,{"datasets":loader}), patch.object(openx,"_has_datasets",True):
        return openx.OpenXExperienceReplay("test",root=root,streaming=False,download=mode)

def interrupted(root, phase):
    original = Path.rename
    def rename(src, dst):
        result = original(src,dst)
        if src.name == phase:
            os._exit(71)
        return result
    with patch.object(Path, "rename", rename):
        open_cache(root, "force", 2)

def verify(root, mode, n):
    cache=open_cache(root, mode, n)[:]
    assert cache["observation","state"].flatten().tolist() == [10*n,10*n+1,10*n+2]
    assert cache["next","observation","state"].flatten().tolist() == [10*n+1,10*n+2,10*n+2]
    assert cache["next","reward"].flatten().tolist() == [0,0,1]
    assert cache["next","done"].flatten().tolist() == [False,False,True]

if __name__ == "__main__":
    results = []
    ctx = mp.get_context("spawn")
    for phase in ("test", "prepared"):
        with tempfile.TemporaryDirectory() as root:
            verify(root, True, 1)
            child = ctx.Process(target=interrupted, args=(root,phase))
            child.start()
            child.join(timeout=45)
            if child.is_alive():
                child.kill()
                child.join()
                raise RuntimeError("Writer timeout")
            assert child.exitcode == 71, child.exitcode
            verify(root, False, 1)
            verify(root, "force", 3)
            verify(root, False, 3)
            results.append({"writer_exited_after_rename":phase,"writer_exit":71,"recovered_prior_generation":True,"subsequent_refresh_succeeded":True})
    with tempfile.TemporaryDirectory() as root:
        old = open_cache(root, True, 1)
        child = ctx.Process(target=verify, args=(root, "force", 2))
        child.start()
        child.join(timeout=45)
        if child.is_alive():
            child.kill()
            child.join()
            raise RuntimeError("Writer timeout with live reader")
        try:
            assert old[:]["observation","state"].flatten().tolist() == [10,11,12]
            assert child.exitcode == 0, f"Refresh with live reader failed with exit code {child.exitcode}"
            verify(root, False, 2)
        finally:
            del old
        results.append({"refresh_with_reader_holding_previous_mapping":True})
    print(json.dumps(results,indent=2))
