import unittest
from unittest.mock import patch
from copy import deepcopy
import hashlib,json,multiprocessing as mp,os
import numpy as np
from local_repair_worker import RepairWorker
from gol.core import step,Boundary
from run_cnn_local_repair import compatible_resume,CRASH_FIX_PREDECESSOR


def deliberate_exit(pipe):
    pipe.send({'kind':'ready'})
    pipe.recv()
    os._exit(42)


def start_crashing(worker):
    parent,child=mp.get_context('spawn').Pipe()
    worker.pipe=parent
    worker.process=mp.get_context('spawn').Process(target=deliberate_exit,args=(child,))
    worker.process.start();child.close()
    assert parent.poll(10) and parent.recv()['kind']=='ready'


class CrashRecoveryTests(unittest.TestCase):
    def test_native_exit_is_error_and_next_case_recovers(self):
        w=RepairWorker('compact');candidate=np.zeros((5,5),np.uint8)
        truth=candidate.copy();truth[2,1:4]=1;target=step(truth,Boundary.WRAP)
        try:
            with patch.object(w,'start',lambda:start_crashing(w)):
                r=w.measure(target,candidate,'torus',5.)
            self.assertEqual(r['status'],'ERROR');self.assertEqual(r['worker_exitcode'],42)
            self.assertFalse(r['valid']);self.assertIsNone(r['total_seconds'])
            self.assertIsNone(w.process)
            np.testing.assert_array_equal(r['predecessor'],candidate)
            good=w.measure(target,candidate,'torus',5.)
            self.assertTrue(good['valid'])
        finally:w.close()

    def test_only_known_crash_handling_change_is_compatible(self):
        stored=dict(timeout=60,workers=10,code_sha256={**CRASH_FIX_PREDECESSOR,'algorithm':'original'})
        def sign(c):
            c.pop('fingerprint',None)
            c['fingerprint']=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
            return c
        stored=sign(stored);current=deepcopy(stored)
        current['code_sha256'].update({k:'new' for k in CRASH_FIX_PREDECESSOR});sign(current)
        self.assertEqual(compatible_resume(stored,current),stored['fingerprint'])
        for edit in ['algorithm','timeout','workers','unrecognized']:
            bad=deepcopy(current);old=deepcopy(stored)
            if edit=='algorithm':bad['code_sha256']['algorithm']='changed'
            elif edit=='unrecognized':old['code_sha256']['local_repair_worker.py']='unknown';sign(old)
            else:bad[edit]=1
            sign(bad)
            with self.assertRaises(ValueError):compatible_resume(old,bad)

if __name__=='__main__':unittest.main()
