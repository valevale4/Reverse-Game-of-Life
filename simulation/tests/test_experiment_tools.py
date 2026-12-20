"""Aus Projektroot: python -m unittest discover -s tests -p test_experiment_tools.py -v"""
import json
import hashlib
import threading
import os
from unittest.mock import patch
from concurrent.futures import CancelledError
from pathlib import Path
import tempfile
import unittest

import numpy as np
from gol.core import Boundary, step_batch, step
from experiment_data import (board_id, stratified_indices, density_bins, load_split,
                             save_json, CONDITIONS)
from select_training_data import select_training_data
from run_sat_measurements import TimedWorker, run_measurements, LEGACY_SINGLE_WORKER_SHA256, LEGACY_PARALLEL_SHA256
from analyze_sat_measurements import analyze


def crashing_process(connection, solver_name, log_path=None):
    if log_path:
        Path(log_path).write_text('simulated native failure',encoding='utf-8')
    connection.send({'kind':'ready'})
    connection.recv()
    connection.send({'kind':'started','phase':'solving'})
    os._exit(73)


def fixture(root, sizes=(5,10,15,20)):
    """Gemeinsame Ziel-IDs bei beiden Raendern konsistent aufteilen."""
    for n in sizes:
        split_map = {}
        for condition,boundary in CONDITIONS.items():
            rng = np.random.default_rng(n + int(condition=='fixed_live'))
            y = (rng.random((200,n,n))<.3).astype(np.uint8)
            X = step_batch(y,boundary)
            seen = set()
            chunks = {s:[] for s in ('train','validation','test')}
            for x,p in zip(X,y):
                identifier = board_id(x)
                if identifier in seen: continue
                seen.add(identifier)
                selected = split_map.setdefault(identifier, ('train','validation','test')[int(identifier[:4],16)%3])
                chunks[selected].append((x,p))
            folder = root/f'data_reverse_unique_N{n}'/condition
            folder.mkdir(parents=True)
            for split,pairs in chunks.items():
                x = np.stack([a for a,b in pairs])
                p = np.stack([b for a,b in pairs])
                np.savez_compressed(folder/f'{split}.npz',X=x,y=p,
                    target_id=np.array([board_id(a) for a in x]), target_density=x.mean(axis=(1,2)),
                    source_probability=np.full(len(x),.3),sample_seed=np.arange(len(x)),
                    task='reverse',boundary=boundary.value,split=split,n=n)


class ExperimentTests(unittest.TestCase):
    def test_stratified_selection_exact_unique(self):
        X = np.zeros((100,5,5),dtype=np.uint8)
        for i in range(100): X[i].ravel()[:i//4]=1
        idx = stratified_indices(X,31,42)
        self.assertEqual(len(set(idx)),31)
        np.testing.assert_array_equal(idx,stratified_indices(X,31,42))
        expected=np.bincount(density_bins(X),minlength=10)*.31
        actual=np.bincount(density_bins(X[idx]),minlength=10)
        self.assertTrue(np.all(abs(expected-actual)<=1))

    def test_selection_all_eight_and_heldout_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fixture(root/'source')
            out=root/'selected'
            report=select_training_data([root/'source'],out,count=20)
            self.assertEqual(len(report['datasets']),8)
            for item in report['datasets']:
                src=Path(item['source'])
                dst=out/f"N{item['n']}"/item['condition']
                payload=load_split(dst/'train.npz',item['condition'])
                original=load_split(src/'train.npz',item['condition'])
                self.assertEqual(len(payload['X']),20)
                idx=np.load(dst/'train_indices.npy')
                np.testing.assert_array_equal(payload['X'],original['X'][idx])
                np.testing.assert_array_equal(payload['sample_seed'],original['sample_seed'][idx])
                for split in ('validation','test'):
                    self.assertEqual((src/f'{split}.npz').read_bytes(),(dst/f'{split}.npz').read_bytes())
            second=select_training_data([root/'source'],root/'other',count=20)
            for item in report['datasets']:
                suffix=Path(f"N{item['n']}")/item['condition']/'train_indices.npy'
                np.testing.assert_array_equal(np.load(out/suffix),np.load(root/'other'/suffix))
            with self.assertRaises(ValueError): select_training_data([root/'source'],root/'bad',count=10000)
            auto=select_training_data([root/'source'],root/'auto')
            self.assertEqual(auto['selected_train_count'],min(d['available_train_count'] for d in auto['datasets']))

    def test_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fixture(root/'source',sizes=(5,))
            path=root/'source'/'data_reverse_unique_N5'/'torus'
            (path/'test.npz').write_bytes((path/'train.npz').read_bytes())
            with self.assertRaises(ValueError):
                select_training_data([root/'source'],root/'out',count=10,sizes=(5,))

    def test_corrupt_npz_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'empty.npz'
            path.write_bytes(b'')
            with self.assertRaisesRegex(ValueError,'NPZ-Datei nicht lesbar'):
                load_split(path,'torus')

    def test_worker_sat_unsat_timeout_restart(self):
        worker=TimedWorker('cadical300')
        try:
            P=np.array([[0,1,0],[1,1,0],[0,0,1]],dtype=np.uint8)
            for name,boundary in CONDITIONS.items():
                X=step(P,boundary)
                result=worker.measure(X,name,10)
                self.assertEqual(result['status'],'SAT')
                self.assertTrue(result['forward_validated'])
                np.testing.assert_array_equal(step(np.array(result['predecessor']),boundary),X)
                self.assertEqual(result['n_variables'],9)
                self.assertGreater(result['n_clauses'],0)
                for key in ('encoding_seconds','solver_setup_seconds','solver_seconds','validation_seconds','total_seconds'):
                    self.assertGreaterEqual(result[key],0)
            # Fixed-Live-Zielecke 1 hat sicher keinen Vorgaenger.
            impossible=np.zeros((3,3),dtype=np.uint8)
            impossible[0,0]=1
            self.assertEqual(worker.measure(impossible,'fixed_live',10)['status'],'UNSAT')
            timed=worker.measure(np.zeros((20,20),dtype=np.uint8),'torus',1e-9)
            self.assertEqual(timed['status'],'TIMEOUT')
            self.assertIsNone(timed['total_seconds'])
            self.assertIsNone(worker.process)
            self.assertEqual(worker.measure(np.zeros((3,3),dtype=np.uint8),'torus',10)['status'],'SAT')
        finally:
            worker.close()

    def test_parallel_resume_and_worker_count_guard(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fixture(root/'source',sizes=(5,))
            result=run_measurements([root/'source'],root/'parallel',sizes=(5,),limit=3,timeout=10,workers=2)
            self.assertEqual(result['new'],6)
            files=list((root/'parallel'/'records').glob('N*/*/*.json'))
            self.assertTrue(all(json.loads(p.read_text())['worker_count']==2 for p in files))
            again=run_measurements([root/'source'],root/'parallel',sizes=(5,),limit=3,timeout=10,workers=2)
            self.assertEqual(again['skipped'],6)
            with self.assertRaisesRegex(ValueError,'Worker'):
                run_measurements([root/'source'],root/'parallel',sizes=(5,),limit=3,timeout=10,workers=1)
            summary=analyze(root/'parallel')
            self.assertEqual(summary['worker_count'],2)
            # Teilweise gespeicherter Lauf: ein Ergebnis entfernen, nur dieses nachholen.
            files[0].unlink()
            resumed=run_measurements([root/'source'],root/'parallel',sizes=(5,),limit=3,timeout=10,workers=2)
            self.assertEqual(resumed['new'],1)
            self.assertEqual(resumed['skipped'],5)

    def test_legacy_serial_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fixture(root/'source',sizes=(5,))
            out=root/'serial'
            run_measurements([root/'source'],out,sizes=(5,),limit=1,timeout=10)
            path=out/'manifest.json'
            manifest=json.loads(path.read_text())
            manifest['measurement_script_sha256']=LEGACY_SINGLE_WORKER_SHA256
            config={k:v for k,v in manifest.items() if k not in ('fingerprint','planned_boards')}
            manifest['fingerprint']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
            save_json(path,manifest)
            for record_path in (out/'records').glob('N*/*/*.json'):
                record=json.loads(record_path.read_text())
                record['fingerprint']=manifest['fingerprint']
                record.pop('worker_count',None)
                save_json(record_path,record)
            records=list((out/'records').glob('N*/*/*.json'))
            records[0].unlink()
            result=run_measurements([root/'source'],out,sizes=(5,),limit=1,timeout=10)
            self.assertEqual(result['new'],1)
            self.assertEqual(result['skipped'],1)

    def test_worker_exit_diagnostics_and_restart(self):
        with tempfile.TemporaryDirectory() as t:
            worker=TimedWorker('cadical300',diagnostic_dir=t)
            try:
                with patch('run_sat_measurements.solver_worker',crashing_process):
                    failure=worker.measure(np.zeros((3,3),dtype=np.uint8),'torus',5)
                self.assertEqual(failure['status'],'ERROR')
                self.assertEqual(failure['error_kind'],'worker_exit')
                self.assertEqual(failure['worker_exitcode'],73)
                self.assertIn('EOFError',failure['error'])
                self.assertTrue(Path(failure['worker_log']).is_file())
                self.assertIsNone(worker.process)
                good=worker.measure(np.zeros((3,3),dtype=np.uint8),'torus',10)
                self.assertEqual(good['status'],'SAT')
                self.assertTrue(good['forward_validated'])
            finally:
                worker.close()

    def test_batch_continues_after_worker_crash_and_retries_on_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fixture(root/'source',sizes=(5,))
            original=TimedWorker.measure
            lock=threading.Lock()
            state={'failed':False}
            def fail_once(worker,target,condition,timeout,cancel_event=None):
                with lock:
                    fail=not state['failed']
                    state['failed']=True
                if fail:
                    return {'status':'ERROR','error_kind':'worker_exit','error':'Simulated exit',
                            'timeout':False,'forward_validated':None,'predecessor':None,
                            'measurement_complete':False,'total_seconds':None,'observed_wall_seconds':.001,
                            'n_variables':int(target.size),'n_clauses':None}
                return original(worker,target,condition,timeout,cancel_event)
            with patch.object(TimedWorker,'measure',fail_once):
                result=run_measurements([root/'source'],root/'batch',sizes=(5,),limit=3,timeout=10,workers=2)
            self.assertEqual(result['new'],6)
            self.assertEqual(result['errors'],1)
            # Replay der ausgelieferten Parallel-Vorversion: neue Version soll alte
            # Fingerprints erhalten und nur ERROR-Faelle erneut bearbeiten.
            path=root/'batch'/'manifest.json'
            manifest=json.loads(path.read_text())
            manifest['measurement_script_sha256']=LEGACY_PARALLEL_SHA256
            cfg={k:v for k,v in manifest.items() if k not in ('fingerprint','planned_boards')}
            manifest['fingerprint']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
            save_json(path,manifest)
            for record_path in (root/'batch'/'records').glob('N*/*/*.json'):
                record=json.loads(record_path.read_text())
                record['fingerprint']=manifest['fingerprint']
                save_json(record_path,record)
            result=run_measurements([root/'source'],root/'batch',sizes=(5,),limit=3,timeout=10,workers=2)
            self.assertEqual(result['new'],1)
            self.assertEqual(result['skipped'],5)
            self.assertEqual(result['errors'],0)

    def test_worker_cancellation(self):
        worker=TimedWorker('cadical300')
        try:
            worker.start()
            stop=threading.Event()
            stop.set()
            with self.assertRaises(CancelledError):
                worker.measure(np.zeros((20,20),dtype=np.uint8),'torus',60,stop)
            self.assertIsNone(worker.process)
        finally:
            worker.close()

    def test_measurements_eight_combinations_resume_analysis(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            fixture(root/'source')
            out=root/'sat'
            report=run_measurements([root/'source'],out,limit=1,timeout=10)
            self.assertEqual(report['new'],8)
            files=sorted((out/'records').glob('N*/*/*.json'))
            self.assertEqual(len(files),8)
            self.assertTrue(all(json.loads(p.read_text())['status'] in ('SAT','TIMEOUT') for p in files))
            report=run_measurements([root/'source'],out,limit=1,timeout=10)
            self.assertEqual(report['skipped'],8)
            with self.assertRaises(ValueError): run_measurements([root/'source'],out,limit=1,timeout=11)
            summary=analyze(out)
            self.assertEqual(len(summary['datasets']),8)
            self.assertTrue((out/'measurements.csv').is_file())
            self.assertTrue((out/'report.html').is_file())
            # Einen bestehenden Lauf als Timeout markieren: keine Laufzeit in SAT-Median.
            record=json.loads(files[0].read_text())
            record.update(status='TIMEOUT',forward_validated=None,total_seconds=None,timeout=True,
                          predecessor=None,measurement_complete=False)
            save_json(files[0],record)
            summary=analyze(out)
            group=next(g for g in summary['datasets'] if g['n']==record['n'] and g['condition']==record['condition'])
            self.assertEqual(group['TIMEOUT'],1)
            self.assertEqual(group['success_rate'],0)
            self.assertIsNone(group['total_seconds'])


if __name__=='__main__':
    unittest.main()
