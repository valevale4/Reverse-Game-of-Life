"""Gespeicherte Referenzdateien erneut pruefen; benoetigt keinen SAT-Solver."""
import json
from pathlib import Path
import numpy as np
from gol.brute_force import BOUNDARIES, candidate_board
from gol.core import step, step_batch


def main():
    files=sorted((Path(__file__).resolve().parent/'auswertungen/bruteforce/results').glob('*.json'))
    checked_solutions=0
    for path in files:
        d=json.loads(path.read_text(encoding='utf-8'))
        target=np.array(d['target_board'],np.uint8)
        boundary=BOUNDARIES[d['boundary']]
        records=d['predecessors']
        assert len(records)==d['predecessor_count'],path
        ids=[r['candidate_index'] for r in records]
        assert ids==sorted(set(ids)),path
        previous=-1.0
        for number,r in enumerate(records,1):
            assert r['solution_number']==number,path
            assert 0<=r['candidate_index']<d['checked_candidates'],path
            assert previous<=r['time_found_seconds']<=d['total_runtime_seconds'],path
            previous=r['time_found_seconds']
            np.testing.assert_array_equal(candidate_board(r['candidate_index'],len(target)),r['board'])
            np.testing.assert_array_equal(step(r['board'],boundary),target)
        expected_first=records[0]['time_found_seconds'] if records else None
        assert d['time_to_first_predecessor_seconds']==expected_first,path
        if d['complete_enumeration']:
            assert d['checked_candidates']==d['total_candidates'],path
            assert d['exact_predecessor_count']==len(records),path
        else:
            assert d['exact_predecessor_count'] is None,path
        assert d['has_predecessor']==(True if records else False if d['complete_enumeration'] else None),path
        # Ganze gepruefte Praefixmenge unabhaengig mit itertools.product
        # erzeugen; reverse tuple bildet denselben Bitindex wie candidate_board.
        # Fuer die mitgelieferten kleinen Referenzlaeufe genuegt diese Menge.
        from itertools import islice, product
        from itertools import batched
        expected=[]
        offset=0
        iterator=islice(product((0,1),repeat=len(target)**2),d['checked_candidates'])
        for chunk in batched(iterator,1024):
            boards=np.array([bits[::-1] for bits in chunk],np.uint8).reshape(-1,len(target),len(target))
            matches=np.all(step_batch(boards,boundary)==target,axis=(1,2))
            expected.extend((np.flatnonzero(matches)+offset).tolist())
            offset+=len(chunk)
        assert ids==expected,path
        checked_solutions+=len(records)
    pairs={}
    for path in files:
        d=json.loads(path.read_text())
        pairs.setdefault(d['experiment_id'],[]).append(d)
    for pair in pairs.values():
        assert len(pair)==2
        assert {d['boundary'] for d in pair}=={'torus','fixed_live'}
        assert pair[0]['target_board']==pair[1]['target_board']
    print(f'{len(files)} JSON-Dateien, {len(pairs)} Randpaare, {checked_solutions} gespeicherte Vorgänger verifiziert.')
    print('Auch die Vollständigkeit sämtlicher geprüfter Kandidatenpräfixe stimmt.')


if __name__=='__main__':
    main()
