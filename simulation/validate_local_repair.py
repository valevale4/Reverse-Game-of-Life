"""Independent scalar forward audit of saved repair records (no gol.core.step)."""
import argparse
from pathlib import Path
import json
import numpy as np


def forward(board, wrap):
    n=len(board);out=np.zeros((n,n),np.uint8)
    for r in range(n):
        for c in range(n):
            count=0
            for dr in (-1,0,1):
                for dc in (-1,0,1):
                    if dr==dc==0:continue
                    rr,cc=r+dr,c+dc
                    count+=int(board[rr%n,cc%n]) if wrap else int(board[rr,cc]) if 0<=rr<n and 0<=cc<n else 1
            out[r,c]=int(count==3 or (board[r,c]==1 and count==2))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    total=valid=added=0
    for path in (a.output/'records').rglob('*.json'):
        r=json.loads(path.read_text());wrap=r['condition']=='torus'
        target=np.array(r['target']);original=np.array(r['original']);out=np.array(r['predecessor'])
        assert np.isin(out,[0,1]).all() and out.shape==target.shape==original.shape
        errors=forward(original,wrap)!=target
        before=int(errors.sum());after=int(np.count_nonzero(forward(out,wrap)!=target))
        assert before==r['wrong_before'] and after==r['wrong_after']
        assert (after==0)==r['valid']
        assert after<=before
        assert int(np.count_nonzero(out!=original))==r['changed_cells']
        if r.get('strategy') in ('cell_descent','cell_descent_then_compact'):
            current=original.copy();previous=before
            for index in r['greedy_flips']:
                current.flat[index]^=1
                wrong=int(np.count_nonzero(forward(current,wrap)!=target))
                assert wrong<previous;previous=wrong
            assert previous==r['pre_sat_wrong']
            np.testing.assert_array_equal(current,r['pre_sat_candidate'])
            if r['strategy']=='cell_descent' or not r['valid'] or not r['attempts']:
                np.testing.assert_array_equal(out,current)
            elif not r['attempts'][-1]['global_scope']:
                radius=r['attempts'][-1]['radius'];n=len(target)
                error_locations=np.argwhere(forward(current,wrap)!=target)
                for rr,cc in np.argwhere(out!=current):
                    distances=np.abs(error_locations-np.array([rr,cc]))
                    if wrap:distances=np.minimum(distances,n-distances)
                    assert np.any(distances.max(axis=1)<=radius)
        elif r['status']!='REPAIRED':np.testing.assert_array_equal(out,original)
        elif r.get('strategy')=='independent_regions':
            allowed=np.zeros(out.size,bool)
            for attempt in r['attempts']:
                if attempt['status']=='SAT':allowed[attempt['free_indices']]=True
            assert not np.any((out!=original).ravel() & ~allowed)
        elif not r['attempts'][-1]['global_scope']:
            radius=r['attempts'][-1]['radius'];n=len(target)
            for rr,cc in np.argwhere(out!=original):
                def distance(rc):
                    dr,dc=abs(int(rc[0])-rr),abs(int(rc[1])-cc)
                    if wrap:dr,dc=min(dr,n-dr),min(dc,n-dc)
                    return max(dr,dc)
                assert any(distance(rc)<=radius for rc in np.argwhere(errors))
        total+=1;valid+=after==0;added+=before>0 and after==0
    summary=json.loads((a.output/'summary.json').read_text())
    assert total==summary['boards'] and valid==summary['repaired_valid']
    print(f'Independently verified: {total} boards, {valid} valid, {added} repaired.')


if __name__=='__main__':main()
