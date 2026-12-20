from pathlib import Path
import time
from evaluate_mixed import group,hslu,BASE,CONDITIONS
if __name__=='__main__':
    for n in (5,10,15,20):
        for c in CONDITIONS:
            folder=BASE/f'single_C_32396_seed42/N{n}/{c}'
            while not (folder/'test.json').exists():time.sleep(3)
            if not (folder/'hslu.json').exists():hslu(c,folder)
            group(c,n,folder)
