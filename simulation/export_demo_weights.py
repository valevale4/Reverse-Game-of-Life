from pathlib import Path
import torch,numpy as np
from hashlib import sha256
p=Path('../Prototyp/modelle')
with (p/'Herkunft.txt').open('w',encoding='utf8') as f:
 for path in sorted(Path('auswertungen/cnn/single_C_32396_seed42').glob('N*/*/best.pt')):
    dst=p/(path.parts[-3]+'_'+path.parts[-2]+'.npz')
    weights=torch.load(path,map_location='cpu',weights_only=True)['state_dict']
    np.savez_compressed(dst,**{k:v.numpy() for k,v in weights.items()})
    print(dst.name,path,sha256(path.read_bytes()).hexdigest(),file=f)
