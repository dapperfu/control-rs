"""Write tests/fixtures/large_n.json: python-control (no slycot) zeros and
stability margins of the TP-001 benchmark systems benches/data/ss_n<N>.json.

    PYTHONPATH=python-control python3 -W ignore tools/gen_large_n_fixture.py
"""
import json,numpy as np,control
def load(n):
    d=json.load(open(f'benches/data/ss_n{n}.json'))
    return control.ss(np.array(d['A']),np.array(d['B']),np.array(d['C']),np.array(d['D']))
out={}
for n in (64,256):
    z=load(n).zeros(); out[f'zeros_n{n}']=[[float(x.real),float(x.imag)] for x in z]
for n in (64,128):
    out[f'margins_n{n}']=[float(x) for x in control.stability_margins(load(n)[0,0])]
r=load(64).frequency_response([0.1,1.0,10.0]).complex
out['fresp_n64']=[[[[float(x.real),float(x.imag)] for x in r[i,j]] for j in range(r.shape[1])] for i in range(r.shape[0])]
json.dump(out,open('tests/fixtures/large_n.json','w'))
