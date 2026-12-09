"""Phase-matched outgoing m=2 waves at positive harmonics one and two."""
import argparse
from functools import lru_cache
import json

from selection_migration import DATA, StaticCloudTide
from grav_atom import research_cloud_scattering as sc
import numpy as np


def readtrack(angle):
    case=json.loads((DATA/'passage_response.json').read_bytes())[angle]['on']
    return dict(zip(case['columns'],np.array(case['track']).T))


def point(tide, a,e,i,w):
    out=[]
    for h in (1,2):
        responses=[tide.negative_harmonic(a,e,i,w,-h,return_amplitudes=True,derivative=k)
                   for k in (0,1,2)]
        def unpack(k):
            return np.array([[complex(*v) for v in r[k].values()] for r in responses])
        v=unpack('spherical')
        dv=unpack('amplitude')-v
        quad=unpack('quadrupole_increment')
        def metrics(x):
            return 2*np.pi*np.array([np.vdot(x[0],x[0]).real,-np.vdot(x[0],x[1]).imag,
                                     -np.vdot(x[0],x[2]).imag])
        def bound(x,y):
            nx,ny=np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)
            return 2*np.pi*(nx[0]*ny+ny[0]*nx+ny[0]*ny)
        out.append(dict(h=h,spherical=metrics(v).tolist(),matched=metrics(v+dv).tolist(),
                        quadrupole_linear=(metrics(v+quad)-metrics(v)-metrics(quad)).tolist(),
                        bound=bound(v,dv).tolist(),dispersion=responses[0]['dispersive_response'],
                        work_closure=responses[0]['relative_work_error'],
                        amplitudes={k:responses[0][k] for k in ('amplitude','spherical','quadrupole_increment')}))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--intervals',type=int,default=16)
    p.add_argument('--angles',nargs='+',default=['150','137.5'])
    p.add_argument('--refine',action='store_true')
    opts=p.parse_args()
    par=json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['parameters']
    l=6 if opts.refine else 4
    tide=StaticCloudTide(par['cloud'],par['alpha'],par['spin'],size=32 if opts.refine else 28,
                         order=64 if opts.refine else 48,response_lmax=l,source_lmax=l+3)
    # The three angular derivatives use exactly the same radial Green function.
    waves=sc.coulomb_waves
    @lru_cache(maxsize=3)
    def cached(ls,en,z,tol):
        return waves(tide.grid,ls,en,z,tolerance=tol,outgoing=True)
    def provider(grid,ls,en,z,*,tolerance,outgoing):
        assert grid is tide.grid and outgoing
        return cached(tuple(ls),en,z,tolerance)
    sc.coulomb_waves=provider
    dst=DATA/('matched_escape_refined.json' if opts.refine else 'matched_escape.json')
    result=json.loads(dst.read_bytes()) if dst.is_file() else {}
    for w0 in opts.angles:
        trace=readtrack(w0)
        rows=result.setdefault(w0,{})
        for idx in np.rint(np.linspace(0,len(trace['a'])-1,opts.intervals+1)).astype(int):
            if str(idx) in rows: continue
            a,e,i,w=[trace[k][idx] for k in ('a','e','inclination','omega')]
            rows[str(idx)]=dict(s=trace['s'][idx],a=a,e=e,I=i,w=w,waves=point(tide,a,e,i,w))
            dst.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
            print(w0,idx,flush=True)


if __name__=='__main__':
    main()
