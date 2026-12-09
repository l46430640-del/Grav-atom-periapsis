"""Interpolate coupled outgoing waves before adding magnetic paths or taking powers."""
import json
from functools import lru_cache

from matched_escape import DATA, StaticCloudTide, sc, readtrack
from selection_migration import RUNS
from grav_atom.research_static_tide import StaticTideTable, angular_factors
from scipy.integrate import simpson
import numpy as np


def build():
    p=json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['parameters']
    s=StaticCloudTide(p['cloud'],p['alpha'],p['spin'],response_lmax=4,source_lmax=7)
    aa=np.linspace(3.097,3.253,4); ee=np.linspace(.01,.76,10)
    old=sc.coulomb_waves
    @lru_cache(maxsize=3)
    def cached(ls,en,z,tol):
        return old(s.grid,ls,en,z,tolerance=tol,outgoing=True)
    def provider(grid,ls,en,z,*,tolerance,outgoing):
        assert grid is s.grid and outgoing
        return cached(tuple(ls),en,z,tolerance)
    sc.coulomb_waves=provider
    cache=RUNS/'paired-v1'
    cache.mkdir(parents=True,exist_ok=True)
    try:
        arr=[]
        for ia,a in enumerate(aa):
            row=[]
            for ie,e in enumerate(ee):
                path=cache/f'{ia}-{ie}.npz'
                if not path.is_file():
                    hs=[]
                    for h in (-1,-2):
                        co=[]
                        for k in range(len(s.labels)):
                            v=s.negative_harmonic(a,e,0.,0.,h,return_amplitudes=True,component=k)
                            co.append([[complex(*z) for z in v[key].values()] for key in
                                       ('spherical','amplitude','quadrupole_increment')])
                        hs.append(co)
                    np.savez_compressed(path,a=a,e=e,vertices=hs)
                with np.load(path) as d:
                    assert d['a']==a and d['e']==e
                    row.append(d['vertices'])
            arr.append(row)
            print('paired',a,flush=True)
        np.savez_compressed(DATA/'paired_vertices.npz',a=aa,e=ee,labels=s.labels,vertices=arr)
    finally:
        sc.coulomb_waves=old


def analyze():
    data=DATA/'paired_vertices.npz'
    if not data.exists(): build()
    with np.load(data) as d:
        tab=StaticTideTable((d['a'],d['e']),d['vertices'],d['labels'])
    dirs={}
    for angle in ('150','137.5'):
        tr=readtrack(angle)
        tau=tr['s']/json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['parameters']['cloud']
        rates=[];bounds=[];errors=[]
        anchors=json.loads((DATA/'matched_escape.json').read_bytes())[angle]
        for ix,(a,e,i,w) in enumerate(zip(tr['a'],tr['e'],tr['inclination'],tr['omega'])):
            ang=np.conj(angular_factors(tab.labels,i,w))
            coeff=tab.spline([a,e])
            v=np.einsum('dk,hkcl->dhcl',ang,coeff)
            de=np.einsum('k,hkcl->hcl',ang[0],tab.spline([a,e],nu=(0,1)))
            v=np.concatenate((v,de[None,:,:,:]),axis=0)
            ref,inc=v[:,:,0,:],v[:,:,1,:]-v[:,:,0,:]
            def bilinear(x,y):
                z=np.sum(x[0].conj()[None,:,:]*y,axis=2)
                return 2*np.pi*np.array([z[0].real.sum(),np.dot(z[0].real,[1,2]),
                    -z[2].imag.sum(),z[0].real.sum(),-z[1].imag.sum(),z[3].imag.sum()])
            rates.append(bilinear(ref,inc)+bilinear(inc,ref)+bilinear(inc,inc))
            B=np.linalg.norm(ref,axis=2);D=np.linalg.norm(inc,axis=2)
            local=2*np.pi*(B[0]*D+D[0]*B+D[0]*D)
            bounds.append([local[0].sum(),np.dot(local[0],[1,2]),local[2].sum(),
                           local[0].sum(),local[1].sum(),local[3].sum()])
            if str(ix) in anchors:
                for h,q in enumerate(anchors[str(ix)]['waves']):
                    for c,key in enumerate(('spherical','amplitude','quadrupole_increment')):
                        direct=np.array([complex(*z) for z in q['amplitudes'][key].values()])
                        errors.append(float(np.linalg.norm(v[0,h,c]-direct)))
        r=np.array(rates);b=np.array(bounds)
        dirs[angle]=dict(change=simpson(r,x=tau,axis=0).tolist(),abs_change=simpson(abs(r),x=tau,axis=0).tolist(),
            bound=simpson(b,x=tau,axis=0).tolist(),half_change=simpson(r[::2],x=tau[::2],axis=0).tolist(),
            maximum_vertex_difference=max(errors))
        print(angle,dirs[angle],flush=True)
    (DATA/'paired_passage.json').write_text(json.dumps(dirs,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    analyze()
