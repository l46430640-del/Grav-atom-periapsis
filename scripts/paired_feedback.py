"""Feed the change in matched m=2 amplitudes, orbital force and radiated spin into migration."""
from functools import lru_cache
import argparse
import json

from selection_migration import DATA, system, StaticCloudTide, moving_history
from passage_dispersion import orbital_kernels
from passage_response import disabled
from grav_atom.research_static_tide import StaticTideTable, angular_factors
from grav_atom.research_cloud_scattering import coulomb_waves, free_response
from grav_atom.research_collective_mode import angular
from grav_atom.research_axis_response import continuum_vectors
import numpy as np


def neighbors():
    p=json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['parameters']
    s=StaticCloudTide(p['cloud'],p['alpha'],p['spin'],source_lmax=7)
    with np.load(DATA/'paired_vertices.npz') as f:
        aa,ee,labels=f['a'],f['e'],f['labels']
    grid=s.grid
    parent=s.background['fields']
    local=s.cloud*(1/grid.r-grid.potential(sum(abs(v)**2 for v in parent.values()),0))
    result=[]
    for a in aa:
        basis=[]
        for h in (1,2):
            en=s.diagnostics['chemical']+h*a**(-1.5)
            waves=coulomb_waves(grid,(2,4),en,1+s.cloud,outgoing=True)
            rad={}
            for l in (2,4):
                b=waves[l]['normalized']
                for it in range(20):
                    upd=waves[l]['normalized']+free_response(grid,{l:local*b},waves,en).values[l]
                    if np.max(abs(upd-b))<1.e-11: break
                    b=upd
                else: raise ArithmeticError('Central scattering state failed to converge')
                rad[l]=upd*grid.w*grid.r**2
            basis.append(rad)
        row=[]
        for e in ee:
            kernels=orbital_kernels(a,e,grid.r,np.array([1,2]),6,order=64)
            blocks=np.zeros((2,len(labels),3,2),complex)
            for k,(L,b) in enumerate(labels):
                for j,l in enumerate((2,4)):
                    for m in range(1,min(l,3)+1):
                        leg=sum(angular(l,m,lp,1,int(L),m-1)*field for lp,field in parent.items())
                        for h in range(2):
                            blocks[h,k,m-1,j]=np.dot(basis[h][l]*leg,kernels[int(L),int(b)][h])
            row.append(blocks)
        result.append(row)
    return StaticTideTable((aa,ee),np.array(result),labels)


class MatchedResponse:
    def __init__(self,base,tab,side):
        self.base,self.tab,self.side=base,tab,side
        self.extra=lru_cache(maxsize=1)(self._extra)
        self.max_mismatch=0.

    def _extra(self,a,e,i,w):
        c=self.tab.spline([a,e])
        d=self.tab.spline([a,e],nu=(0,1))
        co=np.conj(angular_factors(self.tab.labels,i,w))
        v=np.einsum('dk,hkcl->dhcl',co,c)
        v=np.concatenate((v,np.einsum('k,hkcl->hcl',co[0],d)[None,:,:,:]),axis=0)
        sph,full=v[:,:,0,:],v[:,:,1,:]
        g=[]
        for x in (sph,full):
            z=np.sum(x[0].conj()*x,axis=2)
            g.append(2*np.pi*np.array([z[0].real.sum(),np.dot(z[0].real,[1,2]),
                -z[2].imag.sum(),z[0].real.sum(),-z[1].imag.sum(),z[3].imag.sum()]))
        rates=g[1]-g[0]
        b=self.side.spline([a,e])
        sides=[]
        for m in (1,2,3):
            factors=np.zeros(len(self.tab.labels),complex)
            keep=[n for n,(L,k) in enumerate(self.tab.labels) if L>=abs(m-1)]
            factors[keep]=angular_factors([self.tab.labels[n] for n in keep],i,w,magnetic_row=m-1)[0]
            sides.append(np.einsum('k,hkl->hl',factors,b[:,:,m-1,:]))
        self.max_mismatch=max(self.max_mismatch,float(np.max(abs(sides[1]-sph[0]))))
        if self.max_mismatch>2.e-7: raise ArithmeticError(f'Inconsistent spherical phase: {self.max_mismatch}')
        delta=full[0]-sph[0]
        # Only adjacent m interfere in the radiated transverse angular momentum.
        ell=np.array([2,4])
        ladder=np.sum(np.sqrt((ell-1)*(ell+2))*delta.conj()*sides[0]+
                      np.sqrt((ell-2)*(ell+3))*sides[2].conj()*delta)
        Jout=np.r_[2*np.pi*ladder.real,2*np.pi*ladder.imag,2*rates[0]]
        T=np.array([rates[4],(np.cos(i)*rates[3]-rates[2])/np.sin(i),rates[3]])
        return rates,Jout,T-Jout

    def rates(self,a,e,i,w,averaged=False):
        assert not averaged
        v=self.base.rates(a,e,i,w)
        keys=('number','energy','normal_torque','axial_torque','node_torque','eccentric_connection')
        return {k:v[k]+d for k,d in zip(keys,self.extra(a,e,i,w)[0])}

    def angular_fluxes(self,a,e,i,w,node,averaged):
        original=np.array(continuum_vectors(self.base,a,e,i,w,node,averaged))
        c,s=np.cos(node),np.sin(node)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        return original+np.array(self.extra(a,e,i,w)[1:])@R.T


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without-slow-wave',action='store_true')
    off=parser.parse_args().without_slow_wave
    with np.load(DATA/'paired_vertices.npz') as f:
        tab=StaticTideTable((f['a'],f['e']),f['vertices'],f['labels'])
    s=system(1.e-4,False,monopole=True)
    if off:
        s=disabled(s)
    resp=MatchedResponse(s.ion,tab,neighbors())
    dst=DATA/('paired_without_slow_wave.json' if off else 'paired_feedback.json')
    out=json.loads(dst.read_bytes()) if dst.is_file() else {}
    for w in ((150.,93.) if off else (150.,137.5,93.)):
        for tag in ('corrected','central'):
            key=f'{w:g}-{tag}'
            if key in out: continue
            s.ion=resp if tag=='corrected' else resp.base
            r=moving_history(s,delta_e=0.,delta_omega=np.deg2rad(w-90),preparation='zero',max_step=8.,
                             tolerance=2.e-9,budget=650.,samples=1001,retain_samples=True)
            assert r['maximum_energy_error']<1.e-9 and r['maxima']['angular_error']<1.e-9
            row={k:r[k] for k in ('final_s','final_cycles','horizon_fraction','ionization_fraction',
                                    'maximum_energy_error','omega_range','e_range')}
            row.update(share=row['horizon_fraction']/(row['horizon_fraction']+row['ionization_fraction']),
                       maximum_angular_error=r['maxima']['angular_error'],phase_check=resp.max_mismatch)
            out[key]=row
            dst.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
            print(key,row['share'],resp.max_mismatch,flush=True)


if __name__=='__main__':
    main()
