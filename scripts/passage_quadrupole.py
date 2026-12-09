"""First-order scattering by the cloud quadrupole in all retained continuum channels."""
import argparse
import json

from passage_dispersion import regular, orbital_kernels
from selection_migration import DATA, system
from matched_escape import readtrack
from grav_atom.research_collective_mode import RadialGrid, angular
from grav_atom.research_cloud_scattering import free_response
from grav_atom.research_monopole_continuum import exterior_basis
from grav_atom.research_static_tide import rotation_spectrum
from scipy.integrate import solve_ivp, simpson
from scipy.interpolate import make_interp_spline, NdBSpline
from scipy.special import gammainc
import numpy as np


def panels(order,outer):
    grid=RadialGrid(order)
    edges=np.unique(np.r_[0.,.5,1.,2.,np.arange(4.,outer,4.),outer])
    x,w=np.polynomial.legendre.leggauss(order)
    grid.half=np.diff(edges)/2
    grid.panels=len(grid.half)
    grid.w=(grid.half[:,None]*w).ravel()
    grid.r=((edges[1:,None]+edges[:-1,None])/2+grid.half[:,None]*x).ravel()
    return grid


def radial_tests(a,hs,grid,lmax):
    r=grid.r
    energy=-.125+hs*a**(-1.5)
    norm=regular(energy,r,lmax)
    # P2 coefficient of the potential per unit mass of a normalized 211 cloud.
    phi2=(720*gammainc(7,r)/r**3+r*r*(1+r)*np.exp(-r))/120
    tests,ls={},np.arange(lmax+1)
    for ih,en in enumerate(energy):
        k=np.sqrt(2*en)
        outer=2*sum(grid.half)
        fg=exterior_basis(en,1.,outer,lmax)
        def rhs(x,y):
            v,dv=y.reshape(2,-1)
            return np.r_[dv,(ls*(ls+1)/x**2-2/x-k*k)*v]
        sol=solve_ivp(rhs,(outer,r[0]),fg[:,:,1].T.ravel(),t_eval=r[::-1],
                      rtol=1.e-10,atol=1.e-12,method='DOP853')
        if not sol.success: raise ArithmeticError(sol.message)
        g=sol.y[:len(ls),::-1]
        f=norm[ih]*r*np.sqrt(np.pi*k/2)
        for l in ls:
            pair={l:dict(regular=f[l],outgoing=g[l]+1j*f[l])}
            for lo in range(max(0,l-2),min(lmax,l+2)+1):
                if (lo-l)%2: continue
                # The outgoing radial Green kernel is symmetric under exchange
                # of its two radii (transpose, not complex conjugation).
                field=free_response(grid,{l:phi2*norm[ih,lo]},pair,en)
                tests[ih,l,lo]=field.values[l]
    return norm,tests


def build(refined):
    grid=panels(32 if refined else 22,128 if refined else 96)
    lmax=10 if refined else 8
    hs=np.arange(1,17)
    aa=np.linspace(3.098,3.252,6 if refined else 4)
    ee=np.linspace(.01,.76,15 if refined else 10)
    rows=[(l,o,L,k) for l in range(lmax+1) for o in range(max(0,l-2),min(lmax,l+2)+1)
          if (o-l)%2==0 for L in (l-1,l+1) if L>=0 for k in range(-L,L+1,2)]
    allrows=[]
    measure=grid.w*grid.r**3*np.exp(-grid.r/2)/(2*np.sqrt(6))
    for a in aa:
        norm,tests=radial_tests(a,hs,grid,lmax)
        ker=np.asarray([[tests[h,l,o] for l,o,L,k in rows] for h in range(len(hs))])
        line=[]
        for e in ee:
            orbital=orbital_kernels(a,e,grid.r,hs,lmax,order=48 if refined else 36)
            src=np.stack([orbital[L,k] for l,o,L,k in rows],axis=1)*measure
            d=np.einsum('hjr,hjr->hj',src,norm[:,[l for l,o,L,k in rows]])*np.array([l==o for l,o,L,k in rows])
            b=np.einsum('hjr,hjr->hj',src,ker)
            line.append(np.stack((d,b),axis=-1))
        allrows.append(line)
    sa=make_interp_spline(aa,np.array(allrows),axis=0)
    se=make_interp_spline(ee,sa.c,axis=1)
    return NdBSpline((sa.t,se.t),np.swapaxes(se.c,0,1),(3,3),extrapolate=False),rows,lmax


def sample(trace,model,eps):
    spline,indices,lmax=model
    arrays=[]
    for j,(l,o,L,k) in enumerate(indices):
        for m in range(-min(l,o),min(l,o)+1):
            if abs(m-1)>L: continue
            g=angular(l,m,1,1,L,m-1)
            if not g: continue
            q2=np.sqrt(4*np.pi/5)*angular(o,m,l,m,2,0)
            arrays.append((j,L,k,m-1,o*o+o+m,g,eps*q2))
    j,L,k,M,idx=[np.array([int(x[p]) for x in arrays]) for p in range(5)]
    co,quad=np.array(arrays).T[-2:]
    order=np.argsort(idx)
    starts=np.r_[0,np.flatnonzero(np.diff(idx[order]))+1]
    mm=np.array([m for l in range(lmax+1) for m in range(-l,l+1)])[idx[order][starts]]
    vals=[]
    for a,e,i,w in zip(*[trace[n] for n in ('a','e','inclination','omega')]):
        table=spline([a,e]); de=spline([a,e],nu=(0,1))
        if not np.isfinite(table).all(): raise ValueError('Quadrupole grid does not cover the orbit')
        ang=np.zeros((3,len(j)),complex)
        for rank in range(lmax+2):
            mask=L==rank
            t,V=rotation_spectrum(rank)
            phase=np.exp(-1j*i*t)
            u=(V*phase)@V.T
            du=(V*(-1j*t*phase))@V.T
            z=np.exp(-1j*k[mask]*w)*co[mask]
            ang[0,mask]=u[rank+M[mask],rank+k[mask]]*z
            ang[1,mask]=du[rank+M[mask],rank+k[mask]]*z
        ang[2]=-1j*k*ang[0]
        direct,change=[],[]
        for b in (0,1):
            values=table[:,j,b]*(quad if b else 1.)
            arr=[values*p for p in ang]+[de[:,j,b]*ang[0]*(quad if b else 1.)]
            block=np.add.reduceat(np.stack(arr)[:,:,order],starts,axis=2)
            (direct if b==0 else change).extend(block)
        def rates(left,right):
            c=left[0].conj()
            p=(c*right[0]).real
            return 2*np.pi*np.array([p.sum(),(p.sum(axis=1)*np.arange(1,17)).sum(),
                 -(c*right[2]).imag.sum(),(p*(mm-1)).sum(),-(c*right[1]).imag.sum(),
                 (c*right[3]).imag.sum()])
        vals.append([rates(direct,direct),rates(direct,change)+rates(change,direct),rates(change,change)])
    return np.array(vals)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refine',action='store_true');opts=p.parse_args()
    model=build(opts.refine);s=system(1.e-4,False)
    out={}
    for angle in ('150','137.5'):
        tr=readtrack(angle)
        v=sample(tr,model,s.cloud)
        tau=tr['s']/s.cloud
        expected=np.array([[d[k] for k in ('number','energy','normal_torque','axial_torque','node_torque','eccentric_connection')]
                           for d in [s.ion.rates(a,e,i,w) for a,e,i,w in zip(tr['a'],tr['e'],tr['inclination'],tr['omega'])]])
        integ=lambda y:simpson(y,x=tau,axis=0)
        out[angle]=dict(columns=['number','energy','normal_torque','axial_torque','node_torque','eccentric_connection'],
            baseline=integ(v[:,0]).tolist(),total_change=integ(v[:,1]).tolist(),
            absolute_change=integ(abs(v[:,1])).tolist(),absolute_base=integ(abs(v[:,0])).tolist(),
            squared_correction=integ(abs(v[:,2])).tolist(),
            central_disagreement=(integ(abs(v[:,0]-expected))/np.maximum(integ(abs(expected)),integ(expected[:,0])*1.e-4)).tolist(),
            half_change=simpson(v[::2,1],x=tau[::2],axis=0).tolist())
        print(angle,out[angle],flush=True)
    dst=DATA/('passage_quadrupole_refined.json' if opts.refine else 'passage_quadrupole.json')
    dst.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
