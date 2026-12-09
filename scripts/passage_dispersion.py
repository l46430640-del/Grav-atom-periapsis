"""Principal-value continuum energy shift at the boundary of periapsis libration."""
import json

from selection_migration import DATA, system
from grav_atom.research_cloud_secular import hamiltonian, derivatives
from grav_atom.research_collective_mode import angular
from grav_atom.research_inclined_ionization import rotated_amplitudes
from grav_atom.source_normalization import directed_companion_coefficient
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import gammaln, jv, loggamma
import numpy as np


def radial_grid(order,outer=64.,extra=()):
    edges=np.unique(np.r_[0.,.5,1.,2.,np.arange(4.,outer,3.),outer,extra])
    g,w=np.polynomial.legendre.leggauss(order)
    widths=np.diff(edges)/2
    return ((edges[1:,None]+edges[:-1,None])/2+widths[:,None]*g).ravel(),(widths[:,None]*w).ravel()


def regular(energies,r,ellmax=8,charge=1.):
    """Energy-normalized regular radial waves; include the attractive zero-energy limit."""
    ls=np.arange(ellmax+1)[None,:]
    en=np.asarray(energies)
    radial=np.empty((len(en),ellmax+1,len(r)))
    if en[0]==0:
        radial[0]=np.sqrt(2/r)*jv(2*ls.T+1,np.sqrt(8*charge*r))
    for group in np.array_split(np.flatnonzero(en>0),max(1,(len(en)+15)//16)):
        if not len(group): continue
        k=np.sqrt(2*en[group,None])
        eta=-charge/k
        logc=ls*np.log(2)-np.pi*eta/2+loggamma(ls+1+1j*eta).real-gammaln(2*ls+2)
        start=min(1.e-4,r[0]/2)
        lead=np.exp(logc+(ls+1)*np.log(k*start))*(1-charge*start/(ls+1))
        init=np.ones_like(lead)
        deriv=init*((ls+1)/start-charge/(ls+1))
        def rhs(x,y):
            f,df=y.reshape(2,*init.shape)
            return np.stack((df,(ls*(ls+1)/x**2-2*charge/x-k*k)*f)).ravel()
        sol=solve_ivp(rhs,(start,r[-1]),np.stack((init,deriv)).ravel(),t_eval=r,
                      method='DOP853',rtol=1.e-10,atol=1.e-12)
        if not sol.success: raise ArithmeticError(sol.message)
        f=sol.y.reshape(2,len(k),ellmax+1,-1)[0]
        radial[group]=f*(lead*np.sqrt(2/(np.pi*k)))[:,:,None]/r
    return radial


def orbital_kernels(a,e,r,hs,lmax,order=40):
    x,w=np.polynomial.legendre.leggauss(order)
    split=np.arccos(np.clip((1-r/a)/max(e,1.e-15),-1,1))
    width=np.column_stack((split,np.pi-split))/2
    u=((np.column_stack((split,np.pi+split))/2)[:,:,None]+width[:,:,None]*x).reshape(len(r),-1)
    mt=1-e*np.cos(u)
    weight=(width[:,:,None]*w/np.pi).reshape(len(r),-1)*mt
    v=np.arctan2(np.sqrt(1-e*e)*np.sin(u),np.cos(u)-e)
    mean=u-e*np.sin(u)
    R=a*mt
    out={}
    for L in range(lmax+2):
        pot=np.minimum(r[:,None],R)**L/np.maximum(r[:,None],R)**(L+1)
        if L==1: pot-=r[:,None]/R**2
        for k in range(-L,L+1,2):
            out[L,k]=-directed_companion_coefficient(L,k).real*np.einsum('hrk,rk->hr',
                np.cos(hs[:,None,None]*mean-k*v),weight*pot)
    return out


def spectral_density(a,e,inc,w,r,wr,waves,hs):
    lmax=waves.shape[1]-1
    ks=orbital_kernels(a,e,r,hs,lmax)
    xi=rotated_amplitudes(inc,w)
    measure=wr*r**3*np.exp(-r/2)/(2*np.sqrt(6))
    weights=np.zeros((len(hs),len(waves)))
    for l in range(lmax+1):
        proj={k:(v*measure)@waves[:,l,:].T for k,v in ks.items() if k[0] in (l-1,l+1)}
        for m in range(-l,l+1):
            val=np.zeros_like(weights,dtype=complex)
            for p in (-1,0,1):
                for L in (l-1,l+1):
                    if (L,m-p) in proj:
                        val+=xi[p+1]*angular(l,m,1,p,L,m-p)*proj[L,m-p]
            weights+=abs(val)**2
    return weights


def principal(energy,values,b):
    # Subtract the on-shell value before quadrature. A cubic minus its value
    # at b is divisible by E-b on the cell containing the pole.
    spline=CubicSpline(energy,values)
    g,w=np.polynomial.legendre.leggauss(12)
    width=np.diff(energy)[:,None]/2
    x=(energy[1:,None]+energy[:-1,None])/2+width*g
    wb=spline(b) if 0<b<energy[-1] else 0.
    integr=np.sum(w*width*(spline(x)-wb)/(b-x))
    return float(integr+wb*np.log(abs(b/(energy[-1]-b))))


def main():
    s=system(1.e-4,False)
    d=json.loads((DATA/'passage_response.json').read_bytes())['137.5']['on']
    track=dict(zip(d['columns'],np.array(d['track']).T))
    hs=np.arange(-16,17)
    output={}
    for tag,order,energies,lmax in [
        ('base',20,np.r_[np.arange(0,.121,.01),np.geomspace(.14,8.,82)],8),
        ('refined',32,np.r_[np.arange(0,.121,.005),np.geomspace(.126,16.,149)],10)]:
        r,wr=radial_grid(order)
        waves=regular(energies,r,lmax)
        def shift(a,e,w,z):
            inc=np.arccos(z/np.sqrt(1-e*e))
            W=spectral_density(a,e,inc,w,r,wr,waves,hs)
            b=-.125+hs*a**(-1.5)
            return s.cloud*s.q*sum(principal(energies,v,x) for x,v in zip(b,W))
        table=[]
        for ix in (0,350,660):
            a,e,w,i=[track[k][ix] for k in ('a','e','omega','inclination')]
            z=np.sqrt(1-e*e)*np.cos(i)
            args=(z,s.cloud,s.alpha,s.spin)
            hj=lambda ee:derivatives(a,ee,0.,*args,model=s.model)[0]
            es=brentq(hj,.0001,.54) if hj(.0001)*hj(.54)<0 else 0.
            gap=hamiltonian(a,e,w,*args,model=s.model)-hamiltonian(a,es,0.,*args,model=s.model)
            de=min(.0005,e/8)
            dgap=shift(a,e,w,z)-shift(a,es,0.,z)
            j,js=np.sqrt(1-e*e),np.sqrt(1-es*es)
            rate=-j/(e*np.sqrt(a))*(shift(a,e+de,w,z)-shift(a,e-de,w,z))/(2*de)
            critical=abs(gap/(np.sqrt(a)*(j-js)))
            table.append(dict(a=a,e=e,w=w,saddle_e=es,gap=gap,correction=dgap,
                              fractional_gap=dgap/gap,precession=rate,critical_rate=critical))
            print(tag,ix,table[-1],flush=True)
        output[tag]=table
    (DATA/'passage_dispersion.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
