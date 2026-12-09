"""A discrete ensemble entering from larger radius, before the inner bound resonance."""
import argparse
import json

from selection_migration import (DATA, RUNS, StaticCloudTide, NegativeTideTable, CombinedResponse,
    ResponseTable, PoleTide, system, labels, vertex, eccentric_projection, moving_history)
from grav_atom.research_periapsis_migration import equilibrium
from grav_atom.research_cloud_secular import hamiltonian, derivatives
from scipy.integrate import trapezoid
from scipy.optimize import brentq
import numpy as np


A0, AF, E0 = 3.40, 3.09, .54
AXES = [np.array([3.065,3.12,3.18,3.24,3.30,3.36,3.42]),
        np.array([.00015,.025,.065,.12,.19,.28,.38,.46,.54,.62,.69,.75,.797])]
PACK = DATA/'incoming_response.npz'


def grid():
    ref = json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']
    p = ref['parameters']
    args=p['cloud'],p['alpha'],p['spin']
    full,dip=StaticCloudTide(*args),StaticCloudTide(*args,source_lmax=1)
    weights=full.slow_pole()['weights']
    cache=RUNS/'incoming-v1'
    cache.mkdir(parents=True,exist_ok=True)
    arrays={k:[] for k in ('ion','neg','pole')}
    for ia,a in enumerate(AXES[0]):
        row={k:[] for k in arrays}
        for ie,e in enumerate(AXES[1]):
            path=cache/f'{ia}-{ie}.npz'
            if not path.is_file():
                proj=eccentric_projection(a,e,maximum_harmonic=16,ell_max=8,order=24,anomaly_order=32)
                neg=[[(1 if i==0 else -1)*np.sqrt(dip.sink)*np.array(
                    dip.negative_harmonic(a,e,i,0.,h)['closed_origin_amplitude'])
                    for i in (0.,np.pi)] for h in (-2,-1)]
                np.savez_compressed(path,a=a,e=e,ion=vertex(proj),neg=neg,
                                    pole=full.coefficients(a,e,weights=weights),channels=labels(proj))
            with np.load(path) as d:
                assert d['a']==a and d['e']==e
                if ia==ie==0:
                    channels=d['channels']
                np.testing.assert_array_equal(d['channels'],channels)
                for k in row:
                    row[k].append(d[k])
        for k in row:
            arrays[k].append(row[k])
        print('radius',a,flush=True)
    np.savez_compressed(PACK,a=AXES[0],e=AXES[1],channels=channels,**arrays)


def model():
    s=system(1.e-4,False)
    nu=json.loads((DATA/'formed_periapsis.json').read_bytes())['negative_grids'][0]['reference_frequency']
    with np.load(PACK) as d:
        axes=(d['a'],d['e'])
        s.ion=ResponseTable.from_arrays(axes,d['channels'],d['ion'])
        s.pole=PoleTide(axes,d['pole'],s.pole.labels,s.pole.frequency,s.pole.width)
        s.absorption=CombinedResponse(*[NegativeTideTable(axes,d['neg'][:,:,i],h,reference_frequency=nu)
                                         for i,h in enumerate((-2,-1))])
    return s


def deep_swings(w):
    # Count complete oscillations around either high-latitude direction.
    phase=(w%np.pi)-np.pi/2
    upward=np.where((phase[:-1]<0)&(phase[1:]>=0)&(abs(np.diff(w))<np.pi/2)&
                    (np.diff(phase)>0)&(np.diff(phase)<np.pi/2))[0]+1
    peaks=[np.rad2deg(max(abs(phase[i:j+1]))) for i,j in zip(upward,upward[1:])]
    return any(a<15 and b<15 for a,b in zip(peaks,peaks[1:])),min(peaks,default=90.)


def run(s,w,compare=False):
    jz=np.sqrt(1-E0**2)*np.cos(np.deg2rad(84.))
    args=(s.cloud,s.alpha,s.spin)
    center=equilibrium(A0,jz,*args,s.model)
    hj=lambda e: derivatives(A0,e,0.,jz,*args,model=s.model)[0]
    saddle=brentq(hj,.0001,center['e']) if hj(.0001)*hj(center['e'])<0 else 0.
    H=lambda e,w: hamiltonian(A0,e,w,jz,*args,model=s.model)
    initial_lib=bool(H(E0,np.deg2rad(w))>H(saddle,0.))
    r=moving_history(s,a=A0,afinal=AF,jz=jz,delta_e=E0-center['e'],delta_omega=np.deg2rad(w-90),
                     preparation='zero',tolerance=3.e-10 if compare else 2.e-9,
                     max_step=5. if compare else 10.,budget=650.,
                     samples=4001,retain_samples=True)
    assert r['maximum_energy_error']<1.e-9 and r['maxima']['angular_error']<1.e-9
    col=lambda k:np.array([v[k] for v in r['samples']])
    om,t=col('omega'),col('s')/s.cloud
    deep,peak=deep_swings(om)
    assert deep==deep_swings(om[::2])[0]
    output=dict(angle=w,initial_libration=initial_lib,deep=bool(deep),minimum_swing_deg=peak,
                e_range=r['e_range'],net_turns=(om[-1]-om[0])/(2*np.pi))
    for name,a in [('entrance_to_reference',3.25),('to_reference_end',3.10),('full',AF)]:
        radius=col('a')
        assert np.all(np.diff(radius)<0)
        # Integrate up to each crossing, including its interpolated final time.
        tf=np.interp(a,radius[::-1],t[::-1])
        y=1-(np.sin(col('inclination'))*np.sin(om))**2
        ix=t<tf
        G=trapezoid(np.r_[y[ix],np.interp(tf,t,y)],x=np.r_[t[ix],tf])
        h,esc=[np.interp(tf,t,col(k)) for k in ('horizon_fraction','ionization_fraction')]
        output[name]=dict(a=a,tau=tf,H=h,escape=esc,share=h/(h+esc),projection=G)
    keys=('s','a','e','inclination','omega','horizon_fraction','ionization_fraction')
    if compare:
        from passage_response import diag
        for key,stride in [('history',1),('thinned',2)]:
            output[key]=diag(s,r,stride)
        output['negative_horizon_fraction']=r['negative_horizon_fraction']
        return output
    output.update(columns=keys,track=[[p[k] for k in keys] for p in r['samples'][::10]])
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angles',nargs='+',type=float,default=list(np.arange(0.,180.,15.)))
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--midpoints',action='store_true',help='Interleave a second equally spaced family.')
    group.add_argument('--near-release',action='store_true',help='Follow two additional angles inside the entrance separatrix, outside the uniform sample.')
    group.add_argument('--compare-waves',action='store_true',help='Resolve the driving and wave buildup on two incoming trajectories.')
    opts=parser.parse_args()
    if not PACK.is_file():
        grid()
    s=model()
    out=DATA/('incoming_waves.json' if opts.compare_waves else 'incoming_release.json' if opts.near_release else
              'incoming_midpoints.json' if opts.midpoints else 'incoming_passage.json')
    rec=json.loads(out.read_bytes()) if out.exists() else dict(a0=A0,af=AF,e0=E0,I_deg=84.,cases={})
    for w in ([45.,135.] if opts.compare_waves else [32.5,35.] if opts.near_release else
              np.asarray(opts.angles)+(7.5 if opts.midpoints else 0.)):
        key=f'{w:g}'
        if key in rec['cases']:
            continue
        try:
            row=run(s,w,opts.compare_waves)
        except (ValueError,ArithmeticError,TimeoutError,RuntimeError) as err:
            row=dict(angle=w,error=str(err))
        rec['cases'][key]=row
        out.write_text(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
        print(w,row.get('error',row.get('full')),flush=True)
