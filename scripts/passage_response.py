"""Particle counts on a prescribed history and phase with the slow tide removed."""
import argparse
import json
from copy import copy

from selection_migration import DATA, system
from grav_atom.research_moving_axes import moving_history
from grav_atom.research_static_tide import angular_factors
import numpy as np
from scipy.integrate import simpson


def disabled(s):
    other = copy(s)
    other.pole = copy(s.pole)
    def zero(*args, **kwargs):
        return {k:np.zeros(1, complex) for k in ('f','a','e','inclination','omega')}
    other.pole.source = zero
    return other


def diag(s, run, step):
    rows = run['samples'][::step]
    def col(k):
        return np.asarray([r[k] for r in rows])
    tau, a, e, om, inc = col('s')/s.cloud, col('a'), col('e'), col('omega'), col('inclination')
    delta = s.frequencies[0]+s.beta*s.spin*(np.cos(col('relative_tilt'))-1)
    nu = np.gradient(col('node'),tau,edge_order=2)
    c = s.pole.spline(np.column_stack([a,e]))
    angular = np.array([angular_factors(s.pole.labels,i,w)[0] for i,w in zip(inc,om)])
    terms = c*angular*(s.pole.frequency/np.sqrt(s.gamma))
    dip = np.array([l==1 for l,m in s.pole.labels])
    g2 = 1-(np.sin(inc)*np.sin(om))**2
    def integral(y):
        return float(simpson(y,x=tau))
    def instant(f, freq):
        return integral(s.q**2*s.gamma*abs(f)**2/(freq**2+(s.gamma/2)**2))
    return dict(projection=integral(g2), static_dipole=instant(terms[:,dip].sum(axis=1),delta-nu),
                static_corotating=instant(terms.sum(axis=1),delta-nu),
                static_fixed=instant(terms.sum(axis=1),delta),
                occupation_integral=integral(s.gamma*col('excitation')),
                time_fraction_e_below_point2=integral((e<.2).astype(float))/tau[-1],
                geometric_fraction_e_below_point2=integral(g2*(e<.2))/integral(g2))


def trial(s,w,on,fine):
    options = dict(delta_e=0.,delta_omega=np.deg2rad(w-90),preparation='zero',retain_samples=True,
                   samples=4001 if on else 101,tolerance=2.e-10 if fine else 2.e-9,
                   max_step=3. if fine else 8.,budget=550.)
    run = moving_history(s if on else disabled(s),**options)
    assert run['maximum_energy_error'] < 1.e-9 and run['maxima']['angular_error'] < 1.e-9
    row = {k:run[k] for k in ('final_s','final_cycles','e_range','horizon_fraction','ionization_fraction',
                              'negative_horizon_fraction','maximum_energy_error')}
    if on:
        for stride in (1,2):
            row['history' if stride==1 else 'thinned'] = diag(s,run,stride)
        # Retain the moving frame data needed to reproduce the fixed-path comparison.
        keys = ('s','a','e','inclination','omega','node','relative_tilt','excitation',
                'horizon_fraction','ionization_fraction','negative_horizon_fraction','cycles')
        row['columns'] = keys
        row['track'] = [[p[k] for k in keys] for p in run['samples'][::4]]
    else:
        assert all(p['excitation']==0 for p in run['samples'])
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angles',type=float,nargs='+',default=[93.,150.,130.,137.5])
    p.add_argument('--fine',action='store_true')
    args=p.parse_args()
    s=system(1.e-4,False)
    dst=DATA/'passage_response.json'
    data=json.loads(dst.read_bytes()) if dst.is_file() else {}
    for w in args.angles:
        case=data.setdefault(f'{w:g}',{})
        for on in (True,False):
            key=('on' if on else 'off')+('_fine' if args.fine else '')
            if key in case:
                continue
            case[key]=trial(s,w,on,args.fine)
            tmp=dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')
            tmp.replace(dst)
            r=case[key]
            print(w,key,r['final_cycles'],r['horizon_fraction'],flush=True)


if __name__=='__main__':
    main()
