"""Reconstruct the fixed-path comparisons and summarize the two interlaced angle samples."""
import argparse
import json
import numpy as np

from incoming_passage import DATA, E0, StaticCloudTide, deep_swings, eccentric_projection, model
from grav_atom.research_inclined_ionization import coherent_flux
from grav_atom.research_static_tide import angular_factors
from passage_dispersion import principal


def read(name):
    return json.loads((DATA/(name+'.json')).read_bytes())


def compare_grid():
    s=model()
    full=StaticCloudTide(s.cloud,s.alpha,s.spin)
    dip=StaticCloudTide(s.cloud,s.alpha,s.spin,source_lmax=1)
    weights=full.slow_pole()['weights']
    checks=[]
    for a,e,w in [(3.385,.56,70.),(3.20,.052,155.),(3.105,.72,38.)]:
        i,w=np.deg2rad([84.,w])
        proj=eccentric_projection(a,e,maximum_harmonic=16,ell_max=8,order=36,anomaly_order=56)
        direct=coherent_flux(proj,i,w)
        rates=s.ion.rates(a,e,i,w)
        native=full.coefficients(a,e,weights=weights)@angular_factors(full.labels,i,w)[0]
        interp=s.pole.spline([a,e])@angular_factors(full.labels,i,w)[0]
        neg=sum(dip.negative_harmonic(a,e,i,w,h)['horizon_number_first_order'] for h in (-1,-2))
        errors=[rates['number']/direct['population_coefficient']-1,
                rates['energy']/direct['energy_coefficient']-1,abs(interp/native-1),
                s.absorption.rates(a,e,i,w)['number']/neg-1]
        checks.append(dict(a=a,e=e,I=i,w=w,relative_errors=errors))
    print(checks)
    assert np.max(np.abs([r['relative_errors'] for r in checks]))<.015
    data=dict(columns=['escape rate','orbital work','complex slow drive','fast horizon rate'],points=checks)
    (DATA/'incoming_validation.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')


def family(rows,C):
    counts=[]
    for row in rows:
        assert 'error' not in row
        track=dict(zip(row['columns'],np.array(row['track']).T))
        f=row['full']
        assert np.all(np.diff(track['a'])<0)
        np.testing.assert_allclose([track['a'][0],track['a'][-1],track['e'][0]],[3.4,3.09,E0],atol=1.e-10)
        np.testing.assert_allclose(track['horizon_fraction'][[0,-1]],[0.,f['H']],atol=1.e-13)
        assert np.all(np.diff(track['horizon_fraction'])>=0) and np.all(np.diff(track['ionization_fraction'])>=0)
        estimate=C*f['projection']
        counts.append((row['angle'],row['deep'],row['initial_libration'],row['net_turns'],f['share'],
                       estimate/(estimate+f['escape']),row['to_reference_end']['share']))
    a,deep,lib,turn,y,g,at_ref=np.array(counts).T
    return dict(count=len(y),deep_angles=a[deep.astype(bool)].tolist(),initially_librating=int(sum(lib)),
                released=a[(lib>0)&(abs(turn)>=1)].tolist(),horizon_majority=int(sum(y>.5)),
                wrong_destination=a[(y>.5)!=(g>.5)].tolist(),share_quartiles=np.percentile(y,[0,25,50,75,100]).tolist(),
                changed_since_reference_end=a[(y>.5)!=(at_ref>.5)].tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid',action='store_true',help='Also recompute independent orbital overlaps between grid nodes.')
    if p.parse_args().grid: compare_grid()
    t=np.linspace(0,10*np.pi,501)
    assert deep_swings(np.pi/2+.2*np.sin(t))[0] and not deep_swings(t)[0]
    x=np.linspace(0,3,31)
    np.testing.assert_allclose(principal(x,1+x,1.2),2.2*np.log(1.2/1.8)-3,atol=1.e-11)
    cases=read('passage_response')
    ref=cases['93']['on']
    C=ref['horizon_fraction']/ref['history']['projection']
    for case in cases.values():
        r=case['on']
        np.testing.assert_allclose(r['horizon_fraction'],r['history']['occupation_integral']+r['negative_horizon_fraction'],rtol=2.e-5)
    for angle in ('93','150'):
        case=cases[angle]
        diff=lambda suffix:case['on'+suffix]['final_cycles']-case['off'+suffix]['final_cycles']
        np.testing.assert_allclose(diff(''),diff('_fine'),atol=.01,rtol=0)
    for k,v in read('paired_feedback').items():
        assert v['maximum_energy_error']<1.e-9 and v['maximum_angular_error']<1.e-9
        assert v['phase_check']<2.e-7
    for k,matched in read('paired_passage').items():
        all_channels=read('passage_quadrupole_refined')[k]
        assert matched['abs_change'][0]<=matched['bound'][0]<.009*all_channels['absolute_base'][0]
    parts=[list(read(f)['cases'].values()) for f in ('incoming_passage','incoming_midpoints')]
    np.testing.assert_allclose(sorted(r['angle'] for r in parts[0]+parts[1]),np.arange(24)*7.5)
    extra=list(read('incoming_release')['cases'].values())
    for name,rows in zip(('coarse','midpoints','combined','additional'),[*parts,parts[0]+parts[1],extra]):
        print(name,family(rows,C))
    for k,v in read('incoming_waves')['cases'].items():
        ref=read('incoming_passage')['cases'][k]['full']
        np.testing.assert_allclose(v['full']['H'],ref['H'],rtol=2.e-4)
        h=[C*v['history']['projection'],v['history']['static_corotating']+v['negative_horizon_fraction'],v['full']['H']]
        print('incoming wave',k,'geometry, local wave, evolving wave:',[n/(n+ref['escape']) for n in h])


if __name__=='__main__':
    main()
