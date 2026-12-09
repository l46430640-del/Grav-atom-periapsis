"""Follow particle destinations while changing the entrance orbit of one binary."""
import argparse
import json
from pathlib import Path

from selection_migration import DATA, system
from grav_atom.research_moving_axes import moving_history
from grav_atom.research_periapsis_migration import equilibrium
import numpy as np


def entries():
    # Keep the reference eccentricity when varying tilt and the reference tilt
    # when varying eccentricity. Angles here are absolute arguments of periapsis.
    for omega in (110., 130., 137.5):
        yield 'direction', None, None, omega
    for inc in (80., 87.):
        for omega in (93., 150.):
            yield 'inclination', None, inc, omega
    for de in (-.05, .05):
        yield 'eccentricity', de, None, 93.


def integrate(s, kind, de, inc, omega, ref_e, ref_i):
    e0 = ref_e + (de or 0.)
    inc = ref_i if inc is None else inc
    jz = np.sqrt(1-e0**2)*np.cos(np.deg2rad(inc))
    center = equilibrium(3.25, jz, s.cloud, s.alpha, s.spin, s.model)
    r = moving_history(s, jz=jz, delta_e=e0-center['e'],
        delta_omega=np.deg2rad(omega-90.), preparation='zero',
        tolerance=2e-9, max_step=8., budget=450., samples=2001, retain_samples=True)
    path = r['samples']
    angles = np.asarray([v['omega'] for v in path])
    a = np.array([v['a'] for v in path])
    h, esc = r['horizon_fraction'], r['ionization_fraction']
    if not (np.all(np.diff(a)<0) and abs(a[-1]-3.10)<1e-10
            and r['e_range'][0]>.001 and r['e_range'][1]<.78
            and r['maximum_energy_error']<1e-9 and r['maxima']['angular_error']<1e-9):
        raise ArithmeticError('Orbit or flux balance outside the archived model')
    return dict(variation=kind, e0=e0, inclination_deg=inc, omega_deg=omega,
        jz0=jz, center_e=center['e'], final_a=a[-1], final_s=r['final_s'],
        horizon_fraction=h, ionization_fraction=esc, horizon_share=h/(h+esc),
        omega_range_deg=np.rad2deg([min(angles),max(angles)]).tolist(),
        net_turns=(angles[-1]-angles[0])/(2*np.pi), e_range=r['e_range'],
        maximum_energy_error=r['maximum_energy_error'], maximum_angular_error=r['maxima']['angular_error'],
        samples=[{k:v[k] for k in ('s','a','e','jz','omega','excitation','horizon_fraction',
                                   'negative_horizon_fraction','ionization_fraction')} for v in path[::10]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA/'selection_destinations.json')
    args = parser.parse_args()
    s = system(1.e-4, False)
    params = json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['parameters']
    ref_e = equilibrium(3.25, params['jz0'], s.cloud, s.alpha, s.spin, s.model)['e']
    ref_i = np.rad2deg(np.arccos(params['jz0']/np.sqrt(1-ref_e**2)))
    out = dict(q=s.q, cloud=s.cloud, alpha=s.alpha, spin=s.spin, preparation='zero',
               initial_a=3.25, final_a=3.10, continuum='Coulomb', cases=[])
    for case in entries():
        row = integrate(s, *case, ref_e, ref_i)
        out['cases'].append(row)
        print(row['variation'],row['e0'],row['inclination_deg'],row['omega_deg'],
              row['horizon_share'],row['net_turns'],flush=True)
    args.output.write_text(json.dumps(out, allow_nan=False, separators=(',',':'))+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
