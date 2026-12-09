"""Use vacuum Kerr levels to set the scale of a finite-cloud sensitivity test."""
import argparse
import json
from pathlib import Path

from selection_destinations import DATA, equilibrium, integrate, system
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root


def vacuum_level(alpha, spin, ell, m, match_bohr):
    # In M=1 units use x=log(r-r_plus); integrate (R, dR/dx) from each end.
    rp = 1 + np.sqrt(1-spin**2)
    gap = 2*(rp-1)
    r_outer = 70/alpha**2
    match = np.log(match_bohr/alpha**2-rp)
    start = [-.125 if ell else -.126, 0. if ell else -alpha**3]

    def mismatch(parts):
        E = complex(*parts)
        freq = alpha*(1+alpha**2*E)
        k = alpha**2*np.sqrt(-E*(2+alpha**2*E))
        cos2 = (2*ell*(ell+1)-2*m*m-1)/((2*ell-1)*(2*ell+3))
        angular = ell*(ell+1) + (spin*k)**2*cos2
        def radial(x, state):
            R, Rx = state
            d = np.exp(x)
            r = rp+d
            u = gap+d
            K = (r*r+spin*spin)*freq-spin*m
            potential = (K/u)**2 - d/u*((alpha*r)**2+(spin*freq)**2-2*spin*m*freq+angular)
            return (Rx, -d/u*Rx-potential*R)

        inward = -1j*(2*rp*freq-spin*m)/gap
        tail = (r_outer-rp)*(-k+((2*freq**2-alpha**2)/k-1)/r_outer)
        slopes = []
        for x0, slope in ((np.log(1.e-8), inward), (np.log(r_outer-rp), tail)):
            sol = solve_ivp(radial, (x0, match), (1.+0j, slope), method='DOP853',
                            rtol=5.e-10, atol=5.e-12)
            if not sol.success:
                raise ArithmeticError(sol.message)
            slopes.append(sol.y[1,-1]/sol.y[0,-1])
        jump = slopes[0]-slopes[1]
        return [jump.real, jump.imag]

    solution = root(mismatch, start, tol=2.e-10)
    if np.linalg.norm(mismatch(solution.x)) > 1.e-8:
        raise ArithmeticError('Vacuum radial solutions do not match')
    return complex(*solution.x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA/'selection_kerr.json')
    args = parser.parse_args()
    s = system(1.e-4, False)
    p = json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['parameters']
    ref_e = equilibrium(3.25, p['jz0'], s.cloud, s.alpha, s.spin, s.model)['e']
    ref_i = np.rad2deg(np.arccos(p['jz0']/np.sqrt(1-ref_e**2)))
    spectra = []
    for match in (3.2, 4.):
        parent, sink = [vacuum_level(s.alpha,s.spin,l,l,match) for l in (1,0)]
        spectra.append(dict(match_bohr=match, E211=[parent.real,parent.imag],
                            E200=[sink.real,sink.imag], delta=(parent-sink).real, gamma=-2*sink.imag))
    for key in ('delta','gamma'):
        np.testing.assert_allclose(spectra[0][key],spectra[1][key],rtol=1.e-6,atol=0.)
    dd = spectra[-1]['delta']-(s.alpha**2/2+s.spin*s.alpha**3/12)
    width_scale = spectra[-1]['gamma']/((1+np.sqrt(1-s.spin**2))*s.alpha**3)
    # Only the frequency and decay of the slow wave change. Its overlap and the
    # negative-harmonic response retain their finite-cloud calibration.
    s.frequencies[:s.pole_count] += dd
    s.gamma *= width_scale
    out = dict(q=s.q, alpha=s.alpha, spin=s.spin, cloud=s.cloud, spectra=spectra,
               delta_correction=dd, width_scale=width_scale, delta=s.frequencies[0],
               gamma=s.gamma, preparation='zero', cases=[])
    for w in (93.,150.):
        row = integrate(s,'vacuum calibration',None,None,w,ref_e,ref_i)
        out['cases'].append(row)
        print(w, row['horizon_fraction'], row['horizon_share'], flush=True)
    args.output.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
