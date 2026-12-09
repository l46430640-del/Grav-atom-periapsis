"""Add the isolated cloud's scalar fluxes over each companion's residence time."""
import json

from selection_migration import DATA
from grav_atom.research_cloud_evolution import instantaneous_rates
from grav_atom.research_dressed_competition import DressedModel


def counts():
    f = json.loads((DATA/'formed_periapsis.json').read_bytes())['grid']['formation']
    runs = json.loads((DATA/'selection_migrations.json').read_bytes())['runs']
    model = DressedModel(json.loads((DATA/'formation_rates.json').read_bytes()))
    m, n = f['mass'], f['mother']
    rates = instantaneous_rates(f['alpha']/m, m, f['spin']*m*m, n, f['daughter'], cloud_model=model)
    result = []
    for offset in (3,60):
        r = runs[f'migration-{offset}-0.0001-C-zero']
        dt = r['final_s']*m/(f['cloud']*f['alpha']**3)
        h0 = (rates['absorption']-rates['sa']-rates['sb'])*dt/n
        esc0 = rates['escape']*dt/n
        h = r['horizon_fraction']+h0
        esc = r['ionization_fraction']+esc0
        result.append(dict(omega_deg=90+offset, duration_M0=dt, intrinsic_net_horizon=h0,
                           intrinsic_scalar_escape=esc0, tidal_horizon=r['horizon_fraction'],
                           tidal_escape=r['ionization_fraction'], net_horizon_share=h/(h+esc)))
    return result


if __name__ == '__main__':
    rows = counts()
    (DATA/'selection_intrinsic_counts.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    for row in rows:
        print(row)
