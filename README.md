# Periapsis and black hole absorption

Numerical archive for *How the Direction of Periapsis Controls Black Hole Absorption from a Boson Cloud*. The Letter compares two initially empty absorbing modes on orbits starting at arguments of periapsis of 93 and 150 degrees. Both orbits migrate from 3.25 to 3.10 gravitational Bohr radii. The horizon count is a fraction of the initial parent population.

The code and numerical data are distributed under the [MIT License](LICENSE).

The [fixed-trajectory comparisons](data/passage_response.json) distinguish the squared equatorial projection, a locally steady absorbing wave and the evolving wave. On the 137.5-degree orbit their predicted horizon shares are 76%, 42% and 47%. The same file includes evolutions with the slow coupling removed at fixed initial and final orbital frequencies.

Two interlaced sets of [twelve directions](data/incoming_passage.json) and [twelve midpoints](data/incoming_midpoints.json) enter at 3.40 Bohr radii and reach 3.09. Five of these 24 orbits complete two narrow swings; for two directions the projection predicts the wrong majority destination. [Two more orbits](data/incoming_release.json) resolve release near the entrance boundary and are separate from that sample.

Run `python scripts/passage_checks.py` to reconstruct these comparisons from the archive. To recompute the integrations, work in a separate checkout with the particular JSON output absent; the migration drivers resume completed cases. The related scripts are:

- `passage_response.py` (also `--fine --angles 93 150`), then `incoming_passage.py` with no flag and separately with `--midpoints`, `--near-release`, or `--compare-waves`. The extended response grid is [archived](data/incoming_response.npz); the incoming driver builds it if absent. `passage_checks.py --grid` additionally compares interpolated amplitudes and rates to direct calculations.
- `matched_escape.py` (also `--refine --intervals 8`), then `paired_vertices.py`. These match the complex outgoing amplitudes and bound the change in escaping flux on the original paths. `paired_feedback.py` and `paired_feedback.py --without-slow-wave` repeat the migrations with the resulting radiation and reaction torques. [Counts with the slow wave](data/paired_feedback.json) and [without it](data/paired_without_slow_wave.json) refer to the same orbital endpoints.
- `passage_quadrupole.py` (also `--refine`) evaluates first-order scattering by the cloud quadrupole across the open harmonics. `passage_dispersion.py` calculates the real energy shift relative to the conservative separatrix. These comparisons share some partial waves with the matched calculation and are reported separately.

## Reading the results

- [Migration summaries](data/selection_migrations.json) contain the initial conditions, endpoint counts and interference comparisons. In the run names, `3` and `60` are offsets from 90 degrees, `C` retains angular interference, `D` adds angular powers separately, and `zero` denotes an initially empty mode. The Letter compares two `C-zero` histories.
- Of the particles removed by the tide, the horizon receives about 4% and 72% on the two orbits: divide the horizon count by the sum of the horizon and escape counts. [Nine additional entrance orbits](data/selection_destinations.json) vary periapsis direction, inclination or eccentricity. [Vacuum Kerr calibration](data/selection_kerr.json) gives two independent matching radii for the vacuum spectra and two finite-cloud migrations with the slow-wave frequency and damping adjusted. [Intrinsic scalar fluxes](data/selection_intrinsic_counts.json) are integrated over the residence time of each reference orbit.
- [Trajectories](data/selection_traces.npz) contain named columns for 15 histories. [Additional samples](data/selection_samples.json.gz) contain the saved complex mode amplitudes and orbital diagnostics for all 37 runs. For densely sampled runs, shared columns are stored in the NPZ and the two tables can be joined on time `s`.
- [Cloud and absorbing mode](data/formed_periapsis.json), [formation rates](data/formation_rates.json) and [formation stages](data/selection_formation.json) describe the background. [Fixed orbits](data/selection_orbits.json) give the libration areas and intrinsic horizon counts; [moving axes](data/moving_axes.json) contains the reference evolutions.
- The continuum inputs are [ionization projections](data/ionization_projections.json.gz) and response grids for [the hole alone](data/selection_grid.npz) or [with the spherical cloud potential](data/selection_monopole.npz). The [positive-harmonic amplitudes](data/selection_open_vertices.npz), [horizon estimates](data/selection_open_horizon.json) and [resolution comparisons](data/selection_accuracy.json) accompany these calculations. The [93-degree](data/selection_shape_93.json) and [150-degree](data/selection_shape_150.json) histories include quadrupolar cloud deformation.

## Using the code

From the repository root with Python 3.11:

```sh
python -m pip install -r requirements.txt
python scripts/horizon_counts.py
python scripts/migration_figure.py
```

These two scripts read the archive. To evolve the physical pair anew, run `python scripts/selection_migration.py migrate --angles 3 60 --models C --zero --trace`. Add `--monopole` for the spherical continuum, or `--shape --fine` for the deformation comparison. Individual migrations write to `runs/selection/`.

To reproduce the additional calculations run `python scripts/selection_destinations.py`, `python scripts/selection_kerr.py`, or `python scripts/selection_intrinsic_counts.py`. Each writes its own JSON file under `data/`. The orbital angles in the new summaries are absolute angles in degrees, and the sampled histories store radians. Figure 2 uses the reference trajectories, showing the axial projection of periapsis during the first four years and horizon absorption through final arrival.
