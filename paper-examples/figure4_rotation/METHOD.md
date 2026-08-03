# Figure 4 calculation

Each Parquet file represents one movie and contains drift-corrected particle
trajectories. Settings are collected in `parameters.yml`.

For every movie, the analysis:

1. keeps frames 200-1200 and tracks containing at least 50 observations;
2. calculates radius and unwrapped angle around the fitted rotation centre;
3. keeps the radial bins that lie safely inside the rotating grain;
4. averages angular velocity over time for each particle;
5. reports the magnitude of the median particle value in degrees per minute.

The error bar is the standard deviation across particle-level time averages
after values below the 5th percentile and above the 95th percentile are capped.
Particles come from one movie, so this measures particle-to-particle spread and
is not uncertainty across independent experimental repeats.

The rotation centre is fitted separately for each movie using the same
residual-variance minimisation procedure. The centre may shift slightly when
the beam or rotating region moves between acquisitions.

Panels c-e use approximately `radius < 28 µm`. Panel f uses approximately
`radius < 14 µm` because the coherently rotating region is smaller at that
defocus. For new data, choose the largest region that remains safely inside the
coherently rotating grain throughout the analysis interval. Make and record
this choice from images or trajectories before calculating angular velocity;
do not adjust it to obtain a preferred value.
