# Figure 4 compact trajectory data

The four Parquet files contain the complete drift-corrected trajectories
needed to reproduce panels c, d, e, and f:

- `frame` (`uint16`)
- `particle` (`uint32`)
- `x_um_post_drift`, `y_um_post_drift` (`float32`)

The public files retain complete trajectories for particles whose median
distance from the fitted centre is below 42 µm. This preparation radius reduces
file size and is not the scientific analysis radius. Panels c-e use 7 µm
radial bins labelled 0, 7, 14, and 21 µm, approximately `radius < 28 µm`.
Panel f uses the two inner bins, approximately `radius < 14 µm`, because its
coherently rotating grain is smaller.

`data_manifest.csv` records checksums, row counts, and the preparation rule.
The full-field tables and raw TDMS acquisitions are not needed to run this
example and are not included in the GitHub repository.

The same centre-estimation procedure was used for every movie. Numerical
centres remain dataset-specific because the rotating region can shift between
acquisitions. For another experiment, choose the largest complete radial bin
that remains inside the coherently rotating grain for the full analysis
interval, before calculating angular velocity.
