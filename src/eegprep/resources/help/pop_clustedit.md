# POP_CLUSTEDIT - Edit and plot component clusters

`pop_clustedit` provides the API and GUI entry point for STUDY cluster editing
and plotting actions:

- `plot`: plot cluster membership summaries
- `create`: create an empty child cluster under the active clustering level
- `rename`: rename a cluster
- `merge`: merge clusters
- `moveoutlier`: move components to an outlier cluster
- `movecomp`: reassign components to another leaf cluster
- `rejectoutliers`: reject components outside an Euclidean distance threshold
- `dipoles`: plot localized dipoles for selected clusters
- `componentdipoles`: plot localized dipoles for selected components in a cluster
- `dipparams`: set `STUDY["etc"]["dipparams"]["mode"]` via `dipmode` (`"apart"`, `"together"`, `"multicolor"`, or `"centroid"`)

```python
STUDY, com, fig = pop_clustedit(
    STUDY,
    ALLEEG,
    action="plot",
    clusters=[2, 3],
    return_com=True,
)

STUDY, com, _ = pop_clustedit(
    STUDY,
    ALLEEG,
    action="create",
    name="Manual",
    return_com=True,
)
```

The list skips components whose first dataset entry is NaN. The displayed
positions and the positions in command history refer to the original cluster.

Dipole plotting actions use localized models stored in `EEG["dipfit"]["model"]`
through `std_dipplot`.

See also: POP_PRECLUST, POP_CLUST, STD_RENAMECLUST, STD_MERGECLUST, STD_DIPPLOT
