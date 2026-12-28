# POP_PRECLUST - Build component preclustering arrays

`pop_preclust` prepares ICA component features for STUDY clustering.

```python
STUDY, ALLEEG, com = pop_preclust(
    STUDY,
    ALLEEG,
    cluster_ind=1,
    preproc=[{"measure": "scalp", "npca": 3, "norm": 1, "weight": 1}],
    return_com=True,
)
```

EEGPrep reads scalp maps from loaded ICA data. It reads ERP, spectrum, ERSP,
and ITC features from the parent cluster or from saved component measure
files after reopening a STUDY. If neither is available, run
`pop_precomp(STUDY, ALLEEG, "components", ...)` for the requested measures.

See also: POP_PRECOMP, STD_PRECLUST, POP_CLUST, POP_CLUSTEDIT
