# STD_LIMODESIGN - LIMO-compatible design matrices

`std_limodesign` builds categorical and continuous design matrices from STUDY
factor descriptors and trial metadata.

It supports categorical interactions, split continuous regressors, description
only mode, and optional export of `categorical_variables.txt` and
`continuous_variables.txt`. Use `pop_limo` to fit the active STUDY design in
standalone EEGPrep.

When building matrices, `std_limodesign` uses `std_gettrialsind`, which
reserves a scalar `""` for continuous numerical fields. A blank text level
on its own raises `ValueError`. A merged level such as `["", "square"]`
includes trials with either label. Use `None` or `[]` for missing numerical
values. With `desconly="on"`, only descriptions are built. `pop_limo`
fits blank text levels directly.

See also: POP_LISTFACTORS, STD_BUILDDESIGNMAT, POP_LIMO
