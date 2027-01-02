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
includes trials with either label.

To determine the field type, `std_gettrialsind` skips trials where the
field is absent or `None`. The first remaining value sets the type, even
if it is an empty string (`""`, text) or an empty array (`[]`, numeric).
In a numeric field, `[]` and later blank strings count as missing.
For numeric categorical fields, a single character counts as its character
code. A longer trial label raises `ValueError`.

With `desconly="on"`, only descriptions are built. `pop_limo` fits
blank text levels directly.

See also: POP_LISTFACTORS, STD_BUILDDESIGNMAT, POP_LIMO
