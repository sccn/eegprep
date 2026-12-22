# POP_LIMORESULTS - Compute LIMO group results

`pop_limoresults(STUDY, source, analysis=...)` computes a standalone
second-level result and stores it in `STUDY.limo.results`. Sources may be
numeric subject arrays, in-memory first-level models, or `.npz` files written
by `pop_limo`.

Supported analyses include contrasts, one-sample, paired and Welch two-sample
t tests, regression, one-way ANOVA, ANCOVA, repeated-measures ANOVA, and mean
or inverse-variance-weighted summaries.

`pop_limo` fits only epoched time-domain data (`measure="daterp"` or `"erp"`).
Group ANOVA supports one independent or one repeated factor. Multiple factors
and factorial repeated measures require external tools. EEGPrep does not
provide bootstrap inference, TFCE, MATLAB LIMO `.mat` interchange, LIMO
plots or dialogs, or the external `limo_*` toolbox functions.

See also: POP_LIMO, EEG_HELPSTUDY
