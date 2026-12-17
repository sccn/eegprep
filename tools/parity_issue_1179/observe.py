"""Run the original parity pipeline, saving all ICLabel rows before component removal."""

import os
import sys
from pathlib import Path
import json
import numpy as np

side, subject = sys.argv[1:3]
out = Path(__file__).absolute().parent
os.chdir(out)
from eegprep.functions.adminfunc import eeglabcompat as bridge  # noqa: E402


def scores(eeg):
    probs = np.asarray(eeg["etc"]["ic_classification"]["ICLabel"]["classifications"])
    if probs.ndim != 2 or probs.shape[1] != 7 or not np.isfinite(probs).all():
        raise ValueError(f"unexpected ICLabel output {probs.shape}")
    np.save(out / 'labels' / f'{side}-{subject}.npy', probs)


if side == 'matlab':
    import run_pipeline_eeglabcompat as pipeline  # ty: ignore[unresolved-import]

    original_start = pipeline.get_eeglab

    def start(*args, **kwargs):
        eng = original_start(*args, **kwargs)
        paths = {
            f: eng.engine.which(f) for f in ['clean_windows', 'clean_artifacts', 'pop_select', 'eeg_picard', 'iclabel']
        }
        release = eng.engine.version('-release')
        assert release == '2025b', release
        eng.engine.eval('eeglab_options;', nargout=0)
        assert eng.engine.eval('option_single', nargout=1) == 1, 'reference defaults required'
        assert str(paths['clean_windows']).startswith(os.environ['EEGPREP_EEGLAB_ROOT'] + '/plugins/clean_rawdata/'), (
            paths
        )
        assert str(paths['pop_select']).startswith(os.environ['EEGPREP_EEGLAB_ROOT'] + '/functions/'), paths
        (out / 'log' / f'paths-{subject}.json').write_text(json.dumps(paths))
        flag = eng.pop_icflag

        def capture(eeg, *args, **kwargs):
            scores(eeg)
            return flag(eeg, *args, **kwargs)

        eng.pop_icflag = capture
        return eng

    pipeline.get_eeglab = start
else:
    import run_pipeline_eegprep as pipeline  # ty: ignore[unresolved-import]

    flag = pipeline.eeg_icflag

    def capture(eeg, *args, **kwargs):
        scores(eeg)
        return flag(eeg, *args, **kwargs)

    pipeline.eeg_icflag = capture
    default = bridge.get_eeglab

    def mark(*args, **kwargs):
        (out / 'log' / f'python-used-oracle-{subject}').touch()
        return default(*args, **kwargs)

    bridge.get_eeglab = mark
pipeline.run_pipeline(subject, [int(s) for s in sys.argv[3:]] or list(range(1, 8)))
