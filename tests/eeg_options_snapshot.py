"""Check the EEGLAB options a MATLAB test session loaded."""


def require_single_precision(engine):
    """Raise when the MATLAB session runs EEGLAB with ``option_single`` off.

    Every comparison with MATLAB assumes EEGLAB's default single precision
    storage. ``option_file`` is the file ``eeglab_options.m`` looks for:
    ``EEGOPTION_PATH`` or the home folder.
    """
    engine.eval("eeglab_options;", nargout=0)
    option_single = int(engine.eval("option_single", nargout=1))
    if option_single == 1:
        return
    option_file = engine.eval("option_file", nargout=1)
    raise RuntimeError(
        f"EEGLAB runs with option_single = {option_single} (options file: {option_file}). "
        "The tests compare with EEGLAB in single precision: set option_single = 1 in that file."
    )
