# The only Python-facing compiled module (design record, section 9.3).
# Build step 0: proves that the compiled part builds, installs and imports.

import cython


def build_info():
    """Return facts about how this compiled module was built.

    Returns
    -------
    dict
        ``cython_version``: the Cython version that generated the C code;
        ``compiled``: always True (the module is compiled, not interpreted).
    """
    return {
        "cython_version": cython.__version__,
        "compiled": cython.compiled,
    }
