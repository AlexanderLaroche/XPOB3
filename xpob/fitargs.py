"""
FitConfig for a release: the FitConfig defaults updated by the release's "fit" dict (xpob.io.RELEASES), then
any command-line overrides. xpob.fit's options are built here, and so are those of the steps that build the
fitter config themselves (step 12 injections) or pass options on to xpob.fit (step 11 null, step 9b), so
calibration runs use exactly the production fit config:

    cfg = config_from_args("", "r31")                 # the r31 production config
    cfg = config_from_args("--k-ms 128", "r31")       # ... with an override

Only FitConfig fields are accepted; anything else (--out, --ms-grid, ...) is an error.
"""

import argparse
import shlex
from dataclasses import asdict, replace


def _bool(x):
    return str(x).lower() in ("1", "true", "yes", "on")


def fit_defaults(release=None):
    """FitConfig of a release (None: the dataclass defaults)."""
    from .fit import FitConfig
    from .io import RELEASES
    return replace(FitConfig(), **(RELEASES[release].get("fit", {}) if release else {}))


def add_config_args(ap):
    """--<field> for every FitConfig field. Defaults are None (= the release's default, filled in by
    config_from_namespace), since the release is itself an option of xpob.fit."""
    from .fit import FitConfig
    for fld, val in asdict(FitConfig()).items():
        ap.add_argument("--" + fld.replace("_", "-"), type=_bool if isinstance(val, bool) else type(val),
                        default=None, help=f"FitConfig.{fld} (default {val!r}, or the release's)")


def config_from_namespace(ns, release=None, base=None):
    """FitConfig from parsed add_config_args options: base (default: the release's defaults), overridden
    where given."""
    cfg = fit_defaults(release) if base is None else base
    return replace(cfg, **{k: v for k in asdict(cfg) if (v := getattr(ns, k, None)) is not None})


def config_from_args(s="", release=None, base=None):
    """FitConfig from an xpob.fit option string (FitConfig fields only), on top of base (default: the
    release's defaults)."""
    ap = argparse.ArgumentParser(prog="fit-args", add_help=False)
    add_config_args(ap)
    return config_from_namespace(ap.parse_args(shlex.split(s or "")), release, base)
