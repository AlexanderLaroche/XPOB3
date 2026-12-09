"""
Column reads and source_id lookups on the pipeline's astropy-HDF5 tables (Table.write(path, format="hdf5"),
one compound dataset "__astropy_table__"), without reading every column into an astropy Table.
"""

import numpy as np


def read_columns(path, cols):
    """Structured array of the named columns of an astropy-HDF5 table (h5py field read, file row order)."""
    import h5py
    with h5py.File(path, "r") as f:
        return f["__astropy_table__"].fields(list(cols))[:]


def match_rows(source_id, ids):
    """Row of each of `ids` in the array source_id (any order; unique ids), -1 where absent."""
    s = np.asarray(source_id, np.int64)
    ids = np.asarray(ids, np.int64)
    o = None
    if len(s) > 1 and np.any(s[1:] < s[:-1]):
        o = np.argsort(s, kind="stable")
        s = s[o]
    if len(s) == 0:
        return np.full(len(ids), -1, np.int64)
    j = np.minimum(np.searchsorted(s, ids), len(s) - 1)
    ok = s[j] == ids
    return np.where(ok, j if o is None else o[j], -1)


def lookup(tab, ids, col, fill=np.nan, dtype=float):
    """
    tab[col] at each of `ids`, matched by source_id (tab: Table, structured array or dict of arrays, any row
    order), `fill` where an id is absent. dtype None keeps the column's dtype.
    """
    rows = match_rows(tab["source_id"], ids)
    v = np.asarray(tab[col])
    out = np.full(len(rows), fill, dtype=v.dtype if dtype is None else dtype)
    ok = rows >= 0
    out[ok] = v[rows[ok]]
    return out


def lookup_h5(path, ids, cols, block=4_000_000):
    """
    Columns of an astropy-HDF5 table at the given source ids (any order), read in blocks of `block` rows so the
    whole table is never in memory: dict col -> (len(ids),) array, NaN (strings: "") where an id is absent.
    """
    import h5py
    ids = np.asarray(ids, np.int64)
    order = np.argsort(ids)
    sid_sorted = ids[order]
    out = {c: None for c in cols}
    with h5py.File(path, "r") as f:
        ds = f["__astropy_table__"]
        n = ds.shape[0]
        for a in range(0, n, block):
            chunk = ds.fields(["source_id", *cols])[a:a + block]
            cs = chunk["source_id"].astype(np.int64)
            o = np.argsort(cs)
            k = np.clip(np.searchsorted(cs[o], sid_sorted), 0, len(cs) - 1)
            hit = cs[o][k] == sid_sorted
            for c in cols:
                v = chunk[c]
                if out[c] is None:
                    out[c] = np.full(len(ids), "", dtype="U20") if v.dtype.kind in "SU" else np.full(len(ids), np.nan)
                vv = v[o][k][hit]
                if vv.dtype.kind == "S":
                    vv = np.char.strip(vv.astype(str))
                out[c][order[hit]] = vv
    return out
