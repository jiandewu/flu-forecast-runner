"""ED bridge for FluSight hospital admissions (used by automation/flusight_ed.py when the config sets "ed_bridge").

Bridge forecast of a location: the ED quantiles from the MetroCast run's file (proportions, the ones submitted for the ED
target) times r, the geometric mean of admissions / ED over the last `weeks` weeks of the FluSight
data (both positive). The admissions forecast becomes a blend of the model's quantiles and the
bridge's, with the bridge's weight per horizon 0-3:
    "quantile": weighted average of the quantiles (sorted);
    "pool":     linear pool (mixture) of the two distributions (pooled_hyb.linear_pool).
Only locations whose ED rows were replaced from that file are bridged; the others, and every location in a
week without the file, keep the model's admissions forecast unchanged.

Config (config/flusight/pooled_hyb.json, optional):
    "ed_bridge": {"weight": [w0, w1, w2, w3], "weeks": 2, "method": "quantile"}
"""
import numpy as np

METHODS = ('quantile', 'pool')


def check_config(cfg, horizons):
    w = np.asarray(cfg['weight'], dtype=float)
    if w.shape != (horizons,) or (w < 0).any() or (w > 1).any():
        raise ValueError(f'ed_bridge weight needs {horizons} values in [0, 1], got {cfg["weight"]}')
    if cfg.get('method', 'quantile') not in METHODS:
        raise ValueError(f'ed_bridge method must be one of {METHODS}')
    if int(cfg.get('weeks', 2)) < 1:
        raise ValueError('ed_bridge weeks must be >= 1')
    return w, int(cfg.get('weeks', 2)), cfg.get('method', 'quantile')


def ratio(hosp, ed, weeks):
    """Admissions / ED per location: geometric mean over the last `weeks` rows of two date x location
    frames ending at the same date (NaN where no week has both positive)."""
    h = hosp.iloc[-weeks:]
    e = ed.reindex(index=h.index, columns=h.columns)
    with np.errstate(divide='ignore', invalid='ignore'):
        lr = np.log(h.where(h > 0) / e.where(e > 0))
    return np.exp(lr.mean(axis=0, skipna=True))


def blend(model, bridge, weights, method='quantile', taus=None):
    """model, bridge: quantiles (N, H, Q); weights: bridge weight per horizon (H,) -> blended (N, H, Q)."""
    model = np.asarray(model, dtype=float)
    bridge = np.asarray(bridge, dtype=float)
    out = np.empty_like(model)
    for h, w in enumerate(weights):
        if method == 'quantile':
            out[:, h] = (1 - w) * model[:, h] + w * bridge[:, h]
        elif method == 'pool':
            from dmaprime.models.pooled_hyb import linear_pool  # torch only when needed
            out[:, h] = linear_pool(model[:, h], bridge[:, h], np.asarray(taus, dtype=float), w=w)
        else:
            raise ValueError(f'unknown method {method}')
    return np.sort(out, axis=2)
