"""Pooled HYB forecaster: one model per target trained on all locations, public hub data only.

One model per target is trained on every location at once. Each series is transformed to
z = log1p(value * scale) and the model predicts quantiles of the change z[t+1+h] - z[t]
for horizons h = 0..H-1, so the median starts from the last observed week.

Inputs per week of the 10-week window (all leakage-free for a given cutoff):
    target: z relative to the last week, weekly change, level standardized by location history
    aux (the hub's co-signal target, same location): same three + availability flag
    national target: z relative to the last week, weekly change
    sin/cos of the ISO week
    optional (config 'local_season'): sin/cos of the week relative to the location's typical peak
    week (peak_phase: circular mean of past seasons' peak weeks of the target and aux)
    optional (level_gap 'nat'): the national target's standardized level and the location's
    standardized level minus it

Early stopping (config 'val', per target): 'recent' (default) validates on the most recent
VAL_WEEKS anchor weeks, 'last_season' on the previous season's October-May windows (held out from
training); a list of modes trains every seed with each and averages their forecasts.

Pool (config 'pool', per target, optional): a second set of networks with its own options
(level_gap, val, seeds) is trained and averaged over its seeds; the forecast is the linear pool
(mixture) of the two distributions, with the second's weight given per horizon, before widening.

Holiday weeks (config 'holiday_shift', per target, optional): forecasts whose target week contains
Christmas or New Year's Day are shifted up on z (dmaprime/models/holiday.py).

Pretraining (optional): `pretrain(panels)` trains the network on other panels of the same shape
(e.g. simulated seasons) and returns an `init` dict (weights and feature scaler); a forecaster
created with `init=` starts `fit` from those weights and uses that scaler instead of a random
initialization and its own scaler. Without `init` nothing changes. Saved inits are files
<dir>/pretrain_<target with _>_seed<seed>.pt (init_path, save_init, load_init).

National from pretrained networks (config 'national_init', per target, optional): the whole
forecast (main networks and pool) is trained a second time with every network started from the
pretrained init of its seed ('main' and 'pool' directories), and only the national location's
forecast is taken from that second run; every other location is the first run's, unchanged.
With {'median': dirs, 'interval': dirs} two such runs are made: the national median comes from the
first and the spread around it (each quantile minus the median, on z) from the second.
All locations from pretrained networks (config 'pretrained_init', same form): every location's
forecast is made that way, and the networks without pretraining are not trained. The two options
exclude each other.

Hub-specific settings (targets, quantile levels, horizons, national location) come from the
`hub` module passed in; see dmaprime/hubs/__init__.py.
"""
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from dmaprime.data.panel import from_z
from dmaprime.models import holiday
from dmaprime.models.base import Forecast
from dmaprime.models.nets import HybridCNNForecaster

OUTPUT_TYPE = 'quantile'
INPUT_WINDOW = 10

# Training configuration
HIDDEN_SIZE = 96
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
MAX_EPOCHS = 200
PATIENCE = 15
VAL_WEEKS = 8          # most recent anchor weeks held out for early stopping
PRETRAIN_MAX_EPOCHS = 40
PRETRAIN_PATIENCE = 5
INPUT_NOISE = 0.01
# Default of the local-season inputs when a forecaster is created without local_season
LOCAL_SEASON = False
PEAK_MIN_WEEKS = 40    # a season (August-July) counts for the typical peak week with this many observed weeks
LEVEL_GAPS = (None, 'nat')
POOL_GRID = 400        # points on which the mixture's distribution function is evaluated
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _level(z, cutoff):
    """Standardize each location by its own history up to and including cutoff."""
    hist = z[:cutoff + 1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # locations without this target are all NaN
        mu = np.nanmean(hist, axis=0)
        sd = np.nanstd(hist, axis=0)
    return (z - mu) / np.where(np.isfinite(sd) & (sd > 1e-3), sd, 1.0)


def validation_mask(panel, cutoff, keys, mode):
    """Windows held out for early stopping.

    'recent': the most recent VAL_WEEKS anchor weeks (all locations); 'last_season': the anchors of
    the previous season's October-May (falls back to 'recent' when there is none)."""
    if mode == 'last_season':
        date = panel.dates[cutoff]
        season = date.year if date.month >= 8 else date.year - 1
        anchor_dates = panel.dates[keys['anchor'].to_numpy()]
        mask = np.asarray((anchor_dates >= pd.Timestamp(season - 1, 10, 1)) & (anchor_dates <= pd.Timestamp(season, 5, 31)))
        if mask.any():
            return mask
    elif mode != 'recent':
        raise ValueError(f'unknown val mode {mode}')
    return (keys['anchor'] > keys['anchor'].max() - VAL_WEEKS).to_numpy()


def peak_phase(panel, series, cutoff):
    """Typical peak week of each location as an angle (radians), from the seasons (August-July)
    that ended by cutoff: circular mean of each season's peak week over the given z arrays
    (e.g. the target and its co-signal). NaN where no season qualifies."""
    dates = panel.dates[:cutoff + 1]
    season = np.where(dates.month >= 8, dates.year, dates.year - 1)
    angle = 2 * np.pi * dates.isocalendar().week.to_numpy(dtype=float) / 52.18
    last_done = dates[-1].year - 1 if dates[-1].month >= 8 else dates[-1].year - 2   # last season ended by cutoff
    L = series[0].shape[1]
    sin_sum, cos_sum, n = np.zeros(L), np.zeros(L), np.zeros(L)
    for z in series:
        hist = z[:cutoff + 1]
        for sy in np.unique(season):
            if sy > last_done:
                continue
            rows = np.flatnonzero(season == sy)
            block = hist[rows]
            ok = np.isfinite(block).sum(axis=0) >= PEAK_MIN_WEEKS
            if not ok.any():
                continue
            peak = np.nanargmax(np.where(np.isfinite(block), block, -np.inf), axis=0)
            a = angle[rows][peak]
            sin_sum += np.where(ok, np.sin(a), 0)
            cos_sum += np.where(ok, np.cos(a), 0)
            n += ok
    return np.where(n > 0, np.arctan2(sin_sum, cos_sum), np.nan)


def build_windows(hub, panel, target, cutoff, anchors, local_season=False, level_gap=None):
    """Inputs (and targets where known) for every (anchor, location) with a complete window.

    Only data at or before `cutoff` is used for location statistics; inputs use data up to
    each anchor, and targets need anchor + horizons <= cutoff to be returned as labels.
    Returns X (N, W, F), Y (N, H) with NaN where unknown, and a frame of (anchor, location).
    """
    H = hub.HORIZONS
    z = panel.z[target]
    aux = panel.z[hub.TARGETS[target]['aux']]
    nat_col = panel.locations.index(hub.NATIONAL)
    lev, aux_lev = _level(z, cutoff), _level(aux, cutoff)
    dz = np.vstack([np.full((1, z.shape[1]), np.nan), np.diff(z, axis=0)])
    aux_dz = np.vstack([np.full((1, aux.shape[1]), np.nan), np.diff(aux, axis=0)])
    if local_season:
        phase = peak_phase(panel, [z, aux], cutoff)
        phase = np.where(np.isfinite(phase), phase, phase[nat_col])
        week_angle = 2 * np.pi * panel.dates.isocalendar().week.to_numpy(dtype=float) / 52.18
        known = np.isfinite(phase)
        rel = week_angle[:, None] - np.where(known, phase, 0.0)[None, :]
        local = np.stack([np.where(known, np.sin(rel), 0.0), np.where(known, np.cos(rel), 0.0)], axis=-1)  # (T, L, 2)

    X, Y, keys = [], [], []
    W = INPUT_WINDOW
    for t in anchors:
        if t - W < 0:
            continue
        win = slice(t - W + 1, t + 1)
        z_win, dz_win = z[win], dz[win]
        nat = z[win, nat_col] - z[t, nat_col]
        nat_dz = dz[win, nat_col]
        if not (np.isfinite(nat).all() and np.isfinite(nat_dz).all()):
            continue
        future = z[t + 1:t + 1 + H] if t + H <= cutoff else None
        for l in range(z.shape[1]):
            if not (np.isfinite(z_win[:, l]).all() and np.isfinite(dz_win[:, l]).all()):
                continue
            a_rel = aux[win, l] - aux[t, l]
            aux_ok = np.isfinite(a_rel).all() and np.isfinite(aux_dz[win, l]).all()
            aux_feats = (np.stack([a_rel, aux_dz[win, l], aux_lev[win, l], np.ones(W)], axis=1)
                         if aux_ok else np.zeros((W, 4)))
            cols = [z_win[:, l] - z[t, l], dz_win[:, l], lev[win, l], aux_feats, nat, nat_dz, panel.season[win]]
            if local_season:
                cols.append(local[win, l])
            if level_gap == 'nat':   # national standardized level, and the location's level minus it
                cols += [lev[win, nat_col], lev[win, l] - lev[win, nat_col]]
            feats = np.column_stack(cols)
            y = (future[:, l] - z[t, l]) if future is not None and len(future) == H else np.full(H, np.nan)
            X.append(feats)
            Y.append(y)
            keys.append((t, panel.locations[l]))
    keys = pd.DataFrame(keys, columns=['anchor', 'location'])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32), keys


def pinball_loss(preds, target, quantiles):
    """Mean pinball loss; preds (B, H, Q), target (B, H). Equals WIS / 2 for a symmetric quantile set."""
    errors = target.unsqueeze(2) - preds
    return torch.max((quantiles - 1) * errors, quantiles * errors).mean()


class PooledHybForecaster:
    """Feature scaler + HybridCNNForecaster trained on all locations for one target of a hub."""

    def __init__(self, hub, target, seed=0, local_season=None, val='recent', level_gap=None, init=None):
        if level_gap not in LEVEL_GAPS:
            raise ValueError(f'unknown level_gap {level_gap}')
        self.level_gap = level_gap
        self.hub = hub
        self.target = target
        self.seed = seed
        self.local_season = LOCAL_SEASON if local_season is None else bool(local_season)
        if val not in ('recent', 'last_season'):
            raise ValueError(f'unknown val mode {val}')
        self.val = val
        self.init = init   # from pretrain(): {'state', 'mean', 'std'}; fit starts from it
        self.model = None
        self.mean = self.std = None

    def _scale(self, X):
        return (X - self.mean) / self.std

    def _new_model(self, input_size):
        hub = self.hub
        model = HybridCNNForecaster(input_size=input_size, hidden_size=HIDDEN_SIZE,
                                    output_steps=hub.HORIZONS, num_quantiles=len(hub.QUANTILES)).to(DEVICE)
        return model, optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    @staticmethod
    def _train_epoch(model, loader, optimizer, q):
        model.train()
        for X_batch, Y_batch in loader:
            X_batch, Y_batch = X_batch.to(DEVICE), Y_batch.to(DEVICE)
            X_batch = X_batch + torch.randn_like(X_batch) * INPUT_NOISE
            optimizer.zero_grad()
            loss = pinball_loss(model(X_batch), Y_batch, q)
            loss.backward()
            optimizer.step()

    def fit(self, panel, cutoff, verbose=False, refit=False, refit_exclude_weeks=0):
        """Train with early stopping on the validation windows of self.val (validation_mask).

        refit: afterwards retrain from scratch on all windows (including the validation weeks)
        for the best epoch count, replaying the learning-rate schedule of the first run.
        refit_exclude_weeks: in the refit, drop windows whose targets reach into the last N
        weeks before cutoff (recent real-time data is often still incomplete).
        """
        hub = self.hub
        if refit and self.val != 'recent':
            raise ValueError('refit replays the epochs chosen on the recent weeks; use val recent')
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        anchors = range(INPUT_WINDOW, cutoff - hub.HORIZONS + 1)
        X, Y, keys = build_windows(hub, panel, self.target, cutoff, anchors, self.local_season, self.level_gap)
        ok = np.isfinite(Y).all(axis=1)
        X, Y, keys = X[ok], Y[ok], keys[ok]

        if self.init is None:
            flat = X.reshape(-1, X.shape[2])
            self.mean, self.std = flat.mean(axis=0), flat.std(axis=0)
            self.std[self.std < 1e-6] = 1.0
        else:
            self.mean, self.std = self.init['mean'], self.init['std']
        X = self._scale(X)

        val_mask = validation_mask(panel, cutoff, keys, self.val)
        train_ds = TensorDataset(torch.from_numpy(X[~val_mask]), torch.from_numpy(Y[~val_mask]))
        X_val = torch.from_numpy(X[val_mask]).to(DEVICE)
        Y_val = torch.from_numpy(Y[val_mask]).to(DEVICE)
        loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        q = torch.tensor(hub.QUANTILES, dtype=torch.float32, device=DEVICE)
        model, optimizer = self._new_model(X.shape[2])
        if self.init is not None and self.init.get('state') is not None:   # None: only the scaler
            model.load_state_dict(self.init['state'])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        best_loss, best_state, best_epoch, bad_epochs, lrs = float('inf'), None, 0, 0, []
        for epoch in range(MAX_EPOCHS):
            lrs.append(optimizer.param_groups[0]['lr'])
            self._train_epoch(model, loader, optimizer, q)
            model.eval()
            with torch.no_grad():
                val_loss = pinball_loss(model(X_val), Y_val, q).item()
            scheduler.step(val_loss)
            if val_loss < best_loss - 1e-6:
                best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= PATIENCE:
                    break
        model.load_state_dict(best_state)

        if refit:
            torch.manual_seed(self.seed)
            model, optimizer = self._new_model(X.shape[2])
            keep = (keys['anchor'] + hub.HORIZONS <= cutoff - refit_exclude_weeks).to_numpy()
            all_loader = DataLoader(TensorDataset(torch.from_numpy(X[keep]), torch.from_numpy(Y[keep])),
                                    batch_size=BATCH_SIZE, shuffle=True)
            for lr in lrs[:best_epoch + 1]:
                for group in optimizer.param_groups:
                    group['lr'] = lr
                self._train_epoch(model, all_loader, optimizer, q)
        self.model = model
        if verbose:
            refit_note = (f', refit on {int(keep.sum())} windows (excluding the last {refit_exclude_weeks} weeks) '
                          f'for {best_epoch + 1} epochs') if refit else ''
            print(f"{self.target} seed {self.seed}: {len(train_ds)} train / {int(val_mask.sum())} val windows, "
                  f"{epoch + 1} epochs, best val pinball {best_loss:.4f} at epoch {best_epoch + 1}{refit_note}")
        return self

    def pretrain(self, panels, val_panels=1, verbose=False):
        """Train on every labelled window of `panels` (same inputs as fit), the last `val_panels`
        panels held out for early stopping; the features are standardized with these panels'
        statistics. Sets and returns self.init ({'state', 'mean', 'std'}) and self.model."""
        hub = self.hub
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        parts = []
        for p in panels:
            last = len(p.dates) - 1
            X, Y, _ = build_windows(hub, p, self.target, last, range(INPUT_WINDOW, last - hub.HORIZONS + 1),
                                    self.local_season, self.level_gap)
            ok = np.isfinite(Y).all(axis=1)
            parts.append((X[ok], Y[ok]))
        n_train = len(parts) - val_panels
        X = np.concatenate([x for x, _ in parts[:n_train]])
        Y = np.concatenate([y for _, y in parts[:n_train]])
        flat = X.reshape(-1, X.shape[2])
        self.mean, self.std = flat.mean(axis=0), flat.std(axis=0)
        self.std[self.std < 1e-6] = 1.0
        loader = DataLoader(TensorDataset(torch.from_numpy(self._scale(X)), torch.from_numpy(Y)),
                            batch_size=BATCH_SIZE, shuffle=True)
        X_val = torch.from_numpy(self._scale(np.concatenate([x for x, _ in parts[n_train:]]))).to(DEVICE)
        Y_val = torch.from_numpy(np.concatenate([y for _, y in parts[n_train:]])).to(DEVICE)
        q = torch.tensor(hub.QUANTILES, dtype=torch.float32, device=DEVICE)
        model, optimizer = self._new_model(X.shape[2])
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        best_loss, best_state, best_epoch, bad = float('inf'), None, 0, 0
        for epoch in range(PRETRAIN_MAX_EPOCHS):
            self._train_epoch(model, loader, optimizer, q)
            model.eval()
            with torch.no_grad():
                val_loss = sum(pinball_loss(model(X_val[i:i + 8192]), Y_val[i:i + 8192], q).item() * len(Y_val[i:i + 8192])
                               for i in range(0, len(Y_val), 8192)) / len(Y_val)
            scheduler.step(val_loss)
            if verbose:
                print(f'  pretrain epoch {epoch + 1}: val pinball {val_loss:.4f}', flush=True)
            if val_loss < best_loss - 1e-6:
                best_loss, best_epoch, bad = val_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PRETRAIN_PATIENCE:
                    break
        model.load_state_dict(best_state)
        self.model = model
        self.init = {'state': best_state, 'mean': self.mean, 'std': self.std}
        if verbose:
            print(f'{self.target} seed {self.seed}: pretrained on {len(Y)} windows ({n_train} panels), '
                  f'{len(Y_val)} val windows, best val pinball {best_loss:.4f} at epoch {best_epoch + 1} of {epoch + 1}',
                  flush=True)
        return self.init

    def use_init(self, input_size):
        """Use the pretrained network as is (no fit): for checking pretraining alone."""
        self.model, _ = self._new_model(input_size)
        self.model.load_state_dict(self.init['state'])
        self.mean, self.std = self.init['mean'], self.init['std']
        return self

    def predict_delta(self, panel, origin):
        """Quantiles of z change for every location at origin index: (keys, deltas (N, H, Q))."""
        X, _, keys = build_windows(self.hub, panel, self.target, origin, [origin], self.local_season, self.level_gap)
        self.model.eval()
        with torch.no_grad():
            out = self.model(torch.from_numpy(self._scale(X)).to(DEVICE)).cpu().numpy()
        return keys, np.sort(out, axis=2)


def init_path(init_dir, target, seed):
    return os.path.join(init_dir, f"pretrain_{target.replace(' ', '_')}_seed{seed}.pt")


def save_init(path, init):
    torch.save({'state': init['state'] or {}, 'mean': torch.from_numpy(np.asarray(init['mean'])),
                'std': torch.from_numpy(np.asarray(init['std']))}, path)


def load_init(path):
    d = torch.load(path, map_location='cpu', weights_only=True)
    return {'state': d['state'] or None, 'mean': d['mean'].numpy(), 'std': d['std'].numpy()}


def last_z(panel, target, origin, keys):
    cols = [panel.locations.index(l) for l in keys['location']]
    return panel.z[target][origin, cols]


def delta_values(hub, z_last, target, deltas, widen=None):
    """z-change quantiles (N, H, Q) + last observed z (N,) -> natural-scale quantiles.

    widen: array of length H with spread multipliers around the median, or None.
    """
    if widen is not None:
        med = deltas[:, :, hub.MEDIAN_IDX:hub.MEDIAN_IDX + 1]
        deltas = med + np.asarray(widen).reshape(1, -1, 1) * (deltas - med)
    return np.sort(from_z(np.asarray(z_last).reshape(-1, 1, 1) + deltas, hub.TARGETS[target]), axis=2)


def linear_pool(qa, qb, taus, w, grid=POOL_GRID):
    """Quantiles (..., Q) at levels taus of two distributions -> quantiles of their mixture with
    weight w on the second. Each quantile function is extended linearly to levels 0 and 1 from
    its end segments; computed in float64."""
    shape = qa.shape
    qa = np.asarray(qa, dtype=np.float64).reshape(-1, shape[-1])
    qb = np.asarray(qb, dtype=np.float64).reshape(-1, shape[-1])
    if w == 0 or w == 1:
        return (qb if w == 1 else qa).reshape(shape).copy()
    taus = np.asarray(taus, dtype=float)
    t = np.concatenate([[0.0], taus, [1.0]])

    def extend(q):
        lo = q[:, :1] - (q[:, 1:2] - q[:, :1]) * taus[0] / (taus[1] - taus[0])
        hi = q[:, -1:] + (q[:, -1:] - q[:, -2:-1]) * (1 - taus[-1]) / (taus[-1] - taus[-2])
        return np.concatenate([lo, q, hi], axis=1)

    ea, eb = extend(qa), extend(qb)
    out = np.empty_like(qa)
    for i in range(len(qa)):
        x = np.linspace(min(ea[i, 0], eb[i, 0]), max(ea[i, -1], eb[i, -1]), grid)
        cdf = (1 - w) * np.interp(x, ea[i], t, left=0.0, right=1.0) + w * np.interp(x, eb[i], t, left=0.0, right=1.0)
        out[i] = np.interp(taus, np.maximum.accumulate(cdf), x)
    return out.reshape(shape)


def seed_mean(hub, panel, target, origin, config, modes, seeds, level_gap=None, verbose=True, init_dir=None):
    """Train every (early-stopping mode, seed) and average their z-change quantiles: (keys, (N, H, Q)).
    With init_dir every network starts from the pretrained init of its seed there."""
    deltas, keys = [], None
    for mode in modes:
        for seed in seeds:
            init = load_init(init_path(init_dir, target, seed)) if init_dir else None
            model = PooledHybForecaster(hub, target, seed=seed, val=mode, level_gap=level_gap, init=init,
                                        local_season=target in config.get('local_season', [])).fit(
                panel, origin, verbose=verbose, refit=config.get('refit', False),
                refit_exclude_weeks=config.get('refit_exclude_weeks', 0))
            k, d = model.predict_delta(panel, origin)
            if keys is not None and not k.equals(keys):
                raise RuntimeError(f'{target}: seeds produced different locations')
            keys = k
            deltas.append(d)
    return keys, np.mean(deltas, axis=0)


def forecast(hub, panel, target, config, verbose=True):
    """Seed-ensembled, calibrated forecast from the latest week with data.

    config: {'seeds': [...], 'calibration': {target: [factor per horizon]},
             'refit': bool, 'refit_exclude_weeks': int, 'local_season': [targets],
             'val': {target: mode or [modes]},
             'pool': {target: {'weight': [per horizon], 'seeds': [...], 'val': mode or [modes],
                               'level_gap': 'nat' or null}},
             'holiday_shift': {target: {'christmas': z shift, 'newyear': z shift}},
             'national_init': {target: {'main': dir, 'pool': dir}
                               or {'median': {'main', 'pool'}, 'interval': {'main', 'pool'}}},
             'pretrained_init': {target: same as national_init} (all optional)}.
    With a list of early-stopping modes, every seed is trained once per mode and all forecasts
    (z-change quantiles) are averaged. With a pool for the target, a second set of networks is
    trained with the pool's settings and averaged the same way, and the two distributions are
    combined by linear_pool with the pool's weight per horizon; the calibration factors then widen
    the pooled forecast. With national_init for the target, the national row is replaced (before the
    holiday shift and the calibration) by the same forecast from networks started from those inits
    (with 'median' and 'interval': the first run's median plus the second run's spread around its median).
    With pretrained_init for the target, every location gets that forecast and the networks without
    pretraining are not trained (pretrained_init and national_init exclude each other).
    """
    origin = panel.latest_origin(target)
    modes = config.get('val', {}).get(target, 'recent')
    modes = modes if isinstance(modes, list) else [modes]
    pool = config.get('pool', {}).get(target)
    if pool:
        if config.get('refit', False):
            raise ValueError('pool is not supported with refit')
        weights = pool['weight']
        if len(weights) != hub.HORIZONS:
            raise ValueError(f'{target}: pool weight needs one value per horizon')
        pool_modes = pool.get('val', 'recent')
        pool_modes = pool_modes if isinstance(pool_modes, list) else [pool_modes]

    def pooled_deltas(init_dirs):
        keys, deltas = seed_mean(hub, panel, target, origin, config, modes, config['seeds'], verbose=verbose,
                                 init_dir=init_dirs.get('main'))
        if pool:
            pool_keys, pool_deltas = seed_mean(hub, panel, target, origin, config, pool_modes, pool['seeds'],
                                               level_gap=pool.get('level_gap'), verbose=verbose,
                                               init_dir=init_dirs.get('pool'))
            if not pool_keys.equals(keys):
                raise RuntimeError(f'{target}: the pool networks produced different locations')
            taus = np.asarray(hub.QUANTILES, dtype=float)
            deltas = np.stack([linear_pool(deltas[:, h], pool_deltas[:, h], taus, w=weights[h])
                               for h in range(hub.HORIZONS)], axis=1)
        return keys, deltas

    national = config.get('national_init', {}).get(target)
    everywhere = config.get('pretrained_init', {}).get(target)
    if national and everywhere:
        raise ValueError(f'{target}: national_init and pretrained_init exclude each other')
    spec = everywhere or national
    if spec:
        parts = (spec['median'], spec['interval']) if 'median' in spec else (spec,)
        for dirs in parts:
            if not dirs.get('main') or (pool and not dirs.get('pool')):
                raise ValueError(f"{target}: {'pretrained_init' if everywhere else 'national_init'} needs 'main' "
                                 "(and 'pool' with a pool) directories")

    def combined(runs):
        if len(runs) == 1:
            return runs[0]
        m = hub.MEDIAN_IDX
        return runs[0][:, :, m:m + 1] + (runs[1] - runs[1][:, :, m:m + 1])

    if everywhere:
        keys, runs = None, []
        for dirs in parts:
            run_keys, run_deltas = pooled_deltas(dirs)
            if keys is not None and not run_keys.equals(keys):
                raise RuntimeError(f'{target}: the pretrained networks produced different locations')
            keys = run_keys
            runs.append(run_deltas)
        deltas = combined(runs)
    else:
        keys, deltas = pooled_deltas({})
    if national:
        row = np.flatnonzero(keys['location'].to_numpy() == hub.NATIONAL)
        if len(row) != 1:
            raise RuntimeError(f'{target}: no national forecast to replace')
        runs = []
        for dirs in parts:
            nat_keys, nat_deltas = pooled_deltas(dirs)
            if not nat_keys.equals(keys):
                raise RuntimeError(f'{target}: the pretrained networks produced different locations')
            runs.append(nat_deltas[row])
        deltas = deltas.copy()
        deltas[row] = combined(runs)
    shift = holiday.shifts(config, target, panel.dates[origin], hub.HORIZONS)
    deltas = holiday.apply(deltas, shift)
    widen = config['calibration'][target]
    values = delta_values(hub, last_z(panel, target, origin, keys), target, deltas, widen=widen)
    if verbose:
        pool_note = (f", pooled with {pool.get('level_gap')} {pool_modes} seeds {pool['seeds']} weight {weights}"
                     if pool else '')
        shift_note = f', {holiday.describe(shift)}' if shift is not None else ''
        if spec:
            who = 'all locations: ' if everywhere else 'national '
            shift_note += (f", {who}median from pretrained networks ({spec['median']['main']}, "
                           f"{spec['median'].get('pool')}), its spread from ({spec['interval']['main']}, "
                           f"{spec['interval'].get('pool')})" if 'median' in spec else
                           f", {who.rstrip(': ')} from pretrained networks ({spec['main']}, {spec.get('pool')})")
        print(f'{target}: data through {panel.dates[origin]:%Y-%m-%d}, {len(keys)} locations, '
              f'early stopping {modes}{pool_note}, widen {widen}{shift_note}')
    return Forecast(target=target, last_date=panel.dates[origin], locations=list(keys['location']),
                    output_type=OUTPUT_TYPE, output_type_ids=hub.QUANTILES, values=values)
