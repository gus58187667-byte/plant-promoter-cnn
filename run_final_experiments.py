"""BIO project: cross-host transfer and 2a hyperparameter search.
Place this script in BioDL. Uses existing split CSVs, no new data download.
"""
from pathlib import Path
import argparse
import copy
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 42
EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 128
WEIGHT_DECAY = 0.001
GC_LEAF, GC_PROTO = 0.23, 0.50
BASE = Path(__file__).resolve().parent
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_splits(folder):
    names = ['train', 'val', 'test']
    dfs = [pd.read_csv(folder / f'{name}_split.csv') for name in names]
    groups = []
    for name, df in zip(names, dfs):
        assert set(['sequence', 'host', 'enrichment']).issubset(df.columns), name
        assert df.sequence.str.fullmatch('[ACGT]{170}').fillna(False).all(), name
        assert df.host.isin([0, 1]).all() and set(df.host) == {0, 1}, name
        assert np.isfinite(df.enrichment).all(), name
        assert not df.duplicated(['sequence', 'host']).any(), name
        groups.append(set(df.sequence))
        print(name, 'rows:', len(df), 'Leaf:', (df.host == 0).sum(),
              'Proto:', (df.host == 1).sum(), flush=True)
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]), 'Sequence overlap between splits!'
    return dfs


def target_stats(df):
    return {int(h): (float(g.enrichment.mean()), max(float(g.enrichment.std(ddof=0)), 1e-8))
            for h, g in df.groupby('host')}


def dataset(df, stats=None):
    # A,C,G,T channel order identical to previous code.
    raw = np.frombuffer(''.join(df.sequence).encode('ascii'), dtype=np.uint8).reshape(-1, 170)
    lut = np.zeros(256, dtype=np.uint8)
    for i, base in enumerate('ACGT'):
        lut[ord(base)] = i
    x = np.eye(4, dtype=np.float32)[lut[raw]].transpose(0, 2, 1).copy()
    h = df.host.to_numpy(dtype=np.int64)
    y = df.enrichment.to_numpy(dtype=np.float32).copy()
    if stats is not None:
        for host, (mean, std) in stats.items():
            mask = h == host
            y[mask] = (y[mask] - mean) / std
        assert set(h).issubset(stats), 'Missing training statistics'
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(h).reshape(-1, 1), torch.from_numpy(y))


def loader(ds, shuffle=False):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(SEED) if shuffle else None,
                      pin_memory=DEVICE.type == 'cuda')


class CNN(nn.Module):
    def __init__(self, mode, dropout=0.30):
        super().__init__()
        self.mode = mode
        channels = {'seq': 4, 'gc': 5, '2a': 6}[mode]
        self.features = nn.Sequential(
            nn.Conv1d(channels, 128, 13, padding=6), nn.BatchNorm1d(128),
            nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.15),
            nn.Conv1d(128, 128, 7, padding=3), nn.BatchNorm1d(128),
            nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.15),
            nn.AdaptiveAvgPool1d(8), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, dna, host, gc_ref=GC_LEAF):
        if self.mode == '2a':
            label = F.one_hot(host.squeeze(1).long(), 2).to(dna.dtype)
            dna = torch.cat([dna, label.unsqueeze(-1).expand(-1, -1, 170)], dim=1)
        elif self.mode == 'gc':
            gc = (dna[:, 1, :].sum(1, keepdim=True) + dna[:, 2, :].sum(1, keepdim=True)) / 170.0
            dev = (gc - gc_ref).abs().unsqueeze(-1).expand(-1, 1, 170)
            dna = torch.cat([dna, dev], dim=1)
        return self.head(self.features(dna)).squeeze(1)


def fit(name, mode, train_ds, val_ds, out, stats, lr=0.0005, dropout=0.30, epochs=EPOCHS):
    seed_all(SEED)
    model = CNN(mode, dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    tr, va = loader(train_ds, True), loader(val_ds)
    best, best_epoch, state, wait, hist = float('inf'), 0, None, 0, []
    print(f'\n===== {name} =====', flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, h, y in tr:
            x, h, y = x.to(DEVICE), h.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x, h), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        tl = total / len(train_ds)
        model.eval()
        total = 0.0
        with torch.no_grad():
            for x, h, y in va:
                x, h, y = x.to(DEVICE), h.to(DEVICE), y.to(DEVICE)
                total += loss_fn(model(x, h), y).item() * len(y)
        vl = total / len(val_ds)
        if not np.isfinite(vl):
            raise RuntimeError(f'{name}: non-finite validation loss')
        hist.append({'epoch': epoch, 'train_mse': tl, 'val_mse': vl})
        print(f'{name} Epoch {epoch:02d} | Train {tl:.4f} | Val {vl:.4f}', flush=True)
        if vl < best:
            best, best_epoch, wait = vl, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= PATIENCE:
            print('Early stopping', flush=True)
            break
    model.load_state_dict(state)
    model.eval()
    torch.save(state, out / f'{name}.pth')
    pd.DataFrame(hist).to_csv(out / f'{name}_history.csv', index=False)
    plt.figure(figsize=(8, 5))
    plt.plot([r['epoch'] for r in hist], [r['train_mse'] for r in hist], label='Train')
    plt.plot([r['epoch'] for r in hist], [r['val_mse'] for r in hist], label='Validation')
    plt.axvline(best_epoch, linestyle='--', label='Best epoch')
    plt.xlabel('Epoch'); plt.ylabel('Normalized MSE'); plt.title(name); plt.legend()
    plt.tight_layout(); plt.savefig(out / f'{name}_loss.png', dpi=160); plt.close()
    info = dict(model=name, mode=mode, lr=lr, dense_dropout=dropout,
                best_val_mse=best, best_epoch=best_epoch, epochs_run=len(hist),
                seed=SEED, weight_decay=WEIGHT_DECAY,
                target_stats={str(k): list(v) for k, v in stats.items()})
    (out / f'{name}_config.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    return model, info


def predict(model, ds, stats, source_scale=False, gc_ref=GC_LEAF):
    ys, ps, hs = [], [], []
    model.eval()
    with torch.no_grad():
        for x, h, y in loader(ds):
            p = model(x.to(DEVICE), h.to(DEVICE), gc_ref).cpu().numpy()
            host = h.numpy().reshape(-1)
            if source_scale:
                # Never use target (Proto) labels for inverse scaling.
                mean, std = stats[0]
                p = p * std + mean
            else:
                for key, (mean, std) in stats.items():
                    mask = host == key
                    p[mask] = p[mask] * std + mean
            ys.append(y.numpy()); ps.append(p); hs.append(host)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(hs)


def metrics(name, yt, yp, host):
    return dict(model=name, host=host, n=len(yt),
                Spearman=float(spearmanr(yt, yp).statistic),
                Pearson=float(pearsonr(yt, yp).statistic),
                R2=float(r2_score(yt, yp)), RMSE=float(np.sqrt(mean_squared_error(yt, yp))))


def record_predictions(name, model, ds, df, stats, out, source_scale=False, gc_ref=GC_LEAF):
    yt, yp, hosts = predict(model, ds, stats, source_scale, gc_ref)
    pred = df[['sequence', 'host', 'enrichment']].copy()
    pred['prediction'] = yp
    pred.to_csv(out / f'{name}_predictions.csv', index=False)
    rows = []
    for h, label in [(0, 'Leaf'), (1, 'Proto')]:
        mask = hosts == h
        if mask.any():
            rows.append(metrics(name, yt[mask], yp[mask], label))
    return rows


def transfer(train, val, test, out, epochs):
    out.mkdir(parents=True, exist_ok=True)
    leaf_train = train[train.host == 0].copy()
    leaf_val = val[val.host == 0].copy()
    # Use held-out sequence groups in both hosts; no Proto targets in fitting.
    stats = target_stats(leaf_train)
    tr, va = dataset(leaf_train, stats), dataset(leaf_val, stats)
    te = dataset(test)
    seq, _ = fit('transfer_seq', 'seq', tr, va, out, stats, epochs=epochs)
    gc, _ = fit('transfer_gc', 'gc', tr, va, out, stats, epochs=epochs)
    rows = record_predictions('T1_seq', seq, te, test, stats, out, True)
    rows += record_predictions('T2_gc_ref_023', gc, te, test, stats, out, True, GC_LEAF)
    # Same trained weights, same Proto test samples, only reference changes.
    proto_test = test[test.host == 1].copy()
    rows += record_predictions('T3_gc_ref_050', gc, dataset(proto_test), proto_test,
                               stats, out, True, GC_PROTO)
    result = pd.DataFrame(rows)
    result.to_csv(out / 'transfer_comparison.csv', index=False)
    print('\n===== TRANSFER RESULTS =====\n' + result.to_string(index=False), flush=True)
    print('Note: 0.50 was previously estimated from Proto training labels in pooled EDA. '
          'T3 is target-informed reference transfer, not strict zero-shot.', flush=True)


def tune(train, val, test, out, epochs):
    out.mkdir(parents=True, exist_ok=True)
    stats = target_stats(train)
    tr, va, te = dataset(train, stats), dataset(val, stats), dataset(test)
    configs = [('baseline', 0.0005, 0.30), ('T1_lr_0001', 0.0001, 0.30),
               ('T2_lr_001', 0.001, 0.30), ('T3_dropout_040', 0.0005, 0.40),
               ('T4_dropout_020', 0.0005, 0.20)]
    trials = []
    for name, lr, drop in configs:
        model, info = fit(name, '2a', tr, va, out, stats, lr, drop, epochs)
        trials.append({k: v for k, v in info.items() if k != 'target_stats'})
        pd.DataFrame(trials).to_csv(out / 'tuning_validation.csv', index=False)
        del model
    table = pd.DataFrame(trials).sort_values('best_val_mse').reset_index(drop=True)
    table.to_csv(out / 'tuning_validation.csv', index=False)
    print('\n===== TUNING VALIDATION RANKING =====\n' + table.to_string(index=False), flush=True)
    winner = table.iloc[0]
    # Evaluate only the baseline and validation-selected winner; no test-based selection.
    rows = []
    for name in dict.fromkeys(['baseline', str(winner.model)]):
        info = next(t for t in trials if t['model'] == name)
        model = CNN('2a', info['dense_dropout']).to(DEVICE)
        model.load_state_dict(torch.load(out / f'{name}.pth', map_location=DEVICE, weights_only=True))
        rows += record_predictions(name, model, te, test, stats, out)
    pd.DataFrame(rows).to_csv(out / 'tuning_test_comparison.csv', index=False)
    print('\n===== BASELINE VS SELECTED TEST =====\n' + pd.DataFrame(rows).to_string(index=False), flush=True)
    print('Best validation config:', winner.model, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['all', 'transfer', 'tune'], default='all')
    p.add_argument('--split-dir', type=Path)
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--out-dir', type=Path, default=BASE / 'final_experiment_results')
    args = p.parse_args()
    if args.epochs < 1:
        p.error('--epochs must be positive')
    folder = args.split_dir
    if folder is None:
        folder = next((d for d in [BASE / 'six_model_results', BASE / 'compare_results']
                       if all((d / f'{n}_split.csv').is_file() for n in ['train', 'val', 'test'])), None)
    if folder is None:
        raise FileNotFoundError('Existing split CSV files not found in six_model_results or compare_results.')
    print('Device:', DEVICE, flush=True)
    if DEVICE.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print('Split directory:', folder, flush=True)
    train, val, test = read_splits(folder)
    if args.mode in ['all', 'transfer']:
        transfer(train, val, test, args.out_dir / 'transfer', args.epochs)
    if args.mode in ['all', 'tune']:
        tune(train, val, test, args.out_dir / 'tuning', args.epochs)
    print('\nDone:', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
