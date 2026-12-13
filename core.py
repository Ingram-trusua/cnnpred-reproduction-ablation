"""Shared CNNpred data, model and training code; import this from the run scripts.

Based on hoseinzadeehsan/CNNpred-pytorch (commit
217c1542c9f9bf005a5a726b557eee31a1e4bf88), with the report's three changes.
Data: CNNpred, UCI Machine Learning Repository, DOI 10.24432/C55P70,
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
"""
from pathlib import Path
import argparse
import csv
from datetime import datetime, timezone
import json
import os
import random
import uuid

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, scale
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
SEEDS = (2026, 2027, 2028)
FILES = (
    'Processed_DJI.csv', 'Processed_NASDAQ.csv', 'Processed_NYSE.csv',
    'Processed_RUSSELL.csv', 'Processed_S&P.csv',
)
MARKETS = ('S&P 500', 'DJI', 'NASDAQ', 'NYSE', 'RUSSELL')
# Values are (active dropout, training-only standardization, tail pooling).
SETTINGS = {
    'A': (False, False, False), 'B': (True, False, False),
    'C': (False, True, False), 'D': (True, True, False),
    'E': (False, False, True), 'F': (True, False, True),
    'G': (False, True, True), 'H': (True, True, True),
}
SETTING_NAMES = {
    'A': 'Reproduced model', 'B': 'Dropout only',
    'C': 'Standardization only', 'D': 'Dropout + standardization',
    'E': 'Tail pooling only', 'F': 'Dropout + tail',
    'G': 'Standardization + tail', 'H': 'All three changes',
}


class WholeDataset(Dataset):
    def __init__(self, data, target):
        self.data, self.target = data, target

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return self.data[index], self.target[index]


def batches(dataset, batch_size, device, shuffle=True, num_workers=0):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        drop_last=False, num_workers=num_workers, pin_memory=False)
    for data, labels in loader:
        yield (data.unsqueeze(1).float().to(device, non_blocking=True),
               labels.float().to(device, non_blocking=True))


def windows(data, targets, seq_len=60):
    x, y = [], []
    targets = np.asarray(targets)
    for start in range(len(data) - seq_len + 1):
        x.append(data[start:start + seq_len])
        y.append(targets[start + seq_len - 1])
    return np.asarray(x), np.asarray(y)


def prepare_data(data_dir, training_only_standardization=False):
    """Keep the report's file order, labels, daily boundaries and 60-day windows."""
    pooled = {split: [[], []] for split in ('train', 'validation', 'test')}
    by_market = {}
    for filename in FILES:
        path = Path(data_dir) / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; set --data-dir to the CSV directory.')
        raw = pd.read_csv(path, index_col='Date')
        market = str(raw['Name'].iloc[0])
        data = raw.drop(columns='Name')
        # Retain the public implementation's labels: rise/flat=1, fall=0.
        target = (data['Close'][1:] / data['Close'][:-1].values).astype(int)
        data = data[:-1]
        target.index = data.index
        data = data[200:].fillna(0)
        target = target.loc[data.index]
        if data.shape[1] != 82:
            raise ValueError(f'{filename}: expected 82 numeric input features.')
        pre = data[data.index < '2016-04-21']
        pre_target = target[target.index < '2016-04-21']
        split = int(.75 * len(pre))
        if training_only_standardization:
            scaler = StandardScaler().fit(pre.iloc[:split])
            pre_values = scaler.transform(pre)
            valid_values = pre_values[split - 60:]
            test_values = scaler.transform(data[data.index >= '2016-04-21'])
        else:
            pre_values = scale(pre)
            valid_values = scale(pre_values[split - 60:])
            full_values = pd.DataFrame(scale(data.values), columns=data.columns,
                                       index=data.index)
            test_values = full_values[full_values.index >= '2016-04-21'].to_numpy()
        daily = {
            'train': (pre_values[:split], pre_target.iloc[:split]),
            'validation': (valid_values, pre_target.iloc[split - 60:]),
            'test': (test_values, target[target.index >= '2016-04-21']),
        }
        by_market[market] = {}
        for name, (values, labels) in daily.items():
            x, y = windows(values, labels)
            if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
                raise ValueError(f'Invalid input or label in {market}/{name}.')
            by_market[market][name] = WholeDataset(x, y)
            pooled[name][0].extend(x)
            pooled[name][1].extend(y)
    if len(by_market) != 5:
        raise ValueError('Expected five different markets.')
    datasets = {name: WholeDataset(np.asarray(x), np.asarray(y))
                for name, (x, y) in pooled.items()}
    return datasets, by_market


class TailAwareMaxPool2d(nn.MaxPool2d):
    def forward(self, x):
        pooled = super().forward(x)
        if x.shape[2] % 2:
            tail = nn.functional.max_pool2d(x[:, :, -3:, :], kernel_size=(3, 1))
            pooled = torch.cat((pooled[:, :, :-1, :], tail), dim=2)
        return pooled


class CNNpred(nn.Module):
    def __init__(self, active_dropout=False, tail_pooling=False, drop=.1):
        super().__init__()
        self.active_dropout = active_dropout
        self.conv1 = nn.Conv2d(1, 8, kernel_size=(1, 82))
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 8, kernel_size=(3, 1))
        self.relu2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1))
        self.conv3 = nn.Conv2d(8, 8, kernel_size=(3, 1))
        self.relu3 = nn.ReLU()
        pool = TailAwareMaxPool2d if tail_pooling else nn.MaxPool2d
        self.pool2 = pool(kernel_size=(2, 1))
        self.drop1 = nn.Dropout(drop)
        self.fc1 = nn.Linear(104, 1)
        self.sig1 = nn.Sigmoid()

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.pool1(x)
        x = self.relu3(self.conv3(x))
        x = self.pool2(x)
        x = x.view(x.shape[0], -1)
        if self.active_dropout:
            x = self.drop1(x)
        return self.sig1(self.fc1(x))


def set_seed(seed, threads=4, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False


def evaluate(model, dataset, batch_size, device, num_workers=0, shuffle=True):
    model.eval()
    loss_fn = nn.BCELoss()
    losses, predicted, labels = [], [], []
    with torch.no_grad():
        for x, y in batches(dataset, batch_size, device, shuffle, num_workers):
            probabilities = model(x).view(-1)
            losses.append(loss_fn(probabilities, y).item())
            predicted.extend((probabilities > .5).int().cpu().tolist())
            labels.extend(y.cpu().tolist())
    return (float(np.mean(losses)), float(accuracy_score(labels, predicted)),
            float(f1_score(labels, predicted, average='macro')))


def train_model(datasets, active_dropout, tail_pooling, *, device='cpu',
                epochs=200, batch_size=128, lr=1e-4, num_workers=0,
                drop=.1, callback=None):
    """Select the best validation Macro F1 checkpoint in memory, then return it."""
    model = CNNpred(active_dropout, tail_pooling, drop).to(device)
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=.5, patience=20, threshold=.001,
        threshold_mode='rel', cooldown=0, min_lr=1e-5, eps=1e-8)
    history, best_state = [], None
    best_f1, stale_epochs = -1., 0
    for epoch in range(1, epochs + 1):
        # The reproduced setting keeps the original eval-mode optimization.
        model.train() if active_dropout else model.eval()
        losses, predicted, labels = [], [], []
        for x, y in batches(datasets['train'], batch_size, device,
                            num_workers=num_workers):
            probabilities = model(x).view(-1)
            loss = loss_fn(probabilities, y)
            predicted.extend((probabilities > .5).int().detach().cpu().tolist())
            labels.extend(y.detach().cpu().tolist())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses))
        train_acc = float(accuracy_score(labels, predicted))
        train_f1 = float(f1_score(labels, predicted, average='macro'))
        scheduler.step(train_loss)
        val_loss, val_acc, val_f1 = evaluate(
            model, datasets['validation'], batch_size, device, num_workers)
        row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                   train_macro_f1=train_f1, validation_loss=val_loss,
                   validation_accuracy=val_acc, validation_macro_f1=val_f1,
                   lr=optimizer.param_groups[0]['lr'])
        history.append(row)
        if callback is not None:
            callback(row)
        if val_f1 > best_f1:
            best_f1, stale_epochs = val_f1, 0
            best_state = {name: value.detach().clone()
                          for name, value in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs == 200:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def main(default_arms, argv=None):
    parser = argparse.ArgumentParser(description='Train the report CNNpred settings.')
    parser.add_argument('--arms', nargs='+', choices=list(SETTINGS), default=default_arms)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:N')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--deterministic', action='store_true')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0 or args.num_workers < 0:
        parser.error('epochs, batch size, threads and lr must be positive; workers must be nonnegative.')
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Do not repeat an arm or a seed in one batch.')
    if any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
        parser.error('Seeds must be between 0 and 2**32-1.')
    if args.deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    name = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    try:
        device = torch.device(name)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Use auto, cpu, cuda or cuda:N.')
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('CUDA is unavailable; use --device cpu or install a CUDA-enabled PyTorch build.')
            device = torch.device('cuda', 0 if device.index is None else device.index)
            torch.cuda.set_device(device)
    except (ValueError, RuntimeError, AssertionError) as error:
        parser.error(str(error))
    batch = args.output_root.resolve() / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid.uuid4().hex[:8])
    batch.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(data_dir=str(args.data_dir.resolve()), output_root=str(args.output_root.resolve()),
                  device=str(device), torch_version=torch.__version__,
                  setting_flags={arm: SETTINGS[arm] for arm in args.arms})
    (batch / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(f'OUTPUT_DIRECTORY={batch}', flush=True)
    prepared = {}
    for arm in args.arms:
        active, standardized, tail = SETTINGS[arm]
        if standardized not in prepared:
            prepared[standardized] = prepare_data(args.data_dir.resolve(), standardized)
        datasets, by_market = prepared[standardized]
        for seed in args.seeds:
            out = batch / f'{arm}_seed{seed}'
            out.mkdir()
            set_seed(seed, args.threads, args.deterministic)
            with (out / 'epoch_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = None

                def record(row):
                    nonlocal writer
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    if row['epoch'] == 1 or row['epoch'] % 20 == 0 or row['epoch'] == args.epochs:
                        print(f"{arm} seed={seed} epoch={row['epoch']}/{args.epochs} "
                              f"train_BCE={row['train_loss']:.4f} val_BCE={row['validation_loss']:.4f} "
                              f"val_Macro_F1={row['validation_macro_f1']:.4f}", flush=True)

                model, _ = train_model(
                    datasets, active, tail, device=device, epochs=args.epochs,
                    batch_size=args.batch_size, lr=args.lr, num_workers=args.num_workers,
                    callback=record)
            rows = []
            for market, splits in by_market.items():
                _, accuracy, macro_f1 = evaluate(
                    model, splits['test'], args.batch_size, device, args.num_workers, shuffle=False)
                label = {'S&P': 'S&P 500', 'NYA': 'NYSE', 'RUT': 'RUSSELL'}.get(market, market)
                rows.append(dict(arm=arm, seed=seed, market=label,
                                 accuracy=accuracy, macro_f1=macro_f1))
            pd.DataFrame(rows).to_csv(out / 'test_metrics.csv', index=False)
            print(f'COMPLETE {arm} seed={seed}: five-index test metrics saved.', flush=True)
    print(f'BATCH_COMPLETE={batch}', flush=True)
    return batch


if __name__ == '__main__':
    print('core.py is a shared module. Run reproduce.py or ablations.py to train.')
