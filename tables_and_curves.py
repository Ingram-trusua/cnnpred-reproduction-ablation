"""Build A1/A2 and learning curves from newly generated training outputs."""
from pathlib import Path
import argparse
import json
import uuid

import numpy as np
import pandas as pd

from core import ROOT, SEEDS, SETTINGS, SETTING_NAMES, MARKETS


def read_runs(inputs):
    """Select the latest complete seed batch for each setting, without mixing batches."""
    candidates = {arm: [] for arm in SETTINGS}
    for config_path in sorted(set(p.resolve() for root in inputs
                                  for p in Path(root).rglob('run_config.json'))):
        config = json.loads(config_path.read_text(encoding='utf-8'))
        batch = config_path.parent
        for arm in config['arms']:
            runs = []
            for seed in config['seeds']:
                directory = batch / f'{arm}_seed{seed}'
                if not (directory / 'test_metrics.csv').is_file():
                    break
                runs.append((seed, directory))
            else:
                if runs:
                    candidates[arm].append((batch.name, config, runs))
    selected = {}
    for arm, batches in candidates.items():
        if batches:
            _, config, runs = max(batches, key=lambda item: item[0])
            selected[arm] = (config, runs)
    return selected


def latex_table(formatted, metric):
    lines = [r'\begin{tabular}{lrrrrr}', r'\hline',
             'Setting & ' + ' & '.join(m.replace('&', r'\&') for m in MARKETS) + r' \\',
             r'\hline']
    for arm in formatted.index:
        lines.append(SETTING_NAMES[arm] + ' & ' + ' & '.join(
            str(formatted.loc[arm, market]).replace(' ± ', r' $\pm$ ')
            for market in MARKETS) + r' \\')
    lines.extend([r'\hline', r'\end{tabular}',
                  f'% Test {metric} (%), mean +/- sample SD across independent seeds.'])
    return '\n'.join(lines) + '\n'


def build(inputs, output, allow_partial=False):
    selected = read_runs(inputs)
    if not selected:
        raise ValueError('No complete training outputs found. Run reproduce.py and ablations.py first.')
    if not allow_partial and (set(selected) != set(SETTINGS) or any(
            sorted(seed for seed, _ in runs) != sorted(SEEDS)
            for _, runs in selected.values())):
        raise ValueError('Expected A-H with seeds 2026, 2027, 2028. Use --allow-partial for a short test.')
    signatures = {tuple(config[key] for key in (
        'epochs', 'batch_size', 'lr', 'deterministic', 'threads', 'num_workers', 'device'))
                  for config, _ in selected.values()}
    if len(signatures) != 1:
        raise ValueError('Selected settings have different training configurations. Select matching --inputs.')
    frames = []
    for arm, (_, runs) in selected.items():
        for seed, directory in runs:
            frame = pd.read_csv(directory / 'test_metrics.csv')
            if (len(frame) != 5 or set(frame.market) != set(MARKETS)
                    or set(frame.arm) != {arm} or set(frame.seed) != {seed}):
                raise ValueError(f'Invalid five-index test metrics in {directory}.')
            numeric = frame[['accuracy', 'macro_f1']].to_numpy()
            if not np.isfinite(numeric).all() or ((numeric < 0) | (numeric > 1)).any():
                raise ValueError(f'Invalid metric value in {directory}.')
            frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    summary = raw.groupby(['arm', 'market'], sort=False)[['macro_f1', 'accuracy']].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    # Keep sample SD undefined for a one-seed smoke test.
    summary.to_csv(output / 'summary.csv')
    raw.to_csv(output / 'per_seed_metrics.csv', index=False)
    for name, metric, label in [('A1', 'macro_f1', 'Macro F1 score'), ('A2', 'accuracy', 'accuracy')]:
        formatted = pd.DataFrame(index=[arm for arm in SETTINGS if arm in selected], columns=MARKETS)
        formatted.index.name = 'Setting'
        for arm in formatted.index:
            for market in MARKETS:
                row = summary.loc[(arm, market)]
                mean = row[f'{metric}_mean'] * 100
                sd = row[f'{metric}_std'] * 100
                formatted.loc[arm, market] = f'{mean:.2f} ± {sd:.2f}' if pd.notna(sd) else f'{mean:.2f} (one seed)'
        formatted.to_csv(output / f'table_{name}.csv')
        (output / f'table_{name}.tex').write_text(latex_table(formatted, label), encoding='utf-8')
    (output / 'selected_inputs.json').write_text(json.dumps(
        {arm: [str(directory) for _, directory in runs] for arm, (_, runs) in selected.items()}, indent=2) + '\n',
        encoding='utf-8')
    if all(arm in selected for arm in ('A', 'B')):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        curves = {}
        epoch_sets = []
        for arm in ('A', 'B'):
            frames = []
            for _, directory in selected[arm][1]:
                frame = pd.read_csv(directory / 'epoch_metrics.csv')
                if frame.epoch.duplicated().any():
                    raise ValueError(f'Duplicate epoch in {directory}.')
                epoch_sets.append(tuple(frame.epoch))
                frames.append(frame)
            curves[arm] = pd.concat(frames).groupby('epoch', sort=True).mean(numeric_only=True)
        if len(set(epoch_sets)) != 1:
            raise ValueError('Learning curves have different epoch ranges; select matching complete runs.')
        combined = pd.concat({arm: values for arm, values in curves.items()}, axis=1)
        combined.columns = [f'{arm}_{metric}' for arm, metric in combined.columns]
        combined.to_csv(output / 'curve_means.csv')
        plt.rcParams.update({'font.family': 'serif', 'font.size': 9})
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
        for arm, color, title in [('A', '#777777', 'Reproduced'), ('B', '#00549B', 'Dropout')]:
            for split, style in [('train', '-'), ('validation', '--')]:
                for ax, metric in zip(axes, ['loss', 'macro_f1']):
                    ax.plot(curves[arm].index, curves[arm][f'{split}_{metric}'],
                            color=color, linestyle=style, linewidth=1,
                            label=f'{title}: {"training" if split == "train" else "validation"}')
        for ax, ylabel in zip(axes, ['BCE', 'Macro F1 score']):
            ax.set(xlabel='Epoch', ylabel=ylabel)
            ax.grid(alpha=.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
        fig.tight_layout(rect=(0, .20, 1, 1))
        fig.savefig(output / 'learning_curves.pdf', bbox_inches='tight')
        fig.savefig(output / 'learning_curves.png', dpi=200, bbox_inches='tight')
        plt.close(fig)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path, default=[ROOT / 'outputs'])
    parser.add_argument('--output-root', type=Path, default=ROOT / 'generated')
    parser.add_argument('--allow-partial', action='store_true', help='Allow fewer settings/seeds for a short test.')
    args = parser.parse_args(argv)
    # Every invocation writes to a fresh directory, preserving earlier generated tables.
    out = args.output_root.resolve() / f'figures_{uuid.uuid4().hex[:12]}'
    out.mkdir(parents=True, exist_ok=False)
    try:
        build(args.inputs, out, args.allow_partial)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f'GENERATED_DIRECTORY={out}')


if __name__ == '__main__':
    main()
