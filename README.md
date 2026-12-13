# CNNpred: Reproduction and Ablation Study

Companion code for Yupeng Zhan's Deep Learning final project at Johns Hopkins University. The project reproduces CNNpred on five U.S. stock indices and compares three implementation changes: active dropout, training-only standardization, and tail pooling.

## Files

- `reproduce.py`: run the reproduced model (setting A).
- `ablations.py`: run the seven modified settings (B–H).
- `core.py`: shared data preparation, model, training and evaluation code.
- `tables_and_curves.py`: calculate the complete Macro F1 score and accuracy tables and plot the learning curves from newly generated training records.
- `data/`: the five original CNNpred CSV files.

## Run

The code was tested with Python 3.12. Install the dependencies in `requirements.txt`, using a PyTorch build compatible with your machine. In this project directory, run:

```bash
python -m pip install -r requirements.txt
python reproduce.py
python ablations.py
python tables_and_curves.py
```

Training defaults are 200 epochs, batch size 128, learning rate 0.0001, and seeds 2026, 2027 and 2028. The checkpoint with the highest pooled validation Macro F1 score is selected in memory for test evaluation. GPU is selected automatically when CUDA is available; otherwise the code uses CPU. To force CPU, add `--device cpu` to both training commands.

Setting A and settings B–H together form all eight combinations:

| Setting | Active dropout | Training-only standardization | Tail pooling |
|---|---|---|---|
| A | Off | Off | Off |
| B | On | Off | Off |
| C | Off | On | Off |
| D | On | On | Off |
| E | Off | Off | On |
| F | On | Off | On |
| G | Off | On | On |
| H | On | On | On |

To run all eight settings in one command instead of the two training commands above:

```bash
python ablations.py --arms A B C D E F G H
```

For a short execution check rather than the full experiment:

```bash
python ablations.py --arms A B --seeds 2026 --epochs 2
python tables_and_curves.py --allow-partial
```

Use separate `--output-root` directories for short checks and full experiments. The plotting script accepts `--inputs` to select the corresponding training directory. A normal run of the plotting script expects all eight settings and the three report seeds; `--allow-partial` permits smaller checks and leaves sample SD undefined for a single seed.

## Outputs

Each training invocation creates a new directory under `outputs/`. Each setting and seed produces `epoch_metrics.csv` and `test_metrics.csv`; the batch also records its settings in `run_config.json`. Scores are stored as fractions and converted to percentages in the tables.

The table and curve script reads these new records and creates a new directory under `generated/`, containing A1/A2 tables in CSV and LaTeX, their statistics, and learning curves in PDF and PNG. Both tables contain all five indices. Training records and generated files are excluded from Git. Historical results and model checkpoints are not included. Retraining can produce numerical differences, particularly with nondeterministic GPU operations.

## Sources

- Model and original implementation: Ehsan Hoseinzade and Saman Haratizadeh, *CNNpred: CNN-based stock market prediction using a diverse set of variables* (2019), and [CNNpred-pytorch](https://github.com/hoseinzadeehsan/CNNpred-pytorch), commit [`217c1542c9f9bf005a5a726b557eee31a1e4bf88`](https://github.com/hoseinzadeehsan/CNNpred-pytorch/tree/217c1542c9f9bf005a5a726b557eee31a1e4bf88).
- Dataset: [CNNpred, UCI Machine Learning Repository](https://doi.org/10.24432/C55P70), 2019, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV files are included unchanged.

The upstream code repository does not specify a software license. This repository preserves its attribution and does not claim an MIT or other open-source license for that code. The dataset's CC BY 4.0 license applies to the dataset, not to the software.
