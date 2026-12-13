# CNNpred: Reproduction and Ablation Study

The project reproduces CNNpred on five U.S. stock indices and compares three implementation changes: active dropout, training-only standardization, and tail pooling.

## Files

- `reproduce.py`: run the reproduced model (setting A).
- `ablations.py`: run the seven modified settings (B–H).
- `core.py`: shared data preparation, model, training and evaluation code.
- `tables_and_curves.py`: calculate the complete Macro F1 score and accuracy tables and plot the learning curves from newly generated training records.
- `data/`: the five original CNNpred CSV files.

## Run

Training defaults are 200 epochs, batch size 128, learning rate 0.0001, and seeds 2026, 2027 and 2028. The checkpoint with the highest pooled validation Macro F1 score is selected in memory for test evaluation. 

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

## Sources

- Model and original implementation: Ehsan Hoseinzade and Saman Haratizadeh, *CNNpred: CNN-based stock market prediction using a diverse set of variables* (2019), and [CNNpred-pytorch](https://github.com/hoseinzadeehsan/CNNpred-pytorch), commit [`217c1542c9f9bf005a5a726b557eee31a1e4bf88`](https://github.com/hoseinzadeehsan/CNNpred-pytorch/tree/217c1542c9f9bf005a5a726b557eee31a1e4bf88).
- Dataset: [CNNpred, UCI Machine Learning Repository](https://doi.org/10.24432/C55P70), 2019, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV files are included unchanged.
