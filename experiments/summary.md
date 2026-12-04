# Hyperparameter experiments — spatial-temporal point classifier

Generated: 2026-12-04 18:09:54

All runs use the same tile-level split, data, architecture, and augmentation. Each variant changes one choice from the baseline. Test metrics use a fixed 0.5 threshold.

## Results

| Run | Init | Optimizer | LR | Schedule | Momentum | WD | Dropout | Val F1 | Test F1 | Test bal. acc. | Test AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sched_none | default | adamw | 0.001 | none | 0.9 | 0.01 | 0.1 | 0.5116 | 0.4914 | 0.6545 | 0.7049 |
| reg_wd_0.1 | default | adamw | 0.001 | cosine | 0.9 | 0.1 | 0.1 | 0.4853 | 0.4855 | 0.6494 | 0.6960 |
| reg_dropout_0.2 | default | adamw | 0.001 | cosine | 0.9 | 0.01 | 0.2 | 0.5000 | 0.4828 | 0.6468 | 0.6938 |
| baseline | default | adamw | 0.001 | cosine | 0.9 | 0.01 | 0.1 | 0.4892 | 0.4800 | 0.6441 | 0.6947 |
| opt_rmsprop | default | rmsprop | 0.001 | cosine | 0.9 | 0.01 | 0.1 | 0.5263 | 0.4762 | 0.6383 | 0.6993 |
| opt_adam | default | adam | 0.001 | cosine | 0.9 | 0.01 | 0.1 | 0.4964 | 0.4740 | 0.6391 | 0.6918 |
| init_xavier | xavier | adamw | 0.001 | cosine | 0.9 | 0.01 | 0.1 | 0.4789 | 0.4734 | 0.6393 | 0.7067 |
| init_kaiming | kaiming | adamw | 0.001 | cosine | 0.9 | 0.01 | 0.1 | 0.4766 | 0.4653 | 0.6148 | 0.6509 |
| sched_step | default | adamw | 0.001 | step | 0.9 | 0.01 | 0.1 | 0.4586 | 0.4633 | 0.6285 | 0.6802 |
| lr_1e-4 | default | adamw | 0.0001 | cosine | 0.9 | 0.01 | 0.1 | 0.4712 | 0.4410 | 0.6018 | 0.6594 |
| momentum_0.99 | default | adamw | 0.001 | cosine | 0.99 | 0.01 | 0.1 | 0.4524 | 0.3978 | 0.5636 | 0.6204 |

## Axis variants (test F1)

- **initialization**: baseline=0.4800, init_xavier=0.4734, init_kaiming=0.4653
- **learning_rate**: baseline=0.4800, lr_1e-4=0.4410
- **schedule**: baseline=0.4800, sched_step=0.4633, sched_none=0.4914
- **momentum**: baseline=0.4800, momentum_0.99=0.3978
- **optimizer**: baseline=0.4800, opt_adam=0.4740, opt_rmsprop=0.4762
- **regularization**: baseline=0.4800, reg_dropout_0.2=0.4828, reg_wd_0.1=0.4855

## Best run

- **sched_none** (`--scheduler none`)
- Test F1: 0.4914
- Test accuracy: 0.6510
- Test balanced accuracy: 0.6545
- Test AUC: 0.7049
- Confusion matrix (tn, fp, fn, tp): 123, 67, 22, 43

All runs use a fixed 0.5 decision threshold.
