# CL_Architecture_HAT

**PAI-SG Phase 11 `HAT` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| HAT | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.974 | 5 / 5 |

## Method

Learned per-task unit masks with gradient blocking. Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Serra et al., Overcoming catastrophic forgetting with hard attention to the task, ICML 2018

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, task identity known (task-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_hat` | 0.974 | 0.908 | 0.918 | 1.238 -> 0.229 | pass |
| 778 | `cl_hat_s778` | 0.969 | 0.910 | 0.920 | 1.228 -> 0.238 | pass |
| 779 | `cl_hat_s779` | 0.971 | 0.890 | 0.900 | 1.314 -> 0.214 | pass |
| 780 | `cl_hat_s780` | 0.970 | 0.847 | 0.857 | 1.192 -> 0.231 | pass |
| 781 | `cl_hat_s781` | 0.947 | 0.830 | 0.840 | 1.251 -> 0.219 | pass |

All 5 finished seeds: mean 0.966, range 0.947 - 0.974 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| hat_capacity_used | [0.86, 0.84, 0.86, 0.85, 0.89] |
| til | [0.9866, 0.9765, 0.9549, 0.9675, 0.9766, 0.9805] |
| cil | [0.913, 0.9715, 0.9479, 0.9529, 0.9682, 0.9805] |
| forgetting | 0.0017 |
| ref_forgetting | 0.0847 |
| scenario | TIL |
| ref_sequential | 0.9081 |
| epochs | 15 |
| train_min | 0.5 |
| peak_vram_gb | 0.67 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model hat --name cl_hat
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
