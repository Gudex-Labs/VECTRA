# Corpora and checkpoints

The [short training example](../../examples/tiny_byte_training.py) generates its synthetic files locally. Trained weights and the literary inputs remain in the research workspace. The aggregate archive records their metrics. [Benchmark evidence](BENCHMARKS.md)

For another experiment, prepare two different UTF-8 files of up to 16 MiB each. Split permitted material by document and keep an untouched test set outside the trainer. At batch 32, each file needs at least 64 raw bytes and the training file needs about 1,000,032 bytes for a million-target budget in one epoch.

```text
python -B research/stage02_3_1/train.py --train PATH_TO_TRAIN --val PATH_TO_VALIDATION --out runs/my-nano --batch 32 --threads 4 --max-tokens 1000000 --eval-tokens 8192
```

To resume, use the same directory, corpus, configuration, threads, NumPy version and total budget and add `--resume`. Save the settings and hashes with experiment results. [Checkpoint format and limits](MEMORY.md)

The literary experiment used Gogol, Goncharov and Turgenev for training and Tolstoy's *Childhood* for validation. The [local Wikisource downloader](../../scripts/build_natural.py) obtains candidate inputs and writes source revisions and hashes. Match revisions and hashes when reproducing an experiment. Review the terms of the particular digital editions before redistribution. [Synthetic corpus generator](../../scripts/make_synthetic.py)
