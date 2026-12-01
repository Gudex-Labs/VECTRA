# Benchmark evidence

[Русский](../ru/BENCHMARKS.md) · [Aggregate data](../../benchmarks/reference_results.json) · [Research report](RESEARCH_REPORT.md)

The archived measurements cover different protocols. The language experiment counts UTF-8 target bytes. The timing and capacity tests below count synthetic IDs. Compare byte and BPE systems on a shared corpus using bits per byte and separately report throughput per input byte.

## Nano byte prediction

The preserved Nano run executed 31,250 commits for 1,000,000 target bytes at batch 32. It used binary codes, Code SGD, a fixed sparse topology and streaming. Validation used 8,192 transitions from Tolstoy's *Childhood*, separate from the training authors. Smoothed unigram and bigram baselines were fitted on planned training transitions and evaluated on the same positions.

| Model | Validation loss, nats/byte | Perplexity | Byte accuracy |
|---|---:|---:|---:|
| Nano | 1.587045 | 4.889281 | 47.4487% |
| Bigram | 1.750078 | 5.755053 | 41.6382% |
| Unigram | 2.856071 | 17.393062 | 31.2866% |

The stored interval of 723.016 seconds corresponds to about 1,383 byte targets/s including periodic evaluation and checkpoint writes. Later validation from the preserved checkpoint reproduced the reported loss and accuracy. This run did not establish dialogue, coherent generation or performance against a matched Transformer or GRU. [Corpus protocol](CORPORA.md)

## Streaming, coding and capacity

- At width 128, batch 16 and 24 layers, the streaming proposal reduced the counted live trace from 600,576 to 33,216 bytes. Both paths staged 1,573,264 bytes of candidate parameters. This test generated proposals without committing.
- The stationary centroid probe (three seeds) measured mean MSE 0.013486 for EMA and 0.001692 for the cumulative adaptive mean. Short synthetic cycle and delay cross-entropy remained higher than a smoothed unigram. In the extended run, cycle adaptive loss was 2.76175 versus 2.78527 unigram, while delay adaptive loss was 4.00344 versus 2.79507 unigram. The zero-tail, EMA and adaptive modes share their decoder dimensions.
- The full capacity case completed three synthetic commits and a verified checkpoint round trip at approximately 1.21 GiB peak process RSS. Its 103,861,300 learned parameters comprise 103,181,572 main parameters and 679,728 local decoder parameters. A separate Nano-like case reached 172,973,492 learned parameters, three commits and a checkpoint round trip at approximately 1.99 GiB. [Capacity configurations](../../configs/research)

## Paired CPU series

| Series | Reference IDs/s | Compiled IDs/s | Repeats |
|---|---:|---:|---:|
| Fused 13.39M | 172.26 | 187.61 | 2 |
| Fused 103.86M | 24.53 | 31.29 | 2 |
| Recurrent 13.39M | 183.67 | 187.92 | 2 |
| Recurrent 103.86M | 29.99 | 30.58 | 2 |
| AVX2 13.39M | 168.38 | 178.81 | 3 |
| AVX2 103.86M | 29.69 | 33.47 | 3 |

Each row uses batch 32, four threads, two warmup updates and twelve timed synthetic updates. Fused remains enabled on both sides of the Recurrent and AVX2 comparisons. Recurrent is disabled in the AVX2 comparison. Each reported speed is a median for that branch in its own series. The three-step capacity probe has a separate timing scope.

## Small reproduction commands

Install the SDK from this checkout. The standalone example times weight updates on synthetic data and accepts the native library environment variables. For the second command, set Fused CPU and AVX2 paths as described in the [native guide](NATIVE.md).

```text
python -B research/stage02_2_2/verify_streaming.py --depths 2 6 --width 64 --batch 4 --repeats 2 --out build/research/streaming-check.json
python -B research/stage02_4_avx2/benchmark.py --config configs/research/results_scale_full_best_config.json --width 320 --steps 3 --warmup 1 --repeats 2 --threads 1 --out build/research/avx2-check.json
```

Record versions, hardware, dtype, threads, raw measurement scope and resource peaks when comparing. [Research drivers](../../research/README.md)
