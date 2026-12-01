# VECTRA Research technical report

**Author:** Gudex

**Project:** Gudex Labs — Independent Research Project

**Contact:** `help@gudex.ru` · [Project website](https://labs.gudex.ru) · [Русский](../ru/RESEARCH_REPORT.md)

VECTRA Research is a research direction of Gudex Labs. Gudex is the pseudonym of an individual developer from the Republic of Belarus. Gudex Labs has no separate legal status or institutional affiliation.

## 1. Abstract

VECTRA is an experimental recurrent architecture that investigates whether a sequence model can learn using local supervised updates without global backpropagation through layers or time. Groups predict compact target codes. A dense output head learns next-byte prediction, with optional associative runtime memory and adjustable computation. A preserved Nano run over one million UTF-8 target bytes reached validation loss 1.587045 nats per byte against 1.750078 for a smoothed bigram on the same positions. Short synthetic experiments establish numerical behavior, trace-storage effects and resource measurements for selected configurations. The resulting evidence concerns one byte-prediction protocol and several engineering controls. [Benchmark records](BENCHMARKS.md)

## 2. Introduction

The project studies two separate questions: whether locally computed signals can train a causal predictor and how much working storage such an implementation requires. VECTRA combines state carried by the caller, groupwise recurrence and explicit weight proposals. Keeping proposal generation separate from commit makes it possible to measure the storage and behavior of each path and to compare implementations under the same update rule.

## 3. Motivation

With full backpropagation through time, gradients depend on states at earlier time indices. The investigated design instead uses one transition at a time and limits supervised credit to a group, the first block's input weights for embedding credit, or the output head. This removes the need for a training trace extending across earlier tokens in this implementation. It leaves open how much predictive power is lost when future errors do not directly update past transitions. This is a question for a matched experiment with a temporal credit baseline.

## 4. Related Work

Elman demonstrated dynamic memory via recurrent links. LSTM and GRU introduced gates for recurrent state and gradient-based sequence learning. The original Transformer proposed attention as the main sequence operation. GPT-3 is an example of scaling autoregressive Transformer language modeling. RWKV uses a recurrence with a parallelizable training formulation, and Mamba uses input-dependent selective state-space updates. These papers motivate comparison axes such as state, training parallelism, context and quality. Their published task scores and throughput do not provide matched VECTRA baselines. [Elman][elman] · [LSTM][lstm] · [GRU][gru] · [Transformer][transformer] · [GPT-3][gpt] · [RWKV][rwkv] · [Mamba][mamba]

Feedback Alignment substitutes fixed random weights for transposed forward weights in error feedback. Direct Feedback Alignment sends the output error directly to hidden layers using fixed random projections. DRTP obtains learning signals from target labels via fixed random projections. Nøkland and Eidnes studied independently supervised local error signals. Forward-Forward assigns layer objectives to positive and negative forward passes. E-prop studies online recurrent credit in spiking networks using eligibility traces and learning signals. VECTRA's learned group decoder and one-step code error are specific to this implementation. The relationships here are comparisons of mechanisms, with no claim that local learning or recurrence is novel. [FA][fa] · [DFA][dfa] · [DRTP][drtp] · [Local error signals][local] · [Forward-Forward][ff] · [E-prop][eprop]

Fast-weight models have previously used matrices that change within a sequence to represent recent history. This is a relevant analogy for VECTRA's runtime associative matrix. The APMU protocol studied here uses a residual-driven write and an optional bounded bank of protected directions. [Fast weights][fast] · [APMU equations](MEMORY.md)

## 5. Architecture

A byte embedding drives a sequence of grouped recurrent blocks. The router scores context energy and novelty relative to the previous hidden state and may balance group use. A selected group concatenates its input-neighbour slices with its own hidden vector, applies a tanh transition, and contributes a residual update. The head projects the final representation to 260 byte and special-token logits under the default tokenizer. Masks preserve inactive rows and states. [Architecture](ARCHITECTURE.md) · [Mathematics](MATHEMATICS.md)

## 6. Local Learning

Code SGD transforms a local squared target-code prediction error using the learned decoder. The LCE family includes a damped solve, an interpolation with normalized magnitude, and a clipped line search in a linearized local objective. Binary codes are the default. Adaptive codes append statistics of observed causal features accumulated by target class. The output head uses explicit cross-entropy error. Candidate weights are validated and applied atomically. The available linear identities describe local directions. General convergence across layers or time remains unestablished. [Local learning equations](LOCAL_LEARNING.md)

## 7. Memory Mechanism

An optional runtime matrix reads a normalized key, then writes the error between its current read and the value from the same token's pre-memory features. The protection bank dampens writes along selected directions through a small linear solve against old anchors. The bank is updated after writing. In exact arithmetic under the stated parameter bounds, the immediate residual at the same key cannot increase for a single write. This property gives no retention guarantee across other writes. [Memory](MEMORY.md)

## 8. Adaptive Computation

Top-k routing limits group work. The optional residual criterion controls the number of within-block iterations per row. The topology can collect edge and candidate statistics and accept a separate validated rewire operation. These options are available for ablations. The million-byte Nano experiment used fixed topology and one iteration, and its checkpoint cannot establish a quality effect from additional iterations or rewiring. [Architecture](ARCHITECTURE.md) · [Topology rules](LOCAL_LEARNING.md#topology-and-commits)

## 9. Experimental Methodology

The evidence comes from several protocols. Historical cell experiments measure prediction errors for controlled regression. Synthetic classification compares local rules and baselines, with separate tuning and test seeds in the LCE 0.3 benchmark. Recurrent synthetic tests compare code variants on matched generated sequences, including dimension-matched controls. Runtime sweeps use synthetic IDs and record whether they time proposal only or a complete step. Capacity probes record process RSS and checkpoint round trips. [Protocols and archived reports](BENCHMARKS.md)

The literary run trained on works by Gogol, Goncharov and Turgenev and evaluated on Tolstoy's *Childhood*. Files were partitioned into 32 contiguous lanes with no transition across lane boundaries. Each lane's training prefix respected the total byte budget. Evaluation used 8,192 fixed held-out transitions, and the same positions were used for the two add-one baselines fitted to training transitions. Validation was inspected during training. There was no additional untouched literary test split in this protocol. Byte cross-entropy, its exponential and top-1 accuracy are the reported metrics. [Aggregate record](../../benchmarks/reference_results.json)

## 10. Results

The archived literary run completed 31,250 actual updates. Validation scores were 1.587045 loss, 4.889281 perplexity and 47.4487% byte accuracy. Bigram loss was 1.750078 and unigram loss 2.856071. Loading the final checkpoint and evaluating on the same data reproduced those digits. In synthetic experiments the adaptive centroid estimator improved stationary MSE over EMA. The extended cycle and delay tests and the LCE 0.3 comparisons show that the optional mechanisms have mixed quality results. Code SGD remains the default. [Exact metrics and controls](BENCHMARKS.md)

## 11. Computational Efficiency

At 24 layers, the counted logical trace shrank from 600,576 bytes to 33,216 bytes in the streaming proposal protocol. Both runs retained about 1.57 MB of candidate arrays. In a distinct short capacity probe, a configuration with 103,861,300 learned parameters including decoders completed three updates and restored its checkpoint at approximately 1.21 GiB peak RSS. In the paired 103.86M AVX2 run, throughput was 29.69 vs 33.47 synthetic IDs/s with the fused path enabled in both branches. These observations concern different system boundaries and must be interpreted within their own protocols. [Resource and performance records](BENCHMARKS.md)

## 12. Limitations

Training and validation demonstrate byte prediction on one literary split. Coherent generation, dialogue, robust distant dependencies and task transfer remain unverified. There is no matched Transformer, GPT, GRU, RWKV or Mamba language baseline. Peak memory and throughput depend on device, precision, BLAS, configuration and measurement scope. Torch eager CUDA was verified on a GTX 1050 Ti using cu118, while the separate Fused CUDA extension still needs a compatible Toolkit and runtime test. [Detailed limitations](LIMITATIONS.md)

## 13. Future Research

Evaluate an untouched test corpus and compare GRU, a small Transformer and VECTRA under a shared byte-based protocol and separately reported compute budgets. Measure multiple seeds and confidence intervals. Run dimension-matched ablations on codes, protected memory, routing and the local rules. Vary the delay and interference between memory writes. Compare temporal credit alternatives and repeat native measurements under controlled hardware conditions. [Roadmap](ROADMAP.md)

## 14. Conclusion

The SDK supports reproducible one-step local training and checkpoint restoration in the tested profiles. On the preserved literary split Nano beat two frequency baselines in held-out cross-entropy. This is an initial result for small-scale byte prediction. The comparative quality, state retention and cost of the architectural choices remain empirical research questions.

## 15. References

1. Elman, J. L. (1990). [Finding Structure in Time][elman]. *Cognitive Science*.
2. Hochreiter, S., and Schmidhuber, J. (1997). [Long Short-Term Memory][lstm]. *Neural Computation*.
3. Cho, K., et al. (2014). [Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation][gru]. *EMNLP*.
4. Vaswani, A., et al. (2017). [Attention Is All You Need][transformer]. *NeurIPS*.
5. Brown, T. B., et al. (2020). [Language Models are Few-Shot Learners][gpt]. *NeurIPS*.
6. Peng, B., et al. (2023). [RWKV: Reinventing RNNs for the Transformer Era][rwkv].
7. Gu, A., and Dao, T. (2023). [Mamba: Linear-Time Sequence Modeling with Selective State Spaces][mamba]. Preprint.
8. Lillicrap, T. P., et al. (2016). [Random synaptic feedback weights support error backpropagation for deep learning][fa]. *Nature Communications*.
9. Nøkland, A. (2016). [Direct Feedback Alignment Provides Learning in Deep Neural Networks][dfa]. *NeurIPS*.
10. Frenkel, C., Lefebvre, M., and Bol, D. (2021). [Learning Without Feedback: Fixed Random Learning Signals Allow for Feedforward Training of Deep Neural Networks][drtp]. *Frontiers in Neuroscience*.
11. Nøkland, A., and Eidnes, L. H. (2019). [Training Neural Networks with Local Error Signals][local]. *ICML*.
12. Hinton, G. (2022). [The Forward-Forward Algorithm: Some Preliminary Investigations][ff]. Preprint.
13. Bellec, G., et al. (2020). [A solution to the learning dilemma for recurrent networks of spiking neurons][eprop]. *Nature Communications*.
14. Ba, J., et al. (2016). [Using Fast Weights to Attend to the Recent Past][fast]. *NeurIPS*.

[elman]: https://doi.org/10.1207/s15516709cog1402_1
[lstm]: https://people.idsia.ch/~juergen/lstm1997-2024head.pdf
[gru]: https://aclanthology.org/D14-1179/
[transformer]: https://arxiv.org/abs/1706.03762
[gpt]: https://arxiv.org/abs/2005.14165
[rwkv]: https://arxiv.org/abs/2305.13048
[mamba]: https://arxiv.org/abs/2312.00752
[fa]: https://doi.org/10.1038/ncomms13276
[dfa]: https://arxiv.org/abs/1609.01596
[drtp]: https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2021.629892/full
[local]: https://proceedings.mlr.press/v97/nokland19a.html
[ff]: https://arxiv.org/abs/2212.13345
[eprop]: https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848/
[fast]: https://arxiv.org/abs/1610.06258
