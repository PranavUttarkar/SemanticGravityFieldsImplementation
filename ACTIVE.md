# When should a memory learn from a correction?

**Research question**

Can the same feedback both repair one record immediately and teach a reliable rule for handling future records?

**In plain language**

If a librarian only checks books that look misfiled, what will they learn about the rest of the library?

## A falsifiable version of the architectural hypothesis

The supplied argument about language as an interface motivates a modular test. We let a small numerical system organize records, predict the value of checking a label and revise its state without calling a language model. It works before any questions arrive. A retriever can then use the revised records. No natural-language reasoning trace is produced. This is a limited partially observed control problem. It does not test the future of Transformers or demonstrate general intelligence.

| Idea | What is implemented | What remains open |
|---|---|---|
| Continuous internal state | One posterior probability over source reliability and a two-by-two table of cue likelihoods | Learning the latent variables and transitions from interaction |
| Adaptive inference | Compare the predicted cost of accepting the current state with both possible outcomes of one audit | Multi-step planning and measured cost of external verification |
| Fast and slow plasticity | Update the current batch belief immediately. Optionally consolidate the observation into the likelihood model | A robust rule for deciding which experiences transfer |
| Intervention | Ask whether one title belongs to its record, observe a bit and change filing decisions | Changing the source itself, delayed feedback and noisy auditors |
| Modular computation | Separate simulator, controller, retrieval index and language reader | An end-to-end generation test with online changes |

The audit is an observation action. It changes what the system knows and which titles it retains. It does not influence future source transitions. The transition model is supplied. This is much simpler than a learned world model.

## Protocol

The [simulator](active_memory.py) processes 31,054 records from the [second corpus](ORGANIZATION.md) in 971 batches of up to 32. The hidden source switches states with probability 0.12 per batch. In each state it selects records for cyclic title permutation with probability 0.12 or 0.88. Some selected records keep their original titles. The agent sees only incoming records and titles. It can check at most one title per batch. The simulated auditor returns whether the pairing is original. It never provides the right title, a question, a support annotation or an answer.

A binary cue indicates whether a title word of at least four characters appears in the body. The filter assumes 0.1 switch probability, validity probabilities of 0.1 and 0.9 and initial cue agreement probabilities of 0.1 for incorrect titles and 0.7 for correct ones. The posterior carries information across batches. The controller considers each cue class, forecasts both possible audit outcomes, and estimates the decrease in expected wrong keep/discard decisions. It can stop without paying for a check. Costs are measured in expected decision errors, not seconds or FLOPs.

The local baseline keeps a title when its cue matches. Rejected titles fall back to the opening phrase. **Decision accuracy** measures whether the system kept originally aligned titles and rejected displaced ones. **Alignment** measures whether the resulting label actually equals the original. **Support retrieval** measures whether all annotated record IDs appear in the top three. A system can reject a false title correctly and still fail to reconstruct the original one.

## Results

An initial [five-trace price sweep](results/active_sweep.jsonl) exposed a failure. At cost 0.5 the active policy averaged 0.6 audits and 88.20% decision accuracy. At 0.1 it averaged 948.6 audits and 90.69%. Random placement with the same total budget reached 96.84%. The threshold is sensitive to the selected cost and to the misspecified cue prior. The fixed-budget controls below remove variation in the number of audits.

| Inspections per 31,054 records | Random checks | Targeted checks | Mixed checks, learn from all | Mixed checks, consolidate random only | Local rule with random checks |
|---|---:|---:|---:|---:|---:|
| 128 | 92.70% | 88.63% | 89.80% | 90.86% | 97.25% |
| 512 | 96.43% | 89.53% | 90.73% | 95.52% | 97.29% |
| 960 | 96.42% | 90.77% | 92.69% | 96.76% | 97.34% |

The [fixed-budget experiment](results/consolidation.jsonl) used five new drift seeds on the same bodies. Each policy had the same scheduled batches. Mixed checks use half the slots for random inspection and half for targeted inspection. Both update the immediate belief. Only the split policy prevents targeted checks from modifying the longer-lived table.

The [replay](results/consolidation_replay.jsonl) held both the inspected records and their one-bit outcomes fixed. At 512 checks, splitting updates improved accuracy by 4.79 percentage points over pooling, positive on five of five traces. The local rule on the same tape reached **97.41%**. At 128 checks one of the five split-policy differences was negative. These are simulations on one collection. Correlated records are not independent replications.

The [lower-cost trial](results/active_low.jsonl) tested downstream support for one new trace. Out of 120 multi-hop questions the local rule recovered 83, random checks 84, active checks 82 and unconditional trust 61. On the [initial high-cost trace](results/active_memory.jsonl) the counts were 88, 82, 82 and 64. No robust end-to-end gain from active inspection is established. On the lower-cost traces, active decision accuracy averaged 90.76% while exact label alignment was only 57.88%.

**What changed our view.** A surprising observation can be useful for fixing its own record while giving a biased estimate of the rest of the collection. The replay isolates the update choice in this model. It does not establish selection bias as the only explanation. An inaccurate likelihood model, unusually informative lexical cues and synthetic drift all favor simple baselines. The practical reader retains the optional local check. The adaptive controller is a research module.

## Research connections and next tests

- [Complementary learning systems](https://pubmed.ncbi.nlm.nih.gov/7624455/) motivate separating rapid correction from longer-term learning. [Test-time training](https://arxiv.org/abs/2407.04620) and [Titans](https://arxiv.org/abs/2501.00663) explore related ideas in learned sequence memory. The controller here uses a tiny Bayesian filter.
- [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) and [DreamerV3](https://arxiv.org/abs/2301.04104) motivate spending computation on decisions that could change. The next test should learn transition probabilities and compare one-step value of information against longer rollouts with equal inspection budgets.
- [Coconut](https://arxiv.org/abs/2412.06769) investigates reasoning without verbalizing each intermediate step. The present controller avoids language generation during maintenance. That alone provides no evidence that continuous reasoning is superior.
- [Statistical bias in active learning](https://arxiv.org/abs/2101.11665) makes selection effects a concrete competing explanation. Compare random-only consolidation against propensity-aware updates with randomized exploration and a correctly specified prior. The sampling-bias mechanism itself is established prior work.

A stronger benchmark would collect independently timestamped corrections and separate who supplied a claim, when it applied and when it became known. Hide the future, alternate reliable and unreliable sources, and allow actions such as verifying provenance or requesting a second source. Measure future answer quality per verification, per byte and per second on unseen organizations. The approach earns a more ambitious claim only if improved decisions transfer to future questions and beat the local rule, random inspection, passive verification and modern learned memory.

## Reproduce

Build the [catalog pilot](ORGANIZATION.md#run-or-submit-another-retriever) first. These commands read the archived rows. To generate fresh runs, use an empty results destination for the corresponding file and append `--run`.

~~~sh
python active_memory.py runs/catalog_v1
python active_memory.py runs/catalog_v1 --low
python active_memory.py runs/catalog_v1 --sweep
python consolidation.py runs/catalog_v1
python consolidation.py runs/catalog_v1 --replay
~~~
