# Looped Transformers

## Public research, industry activity, rumors, and open questions

Research cutoff: 22 December 2026. Prepared from publicly accessible research papers, official model releases, code and model documentation, and attributable public discussion.

## 1. Executive assessment

Looped transformers reuse a learned transformation several times inside a forward computation. This separates the number of distinct weights a model stores from the amount of computation it performs. A smaller set of weights can therefore support a deeper computation, and some architectures let a single checkpoint use different depths at inference. The central opportunity is better use of a parameter or memory budget. The central uncertainty is whether repeated computation is the best use of the available training and inference compute. [F02, M01, M07, M12]

The public field now includes much more than a few small experimental language models. It spans foundational work on adaptive computation, open recurrent-depth models, sparse mixture-of-experts architectures, conversions of pretrained models, specialized puzzle solvers, and applications in image generation, audio, and reinforcement learning. Late-2026 disclosures include production-oriented models and experiments at hundreds of billions of total parameters. These developments make recurrence a serious architectural choice, while leaving its optimal design unsettled. [M18, M20, M21, X05, X06, X08]

Five conclusions organize this report.

1. **Parameter efficiency has stronger general support than universal compute efficiency.** Sharing weights reduces the amount of distinct model state for a given executed depth. Whether it improves quality per training FLOP depends on architecture and training. Dense iso-depth experiments and sparse MoE scaling experiments reach different conclusions under different interventions. [M07, M08, M12]
2. **Additional loops can be useful without being separate reasoning steps.** Repeated passes can compose operations, refine a prediction, reorganize information, or prepare context for future tokens. The evidence does not support a universal one-loop/one-thought interpretation. [X01, M24, F18]
3. **Training and serving must be designed together.** Stability, the distribution of training depths, intermediate supervision, stopping rules, cache layout, and batching all influence whether added computation pays for itself. An architecture that works in a research implementation may behave differently in a serving engine. [M05, M14, M15, M22]
4. **Many practical systems combine recurrence with explicit reasoning, tools, and sparse experts.** The public record supports a growing design space, rather than a clean replacement of chain of thought by hidden computation. [M03, M16, M18, M20]
5. **Rumors about closed frontier models remain unevenly supported.** Officially disclosed looping in one company's model is not evidence about another company's undisclosed architecture. Public announcements of planned training runs also have a different status from released weights and documented experiments. [R01, R04, R06, R08]

The most promising near-term direction, in this report's assessment, is selective recurrence integrated with sparse capacity, a useful shallow execution path, and serving software that exploits early predictions and repeated structure. Stronger claims - indefinite improvement from extra loops, an automatic replacement for textual reasoning, or a universal scaling-law advantage - remain unsupported.

## 2. Scope, method, and evidence standards

### What was surveyed

The search covered the terms looped transformer, recurrent depth, depth recurrence, recursive transformer, universal transformer, weight tying, adaptive computation, latent reasoning, fixed-point reasoning, and related names. Discovery used two web-search systems, scholarly indexes, author-maintained survey repositories, official laboratory pages, public model cards, and code repositories. References from foundational papers and recent papers supplied further leads. Community collections were useful for finding papers, but their descriptions were checked against original sources before carrying technical claims into this report. [S01, S02, S03]

This is a broad, source-led survey through the stated cutoff, not a claim to have read every paper, social post, repository commit, or inaccessible document on the subject. The literature changes quickly, terminology overlaps, and public information is incomplete. The source register distinguishes original research, official disclosures, public statements, and discovery catalogs. It also records the level of reading: targeted full-text checking, abstract-level screening, or review of an official artifact. Abstract-screened sources support only the bounded descriptions attributed to them.

For central quantitative claims, the review checked the experiment's comparison regime: model size, effective depth, training data, total or per-token compute, inference setup, and the metric actually measured. Where accessible, methodological sections and limitations were read alongside headline results. This survey did not rerun model training or reproduce benchmark suites. Unless explicitly stated otherwise, performance figures are the original authors' or vendors' reported results.

### How to interpret evidence labels

| Label | What it establishes | What it leaves open |
| --- | --- | --- |
| Public artifact or official disclosure | A documented architecture, checkpoint, codebase, or product description exists | Independent confirmation of every performance or deployment claim |
| Controlled research result | The reported intervention was evaluated against specified controls | Transfer to other training recipes, scales, domains, or hardware |
| Early preprint | A publicly inspectable research claim and method | Peer review, replication, and robustness beyond the reported experiments |
| Public announcement | A named person or organization stated an intention or result | Delivery, implementation details, and independent verification |
| Attributed speculation | An identifiable source publicly advanced a hypothesis | Whether the underlying architectural claim is true |
| Report synthesis or hypothesis | An interpretation or proposal developed from the surveyed evidence | Experimental validation of that proposal |

Peer review improves the opportunity for scrutiny but does not make a result universally applicable. Open weights improve inspectability but do not supply a matched baseline. Vendor documentation can establish an architectural disclosure while its benchmark comparisons still need careful qualification. These are separate dimensions of evidence quality.

Dates refer to source publication or submission dates, with revisions identified in the register where available. A particularly fresh item, NVIDIA's Dory2.0 release, is dated 22 December 2026, the same day as the survey cutoff; its results should be read as newly published vendor evidence. [M17]

## 3. What a looped transformer is

### Reusing computation along depth

A conventional transformer sends representations through a sequence of separately parameterized layers. A recurrent-depth model repeatedly applies a shared layer or block to an evolving representation. A useful generic description is:

e = Prelude(x)

h[0] = Initialize(e)

h[r+1] = SharedBlock(h[r], e, r, budget)

prediction = Head(Coda(h[R]))

The saved input e, the recurrence index r, and the requested budget are optional inputs. Some models loop the entire stack, while others retain distinct input and output layers. The state may start from the input representation, a learned state, or noise. Some designs add gates or adapters that make different visits behave differently. The equations describe a family of architectures, rather than one standard implementation. [F02, M13, M15]

For a prelude of a layers, a shared core of b layers, and a coda of c layers, the nominal executed depth is a + Rb + c. The distinct main layers number a + b + c. As a hypothetical example, a 4-layer prelude, 8-layer core, and 4-layer coda store 16 main layers but execute 40 layer applications at four loops. This accounting is illustrative: embeddings, output heads, loop-specific parameters, experts, and different layer types complicate real parameter and compute totals.

The attraction is easy to see. If the task needs several related transformations, one reusable transformation can be cheaper to store than a separate transformation for every stage. Yet the model must still execute each stage. Reusing a matrix does not remove its arithmetic or guarantee that it remains in a fast hardware cache.

### The main design choices

| Design choice | Common alternatives | Why it matters |
| --- | --- | --- |
| What repeats | Entire stack, middle block, individual layers, multiple nested modules | Determines where specialization remains and how information crosses loop boundaries |
| What is shared | All weights, only experts, shared base plus adapters | Trades compression against pass-specific capacity |
| What state survives | One residual stream, several latent states, a latent workspace, cached context | Determines working memory and possible iterative computations |
| How input is preserved | Initial input only, additive injection, concatenation, gated or orthogonal injection | Helps retain the original problem while states evolve |
| How depth is selected | Fixed count, request-level budget, token-level router, learned or heuristic stopping | Connects accuracy to latency and scheduling |
| How depth is trained | One count, sampled counts, curriculum, intermediate losses, trajectory objectives | Shapes which intermediate states are useful and whether extra depth generalizes |

These axes interact. More flexible stopping is of limited value if shallow states were never trained to make useful predictions. Strong parameter sharing can restrict expressivity, while loop-specific adapters restore some specialization. Changing cache semantics can change the computation the model has learned to perform. The architecture should therefore be described with its training and inference policy, not only its stored parameter count. [F12, F16, M05, M14, M22]

### Nearby concepts that should be kept distinct

| Concept | Where the extra computation or memory occurs | Relationship to depth recurrence |
| --- | --- | --- |
| Explicit chain of thought | Additional generated text positions | Can complement looping; provides an expanding externalized workspace |
| Coconut-style continuous thought | Successive latent input positions | Reuses a model across latent steps, but does not necessarily repeat an internal block at the same positions |
| Pause tokens | Additional positions before the answer | Provides extra computation without requiring meaningful intermediate words |
| Transformer-XL-style recurrence | Information carried across sequence segments | Extends context; recurrence is along a different axis |
| Deep equilibrium models | A solver seeks an equilibrium of a shared transformation | Related weight tying, with different forward and gradient computation |
| Diffusion | Repeated denoising of a sequence or image | Can contain its own internal depth loops, creating two iteration axes |
| An agent retrying a prompt | External calls with prompts, tools, and feedback | A system-level loop; it does not by itself imply shared internal depth |

The distinctions are operational. A text reasoning trace can store earlier decisions in separate positions; a compact recurrent state can overwrite them. A diffusion denoising step has a different objective from an autoregressive next-token step. A model may combine several of these mechanisms. [A01, A04, F05, F04, X10]

### Parameters, compute, and memory

There are at least four quantities behind the phrase "small model": stored parameters; active expert parameters on one pass; repeated parameter applications across all passes; and total memory during serving. A sparse model can have a large pool of stored experts, use a few per pass, and use different experts on later passes. Reporting only the first or second quantity can conceal a large difference in actual work. [M08, M18, M19]

Similarly, the KV cache contains activations derived from a particular state, not merely copies of weights. If each loop produces different keys and values, a straightforward implementation needs distinct cache entries for each loop. Sharing weights does not automatically make those entries interchangeable. Cache compression or sharing requires an explicit design and an accuracy check. [M05, M14, M27]

## 4. How the field developed

### Adaptive computation and shared layers

Alex Graves's Adaptive Computation Time introduced learned allocation of internal steps in recurrent networks. Its original synthetic-task gains were stronger than its language-modeling gains, an early reminder that adaptive computation and language modeling are different evaluation targets. Universal Transformers subsequently brought shared self-attention updates and optional per-position stopping into the transformer family. [F01, F02]

ALBERT made cross-layer sharing prominent in pretrained language representations, alongside embedding factorization. It is a precedent for saving parameters, but its fixed execution pattern did not establish arbitrary inference-depth scaling. Deep equilibrium models pursued another branch: solve for an equilibrium and differentiate implicitly instead of retaining every state of a finite unroll. PonderNet later developed a probabilistic learned stopping distribution with an explicit computation prior. [F03, F04, F06]

### Algorithms, sparse capacity, and language modeling

Work on programmable looped transformers demonstrated that carefully constructed weights can execute iterative algorithms. Experiments on in-context data fitting then found that shared-depth models could learn useful iterative behavior with substantially fewer parameters. Related theory established learnability results in restricted linear-regression settings. These results support the architectural motivation while preserving an essential distinction between what a model can represent and what ordinary training will discover. [F07, F09, F10, F15]

Sparse Universal Transformer and MoEUT addressed a recurring problem: aggressive sharing reduces the amount of unique knowledge a network can store. Experts supply additional capacity without activating every parameter at every step. Relaxed Recursive Transformers explored another compromise, starting from pretrained models and adding pass-specific low-rank adaptations to a shared core. [F08, F11, F12]

By 2025, work on length generalization and latent thoughts connected these ideas more directly to reasoning. Saunshi and colleagues found task-dependent advantages in language-model pretraining, while Huginn provided a large, open recurrent-depth experiment. Ouro later made a multi-trillion-token training pipeline and reasoning-tuned variants public. The important change was an expanding empirical base beyond small synthetic demonstrations. [F13, F14, M01, M03]

### The 2026 shift

The research agenda broadened in three directions. First, controlled scaling work asked whether loops remain attractive after matching compute and capacity. Second, researchers treated recurrent stability, cache compatibility, and scheduling as central design questions. Third, publicly disclosed models brought the approach into agentic coding, multimodal, and deployment-oriented settings. [M07, M12, M14, M18, M20]

This progression should not be read as a single linear march toward more loops. Several current approaches favor only two or three passes, whereas others deliberately study many repeated updates. The loop count is part of the learned algorithm and systems design. More repetitions are an option to evaluate, not a monotonically improving capability dial. [M09, M10, M15]

## 5. Who is doing what

### Research models and architectural programs

| Project or team | Public approach | Contribution and limits |
| --- | --- | --- |
| Huginn, Geiping and collaborators at ELLIS/Max Planck/Tubingen, Maryland, and LLNL | 3.5B parameters, 800B training tokens; prelude, shared core, coda; sampled depths | A useful open platform for many-pass latent computation. The original study is a proof of concept with acknowledged baseline and data limitations. [M01, M02] |
| Ouro, ByteDance Seed, UCSC, and collaborators | 1.4B and 2.6B models; full-stack looping; learned depth allocation; 7.7T-token pipeline | Provides base and Thinking variants. Comparisons with larger models demonstrate selected parameter-efficiency results, rather than equal-compute superiority. [M03] |
| Mixture-of-Recursions, Bae and collaborators | Token-level routing through a shared stack, with alternative KV-sharing strategies | Makes depth allocation a joint model and serving problem; throughput depends on batching and memory conditions. [M05] |
| Parcae, UC San Diego and Together AI collaborators | Dynamical-system formulation and constrained input injection | Studies stable training and saturating inference-depth gains; fixed-parameter comparisons should not be confused with fixed-compute comparisons. [M06] |
| Sparse-loop scaling researchers | Dense versus sparse comparisons, early exits, and expert-route diversity | Tests how sparse capacity can recover useful specialization across repeated passes. [M08] |
| Institute of Foundation Models and collaborators | Controlled topology, injection, state, depth-prior, and cache experiments | Shows that a prelude/core/coda design and the way recurrence is trained materially affect the result. [M13, M14] |

### More recent model releases and large-scale experiments

| Project | Documented design or scale | Evidence status and practical significance |
| --- | --- | --- |
| LoopCoder-v2 | 7B dense coding family, 18T pretraining tokens, parallel-loop design | Two loops outperform the unlooped variant in reported comparisons; three or more regress in this particular architecture. [M09] |
| Loopie | MoE models at 20B total/2B active and 6B/0.6B; repeated individual layers | A different topology from block-level recurrence, with public implementations and compute-oriented ablations. [M10] |
| Nanbeige4.2-3B | 3B nonembedding parameters, 28T pretraining tokens, extensive agentic post-training | Illustrates that a small stored model may embody a very large training investment. Architecture alone cannot explain its benchmark gains. [M11] |
| NVIDIA Dory1.0 and Dory2.0 | 4B models with variable request-level loops; Dory2 combines attention with Gated DeltaProduct layers | Public weights and documented cache techniques; Dory2's same-day release is very fresh vendor evidence. [M16, M17] |
| Thinking Machines Inkling 2 Mini | 26.4B total/3.4B active MoE; middle 12 of 24 layers run three times | Official release with a fixed three-pass production model and a separate variable-loop research checkpoint. [M18, M19] |
| Z.ai GLM-5.4 | Officially described retrofit at 750B scale; 28 layers repeated twice | Public architecture and API documentation. "2T-3T-class" is a vendor comparison, not its parameter count. [M20] |
| Xiaomi/SJTU MiMiMo | 700B MoE study; a 22-layer block revisited; best variant shares experts while separating other components | A recent controlled retrofit and regularization study. Its unlooped baseline uses less compute, while the upcycled comparison has comparable executed depth. [M21] |

The pattern across these projects is more informative than a leaderboard. Some teams seek compression of an existing model, some seek adaptable inference budgets, and some seek better training efficiency. Some preserve separate input/output stages; others loop entire stacks or individual layers. A result favoring one layout under one recipe does not settle the layout choice for all scales.

The mixture-of-experts connection deserves particular attention. Experts create a way to preserve a large store of information while repeatedly applying a smaller active computation. A later pass can route to different experts, so weight sharing need not force identical functional behavior. However, the routing policy, expert communication, and total stored model still affect hardware cost. The right comparison includes the expert pool and repeated activations, rather than equating an active-parameter number with total model size. [M08, M10, M12]

### Public implementation is part of the evidence

Huginn supplies a checkpoint and training/inference recipe. Ouro supplies checkpoints and documentation, but its project page describes serving behavior that always executes four loops in the documented vLLM path. The variable-loop Inkling model is explicitly a research release with a different later training history from Mini. These details matter when choosing a model for an experiment: a configurable loop argument, a learned stopping policy, and a production engine that actually saves work are three different capabilities. [M02, M04, M19]

A useful implementation audit therefore asks which weights are genuinely shared, which states are cached, whether padded or halted examples continue consuming kernels, and whether the reported latency includes prompt processing and verification. This is a proposed evaluation discipline, rather than an assertion that every public project has the same implementation weakness.

## 6. What the quantitative evidence actually shows

The following comparisons answer different questions. They should be read as evidence about specific interventions, not as a common ranking of model quality. Scores from different task suites, prompting protocols, or training histories are not interchangeable.

| Study | Comparison or intervention | Reported result | Interpretation boundary |
| --- | --- | --- | --- |
| Saunshi et al., 2025 | 250B Pile tokens; 12 shared layers applied twice versus 24 distinct layers | Math-task mean 34.3 versus 29.3; perplexity 7.90 versus 7.40; closed-book QA 9.3 versus 11.2 | Matched effective depth/FLOPs reveals a task-dependent bias, with a memorization/language-loss tradeoff. [F14] |
| Iso-depth scaling, 2026 | Dense pretraining sweep; fitted recurrence-equivalent capacity | A 410M looped example matches about 580M nonlooped quality at about a 1B model's training cost | Useful parameter reuse, but poorer training-compute efficiency for this recipe and loss metric. [M07] |
| SMELT, 2026 | Sparse models with closely matched per-token FLOPs, stored nonembedding parameters, and KV cache | Fitted compute-optimal frontier reports 6.8-18.0% training-FLOP savings, up to 54B parameters | A stronger architectural-efficiency comparison; still a fitted result within a particular design and data regime. [M12] |
| LoopCoder-v2, 2026 | Separately trained coding variants with matched instruction tuning | Two-loop SWE-bench Verified 64.4 versus 43.0 for the unlooped variant; more loops regress | Supports its two-loop configuration; does not demonstrate monotonic scaling of one fixed checkpoint. [M09] |
| MiMiMo, December 2026 | Equal SFT tokens; compare partial tying, unlooped baseline, and depth upcycling | Expert-tied variant adds 0.74% parameters versus 38% for upcycling and matches it on three agentic benchmarks | Loop/upcycle comparison is the cleaner memory-capacity test; vanilla has lower executed compute. [M21] |
| Dory2, 22 December 2026 | One checkpoint, one versus four inference loops | AIME25 74.8 to 94.6; SWE-bench Verified 47.1 to 65.5 | Newly reported inference-budget tradeoff, rather than an equal-compute comparison. [M17] |

### Why apparently conflicting scaling results can both be informative

The dense iso-depth study asks how well shared visits substitute for unique blocks in a controlled dense architecture. Its fitted recurrence exponent of 0.46 is local to its baseline, range, and training recipe. It is not a universal conversion between loops and intelligence. The paper also finds that architectural and gradient choices change that fit. [M07]

SMELT changes the sparse compute allocation as well as using recurrence. Its budgets are closely, rather than perfectly, matched; the sparse fitting cells differ by up to 3.9% in per-token FLOPs, 1.0% in parameters, and 3.6% in KV cache. The analysis uses measured compute. This is useful evidence for a designed sparse recipe, but it should not be restated as a theorem that simply tying an arbitrary block saves the same percentage. [M12]

The synthesis is that "Does looping work?" is too coarse a question. More precise questions are: Does it improve quality at fixed stored size? Does it improve quality at fixed total training compute? Does it improve the accuracy of a fixed checkpoint when more inference compute is permitted? Does it improve completed tasks per unit cost? An experiment can answer one positively and another negatively without inconsistency.

### Three common comparison errors

First, a smaller looped model beating a larger baseline may be benefiting from more data, better post-training, extra serial depth, or a different tokenizer. That comparison can still be useful for deployment, but it does not isolate recurrence's causal contribution. Nanbeige's large training-token budget illustrates why resident size alone is incomplete. [M11]

Second, the number of generated tokens is only part of inference cost. If each token becomes more expensive, a shorter response can cost more overall. Dory2's authors report that two loops lower estimated cost per solved task on 10 of 13 benchmarks, whereas four loops do so on six. The setting with the highest accuracy therefore need not be the cheapest. [M17]

Third, comparisons with an upcycled model answer a different question from comparisons with an unchanged baseline. Upcycling gives repeated layers their own parameters, spending extra memory to allow specialization. Partial sharing can match that quality while storing less. It does not follow that the same model also uses less arithmetic than the original unlooped network. [M21]

## 7. Training a useful recurrent computation

### Stability is a design constraint

Reusing a transformation couples its behavior across depth. An update that is mildly excessive on one visit can accumulate over many visits; an overly contractive update can erase distinctions the task still needs. The training problem is to preserve useful information while making repeated updates productive.

Parcae constrains its injection dynamics to reduce instability. Loop-muP analyzes how correlated updates from repeated shared weights differ from the increments of independent layers, motivating loop-aware residual scaling. STARS regularizes recurrent dynamics to reduce the familiar pattern in which accuracy peaks and then collapses as loops are added. Fixed-Point Reasoners combine architectural changes with a convergence-based stopping mechanism on puzzle and state-tracking tasks. Each is a concrete attempt to make deep repetition trainable; none establishes that convergence alone implies a correct answer. [M06, X02, M23, X03]

A practical distinction follows. Numerical stability means the trajectory behaves sensibly. Computational usefulness means the trajectory carries out transformations that improve the objective. Correctness means the final prediction satisfies the task. These can come apart: a perfectly stable process can confidently settle on the wrong result, and a drifting representation can still support a stable next-token prediction.

### The training distribution over depths

A model trained at one depth can learn to depend on reaching that exact stage. A model trained across depths has an incentive to make more intermediate states useful, but distributing supervision too broadly can weaken performance at the deployment depth. The right distribution is therefore a learned behavior and resource-allocation choice.

Huginn sampled recurrence counts and backpropagated through only the final eight iterations, allowing long forward trajectories without retaining the entire gradient history. NVIDIA's Elastic Latent Recurrence instead emphasizes mixed loop counts within updates, gated state changes, and information about loop index and budget to preserve a competitive one-loop path. The IFM fixed-point study connects the depth prior to whether terminal KV sharing works. [M01, M15, M14]

Full backpropagation teaches earlier recurrent states through their downstream consequences but consumes memory. Truncation lowers that cost and changes which dependencies receive direct gradient credit. A fair training comparison should therefore report both the number of forward visits and the number of differentiated visits. Equal loop counts do not necessarily mean equal optimization or compute.

### What intermediate supervision should ask for

There are two different ambitions for an intermediate state. In iterative refinement, it may already represent a provisional answer that should improve. In a multi-stage algorithm, it may represent a necessary intermediate object that is not yet an answer. Asking every state to predict the final target can encourage useful refinement while making some sequential algorithms harder to express naturally.

This is a design hypothesis, not a universal objection to deep supervision. LOTUS deliberately aligns latent positions with gold reasoning tokens, giving a different kind of intermediate target. RLTT explores learning signals distributed over internal trajectories in looped language models. These illustrate that the objective can teach the internal computation rather than merely reward its final output. Their demonstrated scope remains particular models and tasks. [A05, A07]

Another option is to train different stages for different roles: information retrieval, proposal generation, checking, and answer formation. Reusing a shared operator does not prevent specialization if the state, pass index, expert route, or adapter tells it what stage it is in. Whether this beats an ordinary untied model is an empirical question; the extra design should earn its complexity through controlled comparisons.

### Retrofitting and inherited training

Converting a pretrained model is attractive because the original weights already contain useful linguistic and factual structure. Relaxed Recursive Transformers use shared blocks plus depth-specific LoRA to recover specialization. More recent large-scale retrofits also reuse extensive prior training. Any comparison should account for that inherited investment, rather than reporting only the smaller conversion dataset as the model's total training. [F12, M20, M21]

The engineering question is what information tying removes and how cheaply it can be restored. Sharing only expensive expert weights, preserving distinct attention components, retaining input/output stages, or introducing small adapters are different answers. These choices can be evaluated as a continuum between complete sharing and a fully untied network.

## 8. Inference, caching, and the economics of loops

### Serial depth and useful work

For a fixed response length, extra loops normally add per-token work. They can still improve end-to-end economics if they reduce failed attempts, shorten outputs, replace expensive external retries, or let a model fit into a smaller memory footprint. The goal should be the actual workload objective: accuracy at a latency bound, completed tasks per dollar, or throughput under a memory limit.

As an illustrative calculation, suppose a model's nonrepeated work costs C0 per token and its repeated core costs C1. Ignoring batching and attention-length effects, R loops cost about C0 + R*C1 per generated token. If the response contains T tokens, its generation work is approximately T*(C0 + R*C1). A halving of T does not guarantee a saving if the per-token term more than doubles. Prompt processing, tool execution, unsuccessful attempts, and hardware utilization must then be added to obtain a real service cost.

This arithmetic also explains why a looped model may look attractive on one metric and unattractive on another. A memory-constrained device can favor weight reuse even with higher latency. A large shared server may care more about throughput at saturation. An interactive coding agent may value fewer long failed trajectories more than raw tokens per second.

### Cache strategies

The main alternatives include keeping a cache for each recurrence, keeping only selected recurrences, sharing a first or terminal cache, or using hybrid local/global caches. Mixture-of-Recursions studies selective caching and a first-recursion sharing variant. Dory1 documents last-loop caching. The IFM work links terminal-cache sharing to the training prior. These are learned or engineered compatibility choices, rather than automatic consequences of shared weights. [M05, M16, M14]

Loop Behind makes the distinction especially concrete: the depth at which the current token is read out can differ from the depth used to construct context representations. Its author report finds benefits on some models and a failure on Ouro caused by incompatible early queries and later-loop keys. This is useful evidence that a plausible cache optimization must be evaluated for each architecture. [M27]

### Early exits, routing, and batching

Adaptive exits can save average work when easy inputs stop early. But a batch of inputs with different depths can waste device capacity if halted items remain in the same kernels. Continuous depth-wise batching tries to group active work across different requests and recurrence stages. MoR's reported throughput benefit uses specific memory-adjusted batching conditions, rather than demonstrating a universal improvement for a single interactive request. [M05]

Learned halting itself needs scrutiny. A recent study separates the trajectory that training produces from the readout that chooses when to stop. It finds that simple post-training confidence exits can compete with or outperform learned gates in the examined settings. This suggests testing the stopping policy independently instead of assuming the learned gate is optimal. [M22]

### Speculation and decoding

An early loop can provide a draft that a deeper execution verifies. When shallow and deep predictions agree often enough, several future tokens can be drafted and verified with less serial delay. LoopD combines shallow-loop diffusion drafting with a pipelined token-tree schedule. It reports up to 5.76x decoding speedup on Ouro-1.4B, using greedy decoding, batch size one, and one A100-SXM4-80GB; the reported outputs match its autoregressive baseline. Those conditions are essential to interpreting the number. [X04]

LoopCD uses a different opportunity: contrast earlier and later predictions to guide token selection. It changes decoding behavior rather than merely speeding up an identical output stream. Its reported 22.5-48.2% forward-FLOP reductions in selected reduced-depth settings should not be automatically translated into the same percentage of end-to-end latency. [M26]

Two historical examples reinforce the distinction. MoEUT's then-current implementation trained 1.5-2x slower than dense FlashAttention despite lower operation counts. Relaxed Recursive Transformers' prominent depth-batching speed estimate was a theoretical scheduling analysis. Algorithmic savings, kernel efficiency, and measured service speed need separate evidence. [F11, F12]

### A broader lesson about speed claims

LLoCoT reports about 36x faster time to the first answer token and 42x faster reasoning-phase computation, but only 9.2% higher end-to-end throughput in its coding setup. It also uses more analytical FLOPs and peak memory than its explicit-reasoning comparison. The result is a useful parallelism improvement, and a clear example of why the denominator in a speed claim matters. [A06]

For deployment decisions, this report recommends recording prompt length, generated length, precision, hardware, batch size or concurrency, cache policy, draft acceptance, peak memory, and whether timing includes prompt processing. These fields make a result transferable enough to assess, even when another team uses a different stack.

Prompt processing and generated-token decoding also need separate cache accounting. A reuse policy that preserves quality for generated tokens may be unsuitable for the prompt, so the effective saving can depend on the ratio of input to output length. [M03]

## 9. Are the loops actually reasoning?

### Several mechanisms can produce the same visible improvement

Consider a model answering a multi-hop question. One possibility is serial composition: each loop derives the next intermediate fact. Another is progressive refinement: an early loop already favors the final answer, and later loops make it more robust. A third is context preparation: a loop improves representations that later generated tokens will read. A fourth is a mixture, with different tokens and stages doing different work.

A higher final score does not identify which mechanism occurred. Nor does a visualization of smoothly changing hidden states. To distinguish mechanisms, a study needs interventions or tasks whose intermediate states are known: remove a particular loop, swap a state, alter a needed intermediate fact, vary the number of reasoning hops, or inspect how later tokens use cached information. This is a methodological recommendation, rather than a claim that one diagnostic alone can fully explain a large model.

The public evidence supports multiple behaviors. The permutation-traversal study Inside the Loop finds progressively represented intermediate nodes in its trained algorithmic setting. Blayney and colleagues find that many examined language models repeat familiar stages of inference and settle into layer-specific cyclic structure. These are different experimental settings and need not describe the same learned computation. [X01, M24]

The December study Do Loops Count as Reasoning Steps? examines eight checkpoints from five families. Later loops more often strengthen an existing top-token prediction than replace it, and can still prepare useful context after that prediction stabilizes. Its matched-FLOP CoT comparison uses Inkling-V on 128 GSM8K questions: longer textual reasoning usually gives the better tradeoff, while loops help under tight token limits. This is a bounded result, not a verdict on every latent-reasoning architecture. [F18]

### Length generalization is a demanding test

A model can solve a longer problem by reusing a learned step, but it can also exploit a shortcut that stops working outside the training distribution. Fan and colleagues' length-generalization experiments use tasks with known iterative structure, known training step counts, and full-output prediction. Those conditions make the result scientifically informative without establishing unrestricted extrapolation in ordinary pretrained language models. [F13]

Later mechanistic work finds that progress cues and state propagation can degrade beyond the training horizon, and that some successful extrapolation does not explicitly represent every intermediate step. Therefore, stronger tests should independently vary input length, true dependency depth, distraction, and the available recurrence budget. [F17]

Theoretical expressivity results are complementary. An explicitly programmed shared network can implement rich algorithms; a theorem about a linear regression model can establish a learnable iterative solution under its assumptions. A general-purpose language model introduces different optimization, data, numerical, and memory constraints. Moving from representability to reliable learned execution is itself a research problem. [F07, F10, F15, F16]

### The distinction that matters for progress

The useful question is what each extra visit contributes at the chosen budget. It may add a missing inference, repair an unstable answer, retrieve a relevant fact, or prepare context. Those contributions can all be valuable. Calling all of them a "thought" conceals differences that matter for training and evaluation.

Conversely, discovering that a loop often refines an existing answer does not make it pointless. A modest refinement can prevent an expensive downstream error. The comparison should measure its value against spending the same resources on extra tokens, a verifier, retrieval, more unique layers, or another attempt. This is the report's interpretation of the mechanism and cost evidence, not a claim that one alternative always wins.

## 10. Adjacent approaches and applications beyond text

### Continuous thought and latent workspaces

Coconut feeds a hidden state forward as the next input representation instead of converting it to a discrete word. Its curriculum replaces explicit reasoning steps with latent ones. It is relevant because it makes continuous computation useful, but its sequence of latent positions differs from cycling an internal block over fixed positions. Reports of search-like behavior in selected tasks should not be generalized to an unrestricted search algorithm. [A01]

Pause-token work creates extra workspace before answer generation, with training that teaches the model to use those positions. It reinforces the point that computation can be expanded without requiring every intermediate position to form readable prose. It does not imply that appending arbitrary punctuation to an untrained model has the same effect. [A04]

LOTUS combines a looped backbone with parallel supervision of latent positions against reasoning tokens. In its 3B mathematical-reasoning setting, it reports matching its explicit-CoT comparison with 2.5-6.9x lower thought-phase latency. Its fixed latent budgets and domain-specific evaluation limit the extrapolation. In its 1.7B coding experiments, LLoCoT similarly refines a compact workspace, but samples latent representations in parallel before autoregressive answer generation. [A05, A06]

LaDiR takes another route, using a variational latent representation of thought blocks and diffusion to refine them. This is evidence of research into iterative latent computation, including Apple and academic collaborators, rather than evidence that every latent method is a recurrent-depth causal language model or is deployed in a product. [A08]

### Small recursive puzzle solvers

HRM uses two recurrent components operating at different timescales. TRM simplifies the design to a small recursive network; its 7M attention variant reports 44.6% on ARC-AGI-1 and 7.8% on ARC-AGI-2 public evaluation, using two tries. These are interesting task-specific results. [A02, A03]

Their evaluation protocols matter: augmentation, puzzle-specific training structures, and voting contribute substantial work. The ARC setup uses evaluation-task demonstrations and test inputs while withholding test labels. The number of original examples is not the number of effective training presentations or inference evaluations. The papers do not demonstrate that these small supervised puzzle solvers replace a general-purpose language model across knowledge, language, tools, and open-ended interaction. Their strongest contribution is evidence that targeted iterative computation can be powerful in a narrow domain. [A02, A03]

### Other modalities and control

| Area | Public example | What the work explores |
| --- | --- | --- |
| Image generation | Looped Diffusion Transformer | Repeated shared blocks within each denoising step, combined with intermediate supervision and regulated attention. Experiments center on approximately 260M-parameter, 512-by-512 MiniT2I-based models. [X05] |
| Visual abstract reasoning | LoopViT | Shared visual processing with convolutions and attention, plus an entropy-based exit mechanism for ARC tasks. [X09] |
| Audio classification | LAST | Reprocesses the class token over already computed audio features, making later passes cheaper than rerunning all features. [X06] |
| Speech recognition | LARM | Depth conditioning and sparse CTC supervision turn recurrent encoder passes into an adjustable recognition-compute budget. [X07] |
| Reinforcement learning | Looped Actor | An actor repeatedly updates its internal state before selecting an action, allocating different depths to different environment states. [X08] |
| Diffusion language models | Don't Restart the Loop | Carries hidden information both between denoising steps and across internal loop states, studying the interaction of two recurrence axes. [X10] |

These applications suggest a broader principle: repeatedly updating a useful state can be valuable when outputs require constraint satisfaction or integration of already extracted features. However, the relevant state and objective differ by domain. Image refinement, action selection, acoustic recognition, and textual reasoning should be evaluated on their own terms.

In Looped-DiT, for example, the authors attribute success to both the repeated computation and the training/update modifications; naive looping is insufficient. Their evidence for visual reasoning is behavioral and representational, and they explicitly leave larger scales and other image architectures open. This qualification is more informative than a generalized claim that loops make all generative models reason. [X05]

## 11. Rumors, public discussion, and what remains undisclosed

Rumors are part of the public discussion surveyed here. The existence of a public statement is treated separately from the truth of its architectural content. Private model internals cannot be inferred reliably from a product name, a short answer, a slow response, or a strong benchmark score.

### Attributed rumor and announcement ledger

| Thread | Public basis | Assessment at the cutoff |
| --- | --- | --- |
| OpenAI GPT-6 Astra uses looped depth | Sebastian Raschka's 9 September discussion explicitly calls the architecture unconfirmed. A 2 September Pachocki statement bounds graph depth relative to GPT-4 without specifying sharing. [R01, R02] | Publicly discussed and plausible; exact topology and loop count remain unverified in the reviewed disclosures. |
| Gemini 4 Argon uses looping | Public researchers discuss it as rumored; the official October model card describes a sparse MoE Transformer. [R04, R05] | The model-card description is compatible with several internal designs. Behavioral observations do not establish recurrence. |
| Claude Mythos uses looping | Wenlong Wang's 21 May Fin research post explicitly presents the idea as speculation. Anthropic's reviewed description does not identify a looped architecture. [R06, R07] | Attributable speculation, with no confirmation in the reviewed official material. |
| Future Grok models are looped | Musk's December 18 UTC post calls planned 1.8T and 3.6T models looped and gives projected training/release plans. [R08] | A firsthand public announcement, stronger than anonymous speculation; architecture details, delivery, and results are not established by that statement. |

The Grok post was read through a public mirror because the original X URL was unavailable in this research environment. Its timestamp is December 18 at 01:57 UTC, or December 17 evening in Denver. Its sizes and schedules are the speaker's claims. The post does not disclose whether the parameter numbers refer to a particular active-compute accounting, which block repeats, or how often. [R08]

### Why the circumstantial arguments are weak identifiers

Improved performance without an explicit reasoning trace can arise from stronger pretraining, more useful internal representations, additional untied depth, changed output policies, recurrence, or several mechanisms together. A bound on the depth of the computation graph also does not identify whether its weights are tied. Sparse experts and recurrence are compatible, so a model being described as MoE neither establishes nor rules out loops.

OpenAI's November 10 study examines several architecture series under generic labels and reports effects of both base-model perplexity and architecture on no-CoT capability. It does not identify those architectures as looped. The study is relevant evidence about behavior and training, but cannot be used as an architecture disclosure. [R03]

One provenance failure encountered during this survey was a secondary summary that attached details from a documented open model to a different rumored model. Checking the original commentary revealed that the author had kept the two cases separate. This is why the report does not treat repeated online precision as verification: a specific number can be copied widely while retaining no valid source for the claim it is attached to. [R01]

### Monitorability is an active research question

The concern is understandable: if useful intermediate computation moves into states that are not written out, a textual trace may expose less of the process. A multi-author position paper frames chain-of-thought monitoring as a useful but imperfect and potentially fragile opportunity. Original Dory experiments by Westover and Kuhn and official research from OpenAI examine how no-CoT capability and monitoring proxies change with architecture and training. [R09, R05, R03]

The evidence supports a conditional conclusion. Looped models can still produce textual CoT, and supervised latent workspaces can sometimes be decoded into interpretable steps. Neither readable text nor decodable states automatically guarantees a faithful account of the computation. The relevant research question is how much an observation channel reveals about decisions, under which training and deployment conditions. This is a meaningful evaluation issue, not evidence that a particular undisclosed model must be recurrent. [M03, A05, R09]

### What would materially change the rumor assessment

A credible architecture disclosure, inspectable inference code, released weights, or a sufficiently detailed technical report would move a claim into the documented category. Carefully controlled black-box experiments could narrow hypotheses, but ordinary benchmark gains alone leave many explanations. The appropriate confidence should track the evidence type rather than the prominence of the speaker or the frequency of repetition.

## 12. General ideas and research directions

The ideas below are this report's synthesis. Some combine demonstrated components; the proposed combinations and their general superiority remain hypotheses. Their value is that each suggests a concrete comparison that could change the current assessment.

### 12.1 Jointly allocate loops, tokens, and tool use

A model could use latent loops for short local calculations, text for durable intermediate state, and tools for operations that need external information or exact execution. The controller would choose among these actions according to expected benefit and cost. Eliminating every explicit reasoning token need not be the objective: a useful external record may justify its length.

The key test is an accuracy-cost frontier with a common total budget, including prompt processing, generated tokens, loop execution, and tool calls. It should compare fixed policies with an adaptive controller. A successful controller would improve completed tasks at the same budget, rather than merely shift work into a less visible accounting category. The bounded CoT-versus-loop evidence motivates this comparison without settling it. [F18]

### 12.2 Separate stored knowledge from reusable computation

One possible architecture retains rich sparse experts or retrieval for information capacity while using a compact shared operator to combine that information. Distinct input and output modules could handle representation conversion, leaving repeated middle computation to apply reusable transformations.

The test should separately measure factual recall, retrieval use, composition, and generalization. If a system improves only because it stores less information and overfits less, that is a different benefit from learning a more transferable inference procedure. Existing memorization/reasoning tradeoffs and sparse designs motivate the distinction. [F14, M08]

### 12.3 Learn when another pass is worth its cost

Confidence is an imperfect proxy for the value of more computation. An easy answer can be uncertain because the data are ambiguous; a difficult answer can be confidently wrong. A more useful stopping policy would predict the expected improvement from another pass, accounting for its latency and the consequence of error.

A concrete experiment would compare fixed budgets, confidence exits, state-change exits, and a learned value-of-computation predictor on held-out task families. It should report both average savings and the cases that lose accuracy. A gate that saves work on familiar examples but fails on unfamiliar hard ones is not yet a robust compute allocator. The trajectory/readout distinction in current halting research makes this an especially testable direction. [M22]

### 12.4 Scale working memory as well as recurrence depth

Repeatedly transforming a narrow state may become ineffective when the task requires keeping many intermediate objects separate. A model with more latent slots, an external scratchpad, or selectively retained states could have more useful working memory even at the same loop count.

The experiment should vary workspace size and depth independently while matching total compute as closely as possible. Tasks should require simultaneous constraints or multiple intermediate results, not just a long chain that fits in one state. This would help distinguish insufficient computation from insufficient memory, and could explain why some latent methods saturate despite stable dynamics. Parallel latent-workspace approaches provide relevant starting points. [A05, A06]

### 12.5 Distill expensive depth into a useful shallow path

A deeper execution can generate targets for a shallower execution of the same shared weights. The appeal is a model with a good low-latency mode and a stronger high-compute mode, without maintaining unrelated checkpoints. The research question is whether the shallow path learns reusable structure or merely mimics a narrow distribution of deep outputs.

Evaluation should include unseen domains, calibration, and the diversity of solutions, alongside average accuracy. It should also compare against spending the same training compute on an ordinary student model. The hypothesis is strongest when the shallow and deep paths share useful representations and weakest when their optimal computations conflict.

### 12.6 Supervise useful progress, with selective interpretability

Instead of requiring every loop to emit the final answer, training could reward useful intermediate transformations or verified partial results. Some checkpoints in the latent trajectory could be made interpretable without forcing the entire state to translate into text at every step.

The important test would use interventions: does changing the reported intermediate result change the final decision in the expected way? A readable decoder that merely explains an independently formed answer is less informative than one tied to the computation. This proposal combines the motivation of trajectory objectives and latent supervision while preserving the need to test faithfulness. [A07, A05]

### 12.7 Design recurrence for the hardware execution pattern

Repeated blocks offer opportunities to group work at the same physical layers, reuse resident weights, pipeline different token depths, and draft from shallow states. The architecture and scheduler could be optimized together instead of treating the repeated network as a conventional deeper stack.

The evidence needed is measured performance across multiple batch sizes, context lengths, and devices. Improvements at batch size one may disappear at saturation; a memory-saving technique may win only beyond a concurrency threshold. A good result would expose those operating regions and preserve the intended output distribution where lossless acceleration is claimed. Existing speculation and cache work supplies concrete mechanisms to study. [X04, M27]

### 12.8 Match the repeated operator to the domain

Some tasks may benefit from repeating a cheap integration operation over expensive features already computed. Others may need renewed attention over context, a state-space update, or a structured constraint-processing step. The repeated module need not be a full conventional attention-plus-MLP block in every application.

The test is whether this specialization improves quality per actual resource on the target domain while retaining the flexibility the application needs. Audio class-token refinement, looped visual generation, and recurrent action selection offer different examples of this design space. Success in one domain should guide experiments in another without substituting for them. [X06, X05, X08]

## 13. How to assess a new looped-model claim

### The minimum useful experimental package

For researchers or engineers comparing designs, the report recommends a small set of complementary controls. A baseline with the same stored parameter count tests parameter efficiency. A baseline with the same executed compute tests how well computation is allocated. A comparison at the same training budget includes the cost of learning the recurrent behavior. An inference sweep on a fixed checkpoint tests whether additional passes are useful after training. These controls answer different questions and should be reported separately.

The experiment should make loop topology, shared components, distinct components, input injection, depth conditioning, training depth distribution, gradient truncation, cache policy, and stopping policy explicit. The minimum outcome set should include quality, generated length, latency, throughput, peak memory, and completed-task cost. Where possible, report failure distributions rather than only a suite average.

For claims about reasoning, vary the actual number of dependent operations independently of superficial input length. Include factual retrieval and non-reasoning tasks to expose tradeoffs. Compare extra loops with extra explicit reasoning, a verifier, or another attempt under a common budget. Test the training range and beyond it separately, since extrapolation is a stronger claim than interpolation.

### Choosing public starting points

| Goal | Useful public starting points | What to verify before drawing conclusions |
| --- | --- | --- |
| Understand recurrent pretraining and many-pass dynamics | Huginn and its code/data recipe | Gradient truncation, input injection, evaluation depth, and baseline age. [M01, M02] |
| Study small released looped language models | Ouro base and Thinking variants | Post-training differences, serving support, and prompt/decode cache behavior. [M03, M04] |
| Isolate inference-loop effects in a larger sparse family | TML variable-loop research model | Training depth distribution and differences from production Mini. [M19] |
| Study practical elastic depth | Dory and the Elastic Latent Recurrence work | Which model version, cache mode, precision, and loop budget were measured. [M15, M16, M17] |
| Evaluate compute-matched sparse design | SMELT and related sparse-loop studies | Matching tolerances, actual per-run FLOPs, fitting range, and baseline architecture. [M08, M12] |
| Study interpretable latent workspaces or narrow recursive reasoning | LOTUS, HRM/TRM, FPRM | Task-specific supervision, augmentation, workspace size, and evaluation protocol. [A02, A03, A05, X03] |

These are research starting points, not a claim that one is the best production model. A deployment choice also depends on licensing, current engine support, integration work, hardware, and task-specific evaluation. The source register links to the original projects so those changing details can be checked directly.

### Outlook

The strongest supported trajectory is toward better designed reuse: selective shared blocks, sparse capacity, stable updates, useful shallow predictions, and systems that turn repeated structure into practical savings. The main scientific question is how reliably training turns that structure into computation that transfers to new problems.

My expectation, rather than an established result, is that hybrid designs will remain more persuasive in the near term than universal claims about pure latent reasoning. The decisive evidence would be repeatable quality-cost gains across tasks and scales, with inherited training, cache memory, and serving conditions accounted for. A further breakthrough would demonstrate robust algorithmic depth generalization in broadly pretrained models, beyond the restricted tasks where the evidence is already encouraging.

## 14. Reading guide and source register

For an efficient route through the literature, begin with Universal Transformers [F02], then the language-model reasoning tradeoffs [F14] and Huginn [M01]. Read the dense iso-depth study [M07] alongside SMELT [M12] to understand why comparison regimes matter. Follow with the mechanistic studies [M24, F18] and the disclosed Inkling/Dory/GLM designs [M18, M17, M20]. The industry-discussion and monitorability sources [R01-R09] span several evidence categories; their individual labels distinguish speculation, official disclosures, and original research.

The accompanying register contains 74 source entries, including papers, official artifacts, public statements, and three discovery catalogs. It is a map of the evidence used, not 74 independent replications or 74 fully read papers. Each entry identifies the reading level and important provenance limitations. The references below use stable source IDs matching citations throughout the report.


### Foundations and theory

<a id="source_F01"></a>

**[F01] Adaptive Computation Time for Recurrent Neural Networks**

Alex Graves. Date: 2016-03-29. Version: v6.

Evidence type: Original method and experiments. Reading level: Primary abstract and metadata.

Primary source: [https://arxiv.org/abs/1603.08983](https://arxiv.org/abs/1603.08983)

Provenance and scope: Adaptive internal steps; strong synthetic results but little Wikipedia LM gain; 2016-03-29; revised 2017-02-21

<a id="source_F02"></a>

**[F02] Universal Transformers**

Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser. Date: 2018-07-10. Version: v3 2019-03-05.

Evidence type: Architecture and experiments; conditional expressivity. Reading level: Targeted full-text sections.

Primary source: [https://arxiv.org/abs/1807.03819](https://arxiv.org/abs/1807.03819)

Additional artifact or access route: [https://arxiv.org/html/1807.03819v3](https://arxiv.org/html/1807.03819v3)

Provenance and scope: Depth recurrence; per-position ACT; distinguish expressivity from learnability; 2018-07-10; ICLR 2019

<a id="source_F03"></a>

**[F03] ALBERT: A Lite BERT for Self-supervised Learning of Language Representations**

Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, Radu Soricut. Date: 2019-09-26. Version: v6 2020-02-09.

Evidence type: Architecture and experiments. Reading level: Targeted full-text architecture and tables.

Primary source: [https://arxiv.org/abs/1909.11942](https://arxiv.org/abs/1909.11942)

Additional artifact or access route: [https://arxiv.org/html/1909.11942v6](https://arxiv.org/html/1909.11942v6)

Provenance and scope: Parameter reduction includes embedding factorization and layer sharing; 2019-09-26; ICLR 2020

<a id="source_F04"></a>

**[F04] Deep Equilibrium Models**

Shaojie Bai, J. Zico Kolter, Vladlen Koltun. Date: 2019-09-03. Version: v2 2019-10-28.

Evidence type: Architecture and experiments. Reading level: Primary abstract and metadata.

Primary source: [https://arxiv.org/abs/1909.01377](https://arxiv.org/abs/1909.01377)

Provenance and scope: Equilibrium root finding and implicit differentiation differ from finite-depth transient reasoning; 2019-09-03; NeurIPS 2019

<a id="source_F05"></a>

**[F05] Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context**

Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc Le, Ruslan Salakhutdinov. Date: 2019. Version: Published proceedings.

Evidence type: Architecture and experiments. Reading level: Primary abstract and metadata.

Primary source: [https://aclanthology.org/P19-1285/](https://aclanthology.org/P19-1285/)

Provenance and scope: Segment recurrence included only for taxonomy; ACL 2019

<a id="source_F06"></a>

**[F06] PonderNet: Learning to Ponder**

Andrea Banino, Jan Balaguer, Charles Blundell. Date: 2021-07-12. Version: v2 2021-09-02.

Evidence type: Adaptive computation method and experiments. Reading level: Targeted full-text methods.

Primary source: [https://arxiv.org/abs/2107.05407](https://arxiv.org/abs/2107.05407)

Additional artifact or access route: [https://arxiv.org/html/2107.05407v2](https://arxiv.org/html/2107.05407v2)

Provenance and scope: Probabilistic halting with geometric prior; architectural ancestor; 2021-07-12; AutoML workshop 2021

<a id="source_F07"></a>

**[F07] Looped Transformers as Programmable Computers**

Angeliki Giannou, Shashank Rajput, Jy-Yong Sohn, Kangwook Lee, Jason D. Lee, Dimitris Papailiopoulos. Date: 2023. Version: Published proceedings.

Evidence type: Constructive expressivity theory. Reading level: Primary abstract and metadata.

Primary source: [https://proceedings.mlr.press/v202/giannou23a.html](https://proceedings.mlr.press/v202/giannou23a.html)

Additional artifact or access route: [https://proceedings.mlr.press/v202/giannou23a/giannou23a.pdf](https://proceedings.mlr.press/v202/giannou23a/giannou23a.pdf)

Provenance and scope: Hand-constructed weights show capability rather than SGD discovery; ICML 2023

<a id="source_F08"></a>

**[F08] Sparse Universal Transformer**

Shawn Tan, Yikang Shen, Zhenfang Chen, Aaron Courville, Chuang Gan. Date: 2023-12. Version: Published proceedings.

Evidence type: Architecture and experiments. Reading level: Targeted full-text methods results and limitations.

Primary source: [https://aclanthology.org/2023.emnlp-main.12/](https://aclanthology.org/2023.emnlp-main.12/)

Additional artifact or access route: [https://aclanthology.org/2023.emnlp-main.12.pdf](https://aclanthology.org/2023.emnlp-main.12.pdf)

Provenance and scope: MoE and stick-breaking halting; WMT14 operation counts are not wall-clock results; EMNLP 2023

<a id="source_F09"></a>

**[F09] Looped Transformers are Better at Learning Learning Algorithms**

Liu Yang, Kangwook Lee, Robert Nowak, Dimitris Papailiopoulos. Date: 2024. Version: Published proceedings.

Evidence type: In-context numerical learning experiments. Reading level: Targeted full-text setup results and limitations.

Primary source: [https://proceedings.iclr.cc/paper_files/paper/2024/hash/b8402301e7f06bdc97a31bfaa653dc32-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b8402301e7f06bdc97a31bfaa653dc32-Abstract-Conference.html)

Additional artifact or access route: [https://proceedings.iclr.cc/paper_files/paper/2024/file/b8402301e7f06bdc97a31bfaa653dc32-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2024/file/b8402301e7f06bdc97a31bfaa653dc32-Paper-Conference.pdf)

Provenance and scope: Less than10% parameters claim is for tested data-fitting tasks; ICLR 2024; preliminary workshop 2023

<a id="source_F10"></a>

**[F10] Can Looped Transformers Learn to Implement Multi-step Gradient Descent for In-context Learning?**

Khashayar Gatmiry, Nikunj Saunshi, Sashank J. Reddi, Stefanie Jegelka, Sanjiv Kumar. Date: 2024. Version: Published proceedings.

Evidence type: Learnability theory and synthetic experiments. Reading level: Primary abstract and metadata.

Primary source: [https://proceedings.mlr.press/v235/gatmiry24b.html](https://proceedings.mlr.press/v235/gatmiry24b.html)

Provenance and scope: Linear looped architecture and population-loss assumptions; ICML 2024

<a id="source_F11"></a>

**[F11] MoEUT: Mixture-of-Experts Universal Transformers**

Róbert Csordás, Kazuki Irie, Jürgen Schmidhuber, Christopher Potts, Christopher D. Manning. Date: 2024. Version: Published proceedings.

Evidence type: Architecture and experiments. Reading level: Targeted full-text architecture and implementation limitations.

Primary source: [https://papers.neurips.cc/paper_files/paper/2024/hash/321387ba926b8e58d3591c0aeb52ffc2-Abstract-Conference.html](https://papers.neurips.cc/paper_files/paper/2024/hash/321387ba926b8e58d3591c0aeb52ffc2-Abstract-Conference.html)

Additional artifact or access route: [https://papers.neurips.cc/paper_files/paper/2024/file/321387ba926b8e58d3591c0aeb52ffc2-Paper-Conference.pdf](https://papers.neurips.cc/paper_files/paper/2024/file/321387ba926b8e58d3591c0aeb52ffc2-Paper-Conference.pdf)

Provenance and scope: Lower theoretical compute but then-current code trained1.5–2x slower than dense FlashAttention; NeurIPS 2024

<a id="source_F12"></a>

**[F12] Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA**

Sangmin Bae, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Seungyeon Kim, Tal Schuster. Date: 2024-10-28. Version: v3 2025-02-28.

Evidence type: Compression and uptraining experiments; hypothetical systems analysis. Reading level: Targeted full-text methods results and limitations.

Primary source: [https://arxiv.org/abs/2410.20672](https://arxiv.org/abs/2410.20672)

Additional artifact or access route: [https://arxiv.org/html/2410.20672v3](https://arxiv.org/html/2410.20672v3)

Provenance and scope: Inherits pretraining; loop-specific LoRA; 2–3x throughput is hypothetical; 2024-10-28; ICLR 2025

<a id="source_F13"></a>

**[F13] Looped Transformers for Length Generalization**

Ying Fan, Yilun Du, Kannan Ramchandran, Kangwook Lee. Date: 2024-09. Version: v3 2025-04-07.

Evidence type: Formal task framing and algorithmic experiments. Reading level: Targeted full-text setup results stopping and limitations.

Primary source: [https://arxiv.org/abs/2409.15647](https://arxiv.org/abs/2409.15647)

Additional artifact or access route: [https://arxiv.org/html/2409.15647v3](https://arxiv.org/html/2409.15647v3)

Provenance and scope: Known training step counts; full-output prediction; bounded synthetic tasks; 2024-09; ICLR 2025

<a id="source_F14"></a>

**[F14] Reasoning with Latent Thoughts: On the Power of Looped Transformers**

Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, Sashank J. Reddi. Date: 2025-02-24. Version: Published proceedings.

Evidence type: LM experiments and expressivity theory. Reading level: Targeted full-text setup Table2 scaling and theoretical framing.

Primary source: [https://arxiv.org/abs/2502.17416](https://arxiv.org/abs/2502.17416)

Additional artifact or access route: [https://proceedings.iclr.cc/paper_files/paper/2025/file/2676109d49d1eb26d6bc584a8f556305-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2025/file/2676109d49d1eb26d6bc584a8f556305-Paper-Conference.pdf)

Provenance and scope: 250B Pile tokens; matched depth/FLOPs reasoning-memory tradeoff; loop-count sweep retrains models; 2025-02-24; ICLR 2025

<a id="source_F15"></a>

**[F15] Bypassing the Exponential Dependency: Looped Transformers Efficiently Learn In-context by Multi-step Gradient Descent**

Bo Chen, Xiaoyu Li, Yingyu Liang, Zhenmei Shi, Zhao Song. Date: 2025. Version: Published proceedings.

Evidence type: Theory and preliminary experiments. Reading level: Primary abstract and metadata.

Primary source: [https://proceedings.mlr.press/v258/chen25i.html](https://proceedings.mlr.press/v258/chen25i.html)

Provenance and scope: Linear-vector-generation tasks under condition-number assumptions; AISTATS 2025; preprint October2024

<a id="source_F16"></a>

**[F16] On Expressive Power of Looped Transformers: Theoretical Analysis and Enhancement via Timestep Encoding**

Kevin Xu, Issei Sato. Date: 2025. Version: Published proceedings.

Evidence type: Approximation theory and experiments. Reading level: Primary abstract and metadata.

Primary source: [https://proceedings.mlr.press/v267/xu25x.html](https://proceedings.mlr.press/v267/xu25x.html)

Provenance and scope: Loop-specific limitations motivate timestep-conditioned scaling; ICML 2025

<a id="source_F17"></a>

**[F17] Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers**

Jia Liang, Xi Jin, Liangming Pan. Date: 2026-09-27. Version: v1.

Evidence type: Mechanistic experiments; preprint. Reading level: Primary abstract and metadata.

Primary source: [https://arxiv.org/abs/2609.33144](https://arxiv.org/abs/2609.33144)

Provenance and scope: Studies limited extrapolation and compounding state errors, rather than unrestricted depth generalization.

<a id="source_F18"></a>

**[F18] Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models**

Siqi Zhu, Zhanyang Jin, Suozhi Huang, Jiaxuan You. Date: 2026-12-15. Version: v1.

Evidence type: Mechanistic and systems experiments; preprint. Reading level: Targeted full-text methods, results, and limitations.

Primary source: [https://arxiv.org/abs/2612.25599](https://arxiv.org/abs/2612.25599)

Additional artifact or access route: [https://arxiv.org/html/2612.25599v1](https://arxiv.org/html/2612.25599v1)

Provenance and scope: Eight checkpoints from five families; loops do not necessarily correspond to separate reasoning steps. Matched-compute CoT comparison uses Inkling-V on 128 GSM8K questions.


### Language models, scaling, training, and serving

<a id="source_M01"></a>

**[M01] Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach**

Jonas Geiping et al. Date: 2025-02-07. Version: v2, 2025-02-17.

Evidence type: Research paper. Reading level: Targeted full text: architecture, training, benchmarks, cache/exits, caveats.

Primary source: [https://arxiv.org/abs/2502.05171](https://arxiv.org/abs/2502.05171)

Additional artifact or access route: [https://arxiv.org/html/2502.05171v2](https://arxiv.org/html/2502.05171v2)

Provenance and scope: Huginn: 3.5B stored parameters, 800B training tokens. Repeated applications are compute, not additional unique parameters.

<a id="source_M02"></a>

**[M02] Huginn-0125 model card and recurrent-pretraining repository**

Huginn authors; tomg-group-umd; seal-rg. Date: 2025. Version: Live artifact pages.

Evidence type: Official artifacts. Reading level: Official model card and repository page.

Primary source: [https://huggingface.co/tomg-group-umd/huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125)

Additional artifact or access route: [https://github.com/seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining)

Provenance and scope: Public checkpoint and code; artifact inspection does not reproduce benchmark results.

<a id="source_M03"></a>

**[M03] Scaling Latent Reasoning via Looped Language Models**

Rui-Jie Zhu et al. Date: 2025-10-29. Version: v1.

Evidence type: Research paper. Reading level: Targeted full text: architecture, token budgets, base versus Thinking, cache/depth sections.

Primary source: [https://arxiv.org/abs/2510.25741](https://arxiv.org/abs/2510.25741)

Additional artifact or access route: [https://arxiv.org/html/2510.25741v1](https://arxiv.org/html/2510.25741v1)

Provenance and scope: Ouro/LoopLM: released base and Thinking variants; explicit CoT can coexist with latent recurrence. Larger-model comparisons are not matched-total-compute proofs.

<a id="source_M04"></a>

**[M04] Ouro project page**

Ouro authors. Date: Publication date unspecified; accessed 2026-12-22. Version: Live page; updates through 2026-10.

Evidence type: Official project documentation. Reading level: Targeted serving and status sections.

Primary source: [https://ouro-llm.github.io/](https://ouro-llm.github.io/)

Additional artifact or access route: [https://huggingface.co/ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)

Provenance and scope: Serving support and fixed four-loop behavior differ from paper-level adaptive-depth capability.

<a id="source_M05"></a>

**[M05] Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation**

Sangmin Bae et al. Date: 2025-07-14. Version: v3, 2025-10-25.

Evidence type: Research paper. Reading level: Targeted full text: routing, cache, isoFLOPs, throughput conditions.

Primary source: [https://arxiv.org/abs/2507.10524](https://arxiv.org/abs/2507.10524)

Additional artifact or access route: [https://arxiv.org/html/2507.10524v3](https://arxiv.org/html/2507.10524v3)

Provenance and scope: The 2.06x throughput result is a specific batching/memory configuration, not universal single-request speedup.

<a id="source_M06"></a>

**[M06] Parcae: Scaling Laws For Stable Looped Language Models**

Hayden Prairie, Zachary Novack, Taylor Berg-Kirkpatrick, Daniel Y. Fu. Date: 2026-04-14. Version: v1; COLM 2026.

Evidence type: Conference research paper. Reading level: Targeted full text: scaling, stability, limitations.

Primary source: [https://arxiv.org/abs/2604.12946](https://arxiv.org/abs/2604.12946)

Additional artifact or access route: [https://arxiv.org/html/2604.12946v1](https://arxiv.org/html/2604.12946v1)

Provenance and scope: Parameter/data-matched comparison does not match compute. Scaling observations need validation at larger budgets; code at github.com/sandyresearch/parcae.

<a id="source_M07"></a>

**[M07] How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models**

Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis. Date: 2026-04-22. Version: v4, 2026-10-28; NeurIPS 2026 Spotlight.

Evidence type: Research paper and author project summary. Reading level: Targeted full text: scaling interpretation and limitations.

Primary source: [https://arxiv.org/abs/2604.21106](https://arxiv.org/abs/2604.21106)

Additional artifact or access route: [https://arxiv.org/html/2604.21106v4](https://arxiv.org/html/2604.21106v4)

Provenance and scope: 116-model iso-depth study; fitted recurrence exponents are recipe-specific, not fundamental constants.

<a id="source_M08"></a>

**[M08] Sparse Layers are Critical to Scaling Looped Language Models**

Ryan Lee, Jacob Biloki, Edward J. Hu, Jonathan May. Date: 2026-05-09. Version: v3, 2026-11-17.

Evidence type: Research paper. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2605.09165](https://arxiv.org/abs/2605.09165)

Provenance and scope: Controlled comparisons favor sparse looped models in studied regimes; no universal dense-model inferiority claim.

<a id="source_M09"></a>

**[M09] LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling**

Jian Yang et al. Date: 2026-06-16. Version: v1.

Evidence type: Research paper and official model card. Reading level: Primary abstract plus official architecture/configuration card.

Primary source: [https://arxiv.org/abs/2606.18023](https://arxiv.org/abs/2606.18023)

Additional artifact or access route: [https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2](https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2)

Provenance and scope: 7B model, 18T pretraining tokens; two-loop optimum is specific to the reported architecture/training setup.

<a id="source_M10"></a>

**[M10] Loop the Loopies!**

Zitian Gao et al. Date: 2026-07-17. Version: v3, 2026-10-26.

Evidence type: Research paper. Reading level: Targeted full text: layer-loop topology, data, compute matching, limitations.

Primary source: [https://arxiv.org/abs/2607.16051](https://arxiv.org/abs/2607.16051)

Additional artifact or access route: [https://arxiv.org/html/2607.16051v3](https://arxiv.org/html/2607.16051v3)

Provenance and scope: Layer-wise two-pass MoE models; imperfect compute matching in smallest loop-count ablation is acknowledged.

<a id="source_M11"></a>

**[M11] Nanbeige4.2-3B: Unlocking Agentic Capabilities in a Compact Model**

Nanbeige Lab. Date: 2026-07-24. Version: v2, 2026-07-27.

Evidence type: Technical report. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2607.22083](https://arxiv.org/abs/2607.22083)

Provenance and scope: Small resident parameter count with 28T pretraining tokens and extensive post-training; gains cannot be assigned to looping alone.

<a id="source_M12"></a>

**[M12] SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers**

Shaowen Wang et al. Date: 2026-09-01. Version: v3, 2026-09-11.

Evidence type: Research paper. Reading level: Targeted full text: scaling methods and budget-matching appendix.

Primary source: [https://arxiv.org/abs/2609.01343](https://arxiv.org/abs/2609.01343)

Additional artifact or access route: [https://arxiv.org/html/2609.01343v3](https://arxiv.org/html/2609.01343v3)

Provenance and scope: Closely matches budgets; sparse fit cells differ by at most 3.9% FLOPs, 1.0% parameters, 3.6% KV. Uses measured compute in fitted comparisons.

<a id="source_M13"></a>

**[M13] Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design**

Benhao Huang et al. Date: 2026-10-16. Version: v1.

Evidence type: Research paper and official code artifact. Reading level: Primary abstract; linked official repository page.

Primary source: [https://arxiv.org/abs/2610.23036](https://arxiv.org/abs/2610.23036)

Additional artifact or access route: [https://github.com/ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop)

Provenance and scope: Topology, input injection, and recurrent-state design are separate choices. Official native xLLM artifacts are not automatically Transformers-format weights.

<a id="source_M14"></a>

**[M14] Towards Looped Models Done Right, Part II: Rethinking at Fixed Points**

Benhao Huang et al. Date: 2026-10-05. Version: v1.

Evidence type: Research paper and official code artifact. Reading level: Primary abstract; linked official repository page.

Primary source: [https://arxiv.org/abs/2610.06833](https://arxiv.org/abs/2610.06833)

Additional artifact or access route: [https://github.com/ifm-ai/xllm-loop](https://github.com/ifm-ai/xllm-loop)

Provenance and scope: Depth priors, input injection, terminal cache sharing, prefill, and training are co-designed; reported gains are setup-specific.

<a id="source_M15"></a>

**[M15] One Model to Loop Them All: Elastic Latent Recurrence for Language Models**

Faisal Ladhak et al. Date: 2026-10-08. Version: v1.

Evidence type: Research paper. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2610.12582](https://arxiv.org/abs/2610.12582)

Provenance and scope: One checkpoint serves multiple loop budgets. Original Koi-4B naming and later Dory2 branding must not merge distinct benchmark tables.

<a id="source_M16"></a>

**[M16] Dory1.0-4B: A Looped Normalized-GPT**

Maxim Fishman et al. Date: 2026-11-02. Version: v1.

Evidence type: NVIDIA technical report. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2611.03998](https://arxiv.org/abs/2611.03998)

Provenance and scope: Variable-depth nGPT; fewer output tokens do not imply proportionate wall-clock or cost savings.

<a id="source_M17"></a>

**[M17] Dory2.0**

NVIDIA. Date: 2026-12-22. Version: Launch-day research post and model card.

Evidence type: Official release and vendor evaluation. Reading level: Targeted results, cost, and method sections.

Primary source: [https://research.nvidia.com/labs/nemotron/dory2.0/](https://research.nvidia.com/labs/nemotron/dory2.0/)

Additional artifact or access route: [https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)

Provenance and scope: Same-day release at survey cutoff; vendor-reported, without broad independent confirmation. Maximum accuracy and minimum estimated cost occur at different loop budgets.

<a id="source_M18"></a>

**[M18] Introducing Inkling2 Mini**

Thinking Machines Lab. Date: 2026-11-20. Version: Official release post.

Evidence type: Official architecture disclosure and vendor evaluation. Reading level: Targeted architecture, scaling comparisons, and limitations.

Primary source: [https://thinkingmachines.ai/news/inkling-2-mini/](https://thinkingmachines.ai/news/inkling-2-mini/)

Provenance and scope: Fixed three-pass released model, not adaptive halting. Weight applications and stored parameters differ.

<a id="source_M19"></a>

**[M19] TML-d24-varloop-research**

Thinking Machines Lab. Date: 2026-11-20. Version: Official model card.

Evidence type: Official open-model artifact. Reading level: Official model card, including training schedule and caveats.

Primary source: [https://thinkingmachines.ai/model-card/tml-d24-varloop-research/](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/)

Provenance and scope: Variable 1–5 loops in part of training; RL uses three. Research release has different later training from Inkling2 Mini.

<a id="source_M20"></a>

**[M20] GLM-5.4**

Z.ai. Date: 2026-11-23. Version: Official launch and documentation.

Evidence type: Official architecture disclosure and vendor evaluation. Reading level: Indexed original post; readable official documentation sections.

Primary source: [https://z.ai/blog/glm-5.4?lang=en](https://z.ai/blog/glm-5.4?lang=en)

Additional artifact or access route: [https://docs.z.ai/guides/llm/glm-5.4?check=20261124](https://docs.z.ai/guides/llm/glm-5.4?check=20261124)

Provenance and scope: 750B-scale continued-training retrofit with two passes. Official documentation and indexed original announcement were checked. Marketing intelligence equivalences are not literal parameter counts.

<a id="source_M21"></a>

**[M21] Scaling Looped Language Models: Regularization and Efficiency in Depth**

Boyi Zeng et al. Date: 2026-12-08. Version: v1.

Evidence type: Xiaomi/SJTU research preprint. Reading level: Targeted full text: exact setup, topology, comparison budgets, evaluation.

Primary source: [https://arxiv.org/abs/2612.13385](https://arxiv.org/abs/2612.13385)

Additional artifact or access route: [https://arxiv.org/html/2612.13385v1](https://arxiv.org/html/2612.13385v1)

Provenance and scope: MiMiMo about700B total/24B active. Same87B SFT tokens; vanilla baseline has less compute than looped/upcycled models; one benchmark suite is internal.

<a id="source_M22"></a>

**[M22] Adaptive Depth in Looped Transformers: Diagnosing Learned Halting Gates and Trajectory Readouts**

Andrei Cristian Popescu, Haitz Sáez de Ocáriz Borde, Pietro Liò. Date: 2026-07-08. Version: v2, 2026-12-07.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2607.20519](https://arxiv.org/abs/2607.20519)

Provenance and scope: Distinguishes trajectory learning from stopping readout; learned gates need not be optimal deployment policies.

<a id="source_M23"></a>

**[M23] Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models**

Xiao-Wen Yang et al. Date: 2026. Version: ICML 2026 proceedings.

Evidence type: Conference research paper. Reading level: Primary proceedings abstract.

Primary source: [https://proceedings.mlr.press/v306/yang26t.html](https://proceedings.mlr.press/v306/yang26t.html)

Provenance and scope: STARS uses stability regularization and random depths; stable dynamics alone do not guarantee indefinitely improving accuracy.

<a id="source_M24"></a>

**[M24] A Mechanistic Analysis of Looped Reasoning Language Models**

Hugh Blayney et al. Date: 2026-04-13. Version: v2, 2026-11-16; NeurIPS 2026.

Evidence type: Conference research paper. Reading level: Targeted full text: mechanisms, architecture discussion, and limitations.

Primary source: [https://arxiv.org/abs/2604.11791](https://arxiv.org/abs/2604.11791)

Additional artifact or access route: [https://arxiv.org/html/2604.11791v2](https://arxiv.org/html/2604.11791v2)

Provenance and scope: Layer-specific fixed points and block cycles in investigated models; do not generalize convergence to every looped architecture.

<a id="source_M26"></a>

**[M26] Decoding Looped Transformers Better for (Almost) Free**

Weihao Liu et al. Date: 2026-10-01. Version: v1.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2610.02185](https://arxiv.org/abs/2610.02185)

Provenance and scope: LoopCD contrasts earlier and later predictions. Analytic forward-FLOP savings are not measured end-to-end latency savings.

<a id="source_M27"></a>

**[M27] Loop Behind: Rethinking Where Extra Loops Pay Off in Looped Language Models**

Xijie Gong, Tonghan Wang. Date: 2026-11-24; manuscript 2026-12-02. Version: v1.

Evidence type: Preprint and author explanation. Reading level: Primary indexed manuscript excerpt plus author failure-case discussion.

Primary source: [https://www.preprints.org/manuscript/202612.0250](https://www.preprints.org/manuscript/202612.0250)

Additional artifact or access route: [https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i](https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i)

Provenance and scope: Separates readout depth from cached-context depth. Author reports failure on Ouro; optimization is not universally portable.


### Adjacent latent and recursive reasoning

<a id="source_A01"></a>

**[A01] Training Large Language Models to Reason in a Continuous Latent Space**

Shibo Hao et al. Date: 2024-12. Version: v2; COLM 2025.

Evidence type: Conference research paper and official implementation. Reading level: Targeted full text: continuous-state mechanism; official repository.

Primary source: [https://arxiv.org/abs/2412.06769](https://arxiv.org/abs/2412.06769)

Additional artifact or access route: [https://github.com/facebookresearch/coconut](https://github.com/facebookresearch/coconut)

Provenance and scope: Coconut uses additional latent sequence steps; distinguish this from shared internal-block recurrence at the same positions.

<a id="source_A02"></a>

**[A02] Hierarchical Reasoning Model**

Guan Wang et al. Date: 2025-06. Version: v3, 2025-08-04.

Evidence type: Research paper. Reading level: Targeted full text: architecture and ARC evaluation setup.

Primary source: [https://arxiv.org/abs/2506.21734](https://arxiv.org/abs/2506.21734)

Additional artifact or access route: [https://arxiv.org/html/2506.21734v3](https://arxiv.org/html/2506.21734v3)

Provenance and scope: HRM is a specialized puzzle model. ARC augmentation, test-input adaptation, and voting matter; original-example count is not compute count.

<a id="source_A03"></a>

**[A03] Less is More: Recursive Reasoning with Tiny Networks**

Alexia Jolicoeur-Martineau. Date: 2025-10-06. Version: v1.

Evidence type: Research paper. Reading level: Targeted full text: results, augmentation, evaluation, limitations.

Primary source: [https://arxiv.org/abs/2510.04871](https://arxiv.org/abs/2510.04871)

Additional artifact or access route: [https://arxiv.org/html/2510.04871v1](https://arxiv.org/html/2510.04871v1)

Provenance and scope: TRM: specialized supervised puzzle reasoning, not a demonstrated general-purpose language-model replacement. ARC public evaluations allow two tries.

<a id="source_A04"></a>

**[A04] Think before you speak: Training Language Models With Pause Tokens**

Sachin Goyal et al. Date: 2023-10-03. Version: Primary landing page at survey cutoff.

Evidence type: Research paper. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2310.02226](https://arxiv.org/abs/2310.02226)

Provenance and scope: Pause-token training supplies additional workspace; appending punctuation at inference is not equivalent.

<a id="source_A05"></a>

**[A05] Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers**

Ying Fan, Anej Svete, Kangwook Lee. Date: 2026-06-30. Version: v2, 2026-07-13.

Evidence type: Research preprint. Reading level: Targeted full text: mechanism, thought-phase latency, limitations.

Primary source: [https://arxiv.org/abs/2606.31779](https://arxiv.org/abs/2606.31779)

Provenance and scope: LOTUS aligns latent readouts with CoT supervision. Reported speedup concerns the thought phase; math-only tests and fixed budgets limit interpretation.

<a id="source_A06"></a>

**[A06] From Chain-of-Thought to Loops: Non-Autoregressive Latent Reasoning via Looped Transformers**

Gerard Grau García et al. Date: 2026-10-08. Version: Primary preprint at survey cutoff.

Evidence type: Research preprint. Reading level: Targeted full text: methods, latency accounting, memory/FLOPs, limitations.

Primary source: [https://arxiv.org/abs/2610.11472](https://arxiv.org/abs/2610.11472)

Provenance and scope: LLoCoT large thought-phase speedups yield much smaller end-to-end throughput gains and use more peak memory and analytical FLOPs.

<a id="source_A07"></a>

**[A07] Prioritize the Process, Not Just the Outcome: Rewarding Latent Thought Trajectories Improves Reasoning in Looped Language Models**

Jonathan Williams, Olga Russakovsky, Esin Tureci. Date: 2026. Version: ICML 2026; PMLR306.

Evidence type: Conference research paper. Reading level: Primary proceedings abstract.

Primary source: [https://proceedings.mlr.press/v306/williams26b.html](https://proceedings.mlr.press/v306/williams26b.html)

Provenance and scope: RLTT provides learning signals over latent trajectories. Do not reinterpret abstract percentage gains as percentage-point gains without table verification.

<a id="source_A08"></a>

**[A08] LaDiR: Latent Diffusion Enhances LLMs for Text Reasoning**

Haoqiang Kang et al. Date: 2025-10. Version: ICLR 2026.

Evidence type: Conference research paper and official research page. Reading level: Primary abstract and official research description.

Primary source: [https://arxiv.org/abs/2510.04573](https://arxiv.org/abs/2510.04573)

Additional artifact or access route: [https://machinelearning.apple.com/research/ladir](https://machinelearning.apple.com/research/ladir)

Provenance and scope: Diffusion over latent thought blocks is adjacent to depth-recurrent autoregressive LMs, with a different objective and inference process.


### Industry discussion, announcements, and monitorability

<a id="source_R01"></a>

**[R01] GPT-6 Astra, Looped Transformers, and Hidden Reasoning**

Sebastian Raschka. Date: 2026-09-09. Version: Original commentary.

Evidence type: Attributed public commentary. Reading level: Targeted original commentary, including rumor qualifications.

Primary source: [https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)

Provenance and scope: Evidence of the author’s interpretation, not verification of OpenAI architecture. Nanbeige block counts must not be assigned to Astra.

<a id="source_R02"></a>

**[R02] Public statement on frontier-model computation-graph depth and chain-of-thought monitoring**

Jakub Pachocki. Date: 2026-09-02. Version: X post; public mirror.

Evidence type: Firsthand public statement. Reading level: Public statement read through a public mirror.

Primary source: [https://x.com/merettm/status/2095023204993490967](https://x.com/merettm/status/2095023204993490967)

Additional artifact or access route: [https://www.nitter.cf/merettm/status/2095023204993490967](https://www.nitter.cf/merettm/status/2095023204993490967)

Provenance and scope: Descriptive source label, not a formal post title. Original X URL inaccessible; mirrored text retrieved and checked. Does not disclose weight sharing or loop count.

<a id="source_R03"></a>

**[R03] What affects chain-of-thought monitorability across the model lifecycle?**

OpenAI. Date: 2026-11-10. Version: Official research post.

Evidence type: Official original research. Reading level: Targeted full text: architecture, capability, and monitorability findings.

Primary source: [https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/)

Provenance and scope: Anonymized architecture comparisons do not disclose recurrence; no-CoT capability alone does not identify architecture.

<a id="source_R04"></a>

**[R04] Gemini 4 Argon model card**

Google DeepMind. Date: 2026-10. Version: Official model card.

Evidence type: Official artifact. Reading level: Targeted model-card architecture section.

Primary source: [https://deepmind.google/models/model-cards/gemini-4-argon/](https://deepmind.google/models/model-cards/gemini-4-argon/)

Provenance and scope: Page gives October2026. Sparse MoE Transformer disclosure neither confirms nor rules out recurrent depth.

<a id="source_R05"></a>

**[R05] Looping a transformer increases no-CoT capabilities more than general capabilities**

Alek Westover, Nick Kuhn. Date: 2026-11-12. Version: Original experiment report.

Evidence type: Research post and original experiment. Reading level: Targeted experimental report and limitations.

Primary source: [https://www.alignmentforum.org/posts/uxsDuWWHNTpKrsF6P/looping-a-transformer-increases-no-cot-capabilities-more](https://www.alignmentforum.org/posts/uxsDuWWHNTpKrsF6P/looping-a-transformer-increases-no-cot-capabilities-more)

Provenance and scope: Dory-based no-CoT experiment is evidence about that model/setup, not architectural identification of closed models.

<a id="source_R06"></a>

**[R06] What Does It Mean for a Model to Think? Reasoning, Recursion, and the Operator Design Space**

Wenlong Wang. Date: 2026-05-21. Version: Original Fin research post.

Evidence type: Attributed public commentary and author experiments. Reading level: Targeted original post, including explicit speculation labels.

Primary source: [https://fin.ai/research/what-does-it-mean-for-a-model-to-think-reasoning-recursion-and-the-operator-design-space](https://fin.ai/research/what-does-it-mean-for-a-model-to-think-reasoning-recursion-and-the-operator-design-space)

Provenance and scope: Mythos looping is expressly labeled rumor/speculation. Performance patterns do not identify Anthropic architecture.

<a id="source_R07"></a>

**[R07] Transparency**

Anthropic. Date: Publication date unspecified; accessed 2026-12-22. Version: Live page read at survey cutoff.

Evidence type: Official model documentation. Reading level: Targeted Mythos Preview training and release description.

Primary source: [https://www.anthropic.com/transparency](https://www.anthropic.com/transparency)

Provenance and scope: Describes Mythos Preview released April2026; no looped-architecture disclosure in the reviewed section. Page publication date unknown.

<a id="source_R08"></a>

**[R08] Public announcement of planned looped Grok training runs**

Elon Musk. Date: 2026-12-18 01:57 UTC. Version: X post; public mirror.

Evidence type: Firsthand public announcement. Reading level: Public statement via mirror.

Primary source: [https://x.com/elonmusk/status/2133743338071212488](https://x.com/elonmusk/status/2133743338071212488)

Additional artifact or access route: [https://nitter.cf/elonmusk/status/2133743338071212488](https://nitter.cf/elonmusk/status/2133743338071212488)

Provenance and scope: Descriptive source label, not a formal post title. Timestamp is December17 evening in America/Denver. Plans and predicted release timing are not completed delivery or independently verified performance.

<a id="source_R09"></a>

**[R09] Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety**

Tomek Korbak et al. Date: 2025-07-15. Version: Position paper.

Evidence type: Research position paper. Reading level: Primary abstract and stated framing.

Primary source: [https://arxiv.org/abs/2507.11473](https://arxiv.org/abs/2507.11473)

Provenance and scope: Individual authors’ views, not automatically institutional positions. Discusses fragility of textual monitoring; does not show every looped architecture prevents monitoring.


### Additional mechanisms, systems, and domains

<a id="source_X01"></a>

**[X01] Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal**

Magnus Sesodia et al. Date: 2026-10-16. Version: v2, 2026-11-16; NeurIPS2026.

Evidence type: Research paper. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2610.24135](https://arxiv.org/abs/2610.24135)

Provenance and scope: Mechanistic study in a specific permutation-traversal setting.

<a id="source_X02"></a>

**[X02] Loop-muP: Residual Scaling and Hyperparameter Transfer in Looped Transformers**

Shaowen Wang et al. Date: 2026-06-16. Version: v3, 2026-10-18.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2606.18524](https://arxiv.org/abs/2606.18524)

Provenance and scope: Residual scaling and hyperparameter transfer; technical findings restricted to the paper’s tested regimes.

<a id="source_X03"></a>

**[X03] Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers**

Sajad Movahedi et al. Date: 2026-06-16. Version: v2, 2026-11-23; NeurIPS2026.

Evidence type: Research paper. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2606.18206](https://arxiv.org/abs/2606.18206)

Provenance and scope: Stability and adaptive deep recurrence; convergence is distinct from answer correctness.

<a id="source_X04"></a>

**[X04] LoopD: Diffusion Drafting for Looped Language Models**

Wanqi Yang, Shiwei Liu. Date: 2026-12-02. Version: v1.

Evidence type: Research preprint. Reading level: Targeted full text: inference setup and limitations.

Primary source: [https://arxiv.org/abs/2612.03418](https://arxiv.org/abs/2612.03418)

Provenance and scope: Recent preprint on diffusion drafting; deployment gains depend on measured setup.

<a id="source_X05"></a>

**[X05] Looped Diffusion Transformer**

Yong Xien Chng et al. Date: 2026-09-30. Version: v1.

Evidence type: Research preprint. Reading level: Targeted full text: inference setup and limitations.

Primary source: [https://arxiv.org/abs/2609.40305](https://arxiv.org/abs/2609.40305)

Provenance and scope: Looping in diffusion Transformers is adjacent to autoregressive depth-recurrent language modeling.

<a id="source_X06"></a>

**[X06] LAST: Looped Audio Spectrogram Transformer**

Haider Al-Tahan et al. Date: 2026-10-01. Version: v1.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2610.01926](https://arxiv.org/abs/2610.01926)

Provenance and scope: Audio spectrogram application; not evidence of general language-model reasoning.

<a id="source_X07"></a>

**[X07] Test-Time Compute Scaling for ASR with Depth-Conditioned Looped Transformers**

Yacouba Kaloga et al. Date: 2026-06-03. Version: v2, 2026-06-15.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2606.04678](https://arxiv.org/abs/2606.04678)

Provenance and scope: Automatic speech-recognition application with depth conditioning.

<a id="source_X08"></a>

**[X08] Looped Actor: Depth-Recurrent Reasoning Models for Reinforcement Learning**

T. Konstantin Rusch et al. Date: 2026-09-29. Version: v1.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2609.37432](https://arxiv.org/abs/2609.37432)

Provenance and scope: Depth-recurrent policy reasoning in reinforcement learning.

<a id="source_X09"></a>

**[X09] LoopViT: Scaling Visual ARC with Looped Transformers**

Wen-Jie Shu et al. Date: 2026-02-02. Version: v1.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2602.02156](https://arxiv.org/abs/2602.02156)

Provenance and scope: Visual ARC application; task-specific evaluation.

<a id="source_X10"></a>

**[X10] Don’t Restart the Loop: Carrying State in Looped Diffusion Language Models**

Emmanouil Angelis et al. Date: 2026-12-15. Version: v1.

Evidence type: Research preprint. Reading level: Primary abstract.

Primary source: [https://arxiv.org/abs/2612.24815](https://arxiv.org/abs/2612.24815)

Provenance and scope: Recent preprint on carrying state between diffusion iterations.


### Discovery catalogs

<a id="source_S01"></a>

**[S01] ArminAzizi98/looped-lm-survey**

ArminAzizi98. Date: Publication date unspecified; accessed 2026-12-22. Version: Live repository.

Evidence type: Discovery catalog. Reading level: Catalog used for discovery.

Primary source: [https://github.com/ArminAzizi98/looped-lm-survey](https://github.com/ArminAzizi98/looped-lm-survey)

Provenance and scope: Discovery aid only; technical claims require the underlying primary source. Counts and completeness are not independently certified.

<a id="source_S02"></a>

**[S02] ngocdaobao/Awesome-Looped-Transformers**

ngocdaobao. Date: Publication date unspecified; accessed 2026-12-22. Version: Live repository.

Evidence type: Discovery catalog. Reading level: Catalog used for discovery.

Primary source: [https://github.com/ngocdaobao/Awesome-Looped-Transformers](https://github.com/ngocdaobao/Awesome-Looped-Transformers)

Provenance and scope: Discovery aid only; technical claims require the underlying primary source. Counts and completeness are not independently certified.

<a id="source_S03"></a>

**[S03] HJSang/awesome-looped-transformers**

HJSang. Date: Publication date unspecified; accessed 2026-12-22. Version: Live repository.

Evidence type: Discovery catalog. Reading level: Catalog used for discovery.

Primary source: [https://github.com/HJSang/awesome-looped-transformers](https://github.com/HJSang/awesome-looped-transformers)

Provenance and scope: Discovery aid only; technical claims require the underlying primary source. Counts and completeness are not independently certified.
