# Mantis-Prime 1B GPU timeout investigation

**27 December 2026, Pop!_OS, queue jobs 95 and 96.** The NVIDIA watchdog reported GPU stalls twice during `mantis_prime_continue_1b_v1`. The first occurred in 12-cycle training and the second in mixed-depth cooldown. The trigger remains unresolved. The latest verified checkpoint is step **14,000**. Training remains stopped. Diagnostic replays have no effect on the recorded training results.

## Job 96 · Second timeout

| Time (MST) | Observation |
| --- | --- |
| 16:26:43 | The same snapshot resumed from step 11,000. Recovery saves changed from every 1,000 steps to every 250. The training recipe was unchanged. |
| 17:52:09.261 | Step 14,080 reached 892,731,392 positions. The last sampled batch used six cycles. Its unweighted loss was 1.7939, weighted loss was 1.9147 and gradient norm was 0.3312. |
| 17:52:19.834 | The NVIDIA kernel driver logged a seven-second watchdog warning, then Xid 8 for Python PID 1480864 on the same GPU at 17:52:19.862. |
| 17:52:21.119 | Job 96 exited with code 1. CUDA reported 702 from `cuStreamSynchronize` while [reading a scalar loss after backward](../../models/mantis50/training.py#L173). |

The exception surfaced one line later than in job 95. Reading the loss forces pending GPU work to complete. The traceback cannot identify which operation stalled. The log cadence narrows the failed update to 14,081–14,090. The exact depth, step and microbatch remain unknown.

All 311 training samples since the restart had finite losses and gradient norms. Peak allocation stayed at 12,452 MiB during cooldown. The last 20 samples were 75–77 °C with gradient norms of 0.241–0.497. The busiest expert held 4.3% of assignments at the last sample, down from 36.0% at the previous interruption. The kernel log shows no accompanying out-of-memory or PCIe error. The driver reported zero thermal slowdown time and no pending recovery action. These observations weaken the case for runaway gradients, expert imbalance or sustained memory pressure.

## Job 95 · First timeout

| Time (MST) | Observation |
| --- | --- |
| 15:31:42 | Step 11,000, the last saved raw checkpoint, reached 690,880,512 positions. |
| 15:32:55.138 | Step 11,040, the last logged update, reached 693,501,952 positions. Weighted loss was 2.1691 and gradient norm was 0.5473. |
| 15:33:00.922 | The kernel log recorded a seven-second NVIDIA watchdog warning and Xid 8 for Python PID 1436303. |
| 15:33:02.539 | The queue reported exit code 1. CUDA returned 702 from `cuMemcpyDtoHAsync_v2` during [backpropagation](../../models/mantis50/training.py#L172). |

Logs were emitted every ten updates. The exact failing update and microbatch are unknown. [NVIDIA's Xid catalog](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html) describes Xid 8 as a GPU stall and recommends restarting the application. [CUDA error 702](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html) requires a fresh process. Neither diagnostic identifies the responsible kernel.

## Evidence from the original run

- The last four ten-update intervals took 17.96–18.23 seconds. All 920 logged losses and gradient norms were finite.
- The 69 samples during 12-cycle training showed temperatures of 74–78 °C, a steady peak allocation of 12,262 MiB on a 16,303 MiB GPU and median throughput of 36,570 positions/s. There was no recorded out-of-memory error. The driver reported zero thermal slowdown time and zero PCIe replays since reset when checked.
- The busiest expert received 36.0% of assignments at step 11,040. That was within the 34.9–43.0% range seen at this depth. Routing imbalance deserves separate evaluation. There is no observed spike linking it to the timeout.

### Other watchdog events on this host

The archived kernel logs and the new incident account for four Xid 8 events from November 22 through this investigation. Times below are local.

| Date and time | Correlation |
| --- | --- |
| Dec 24, 17:09:57 | An aborted Trapdoor-24 pilot using Torch backends last wrote metrics seven seconds earlier. No matching Python traceback was available, so this association is tentative. |
| Dec 26, 22:09:05 | Kestrel-25 job 52 reported CUDA 702 during a forward pass. Its stack ended at a different synchronization point. A later pilot with revised load accounting and additional synchronization completed. |
| Dec 27, 15:33:00 | Prime job 95 reported CUDA 702 during the backward pass. |
| Dec 27, 17:52:19 | Prime job 96 reported CUDA 702 at the loss read following the backward pass. |

The same symptom across jobs warrants investigating the shared GPU, driver and execution paths. The history cannot distinguish a software fault from a hardware issue.

## Job 95 checks and replay

The diagnostics used the original snapshot `20261227_123012_mantis_prime_continue_1b_v1`, RTX 5070 Ti, driver 595.104.02 and PyTorch 2.14.1+cu130. The two GPU processes took the queue's GPU lock and read the original checkpoint. Neither process called the training logger or checkpoint writer.

1. **CPU restoration.** The checkpoint archive, manifest, row budget, data cursors, RNG, schedule and 96 optimizer states passed checks. Model and optimizer tensors were finite. Each of the next 52 batches had 32 rows of 2,048 positions, in-range input and target IDs, and finite nonnegative loss weights.
2. **GPU replay.** The original BF16 settings, custom kernels, 12 cycles and eight microbatches of four rows completed 52 updates. Median time after startup was 1.777 seconds, with a maximum of 1.898 seconds. The run reached 694,288,384 positions in memory. The four overlapping log points matched on valid-token counts. Weighted loss differed by at most 0.000312. GPU arithmetic and routing differed slightly, so this replay cannot exclude an intermittent or state-dependent fault.
3. **Backward profile.** A second process replayed through step 11,040 and profiled the first microbatch of 11,041. All 48 device-to-host copies and 48 stream synchronizations in this backward pass occurred under `GroupedMmBackward0` in the [routed expert path](../../models/trapdoor24/model.py#L374-L391). The longest recorded GPU operation took about 1.03 ms. This is a useful place to observe failures. [PyTorch's asynchronous execution](https://docs.pytorch.org/docs/2.14/notes/cuda.html#asynchronous-execution) allows earlier GPU failures to surface at a later synchronization point.

Neither replay generated another Xid. A separate `refcntRequestReference_IMPL` warning appeared during profiling. It was absent at the original failure. The driver reported no pending recovery action after the tests. The run directory retained its original files, sizes and modification times.

## Job 96 checks and replay

1. **Checkpoint and data.** The raw checkpoint at 887,488,512 positions passed archive, manifest, schedule and loader checks. Model weights, optimizer tensors and the EMA were finite. All 92 batches from 14,001 through 14,092 passed shape, token range and loss weight checks.
2. **Original training path.** A new process restored the saved optimizer, RNG, data cursors, schedule, routing biases and EMA. All 92 updates completed on the RTX 5070 Ti with the original BF16 and custom kernels. The EMA counter advanced from 1,334 to 1,426 in memory. All eight overlapping samples matched the original depth and valid-token count. The largest weighted loss difference was 0.000225. The replay took 1.441 seconds per update at the median after startup, with a maximum of 1.787 seconds. The original files were unchanged.
3. **Profile after the replay.** In the first microbatch of step 14,093, a 12-cycle backward pass included 48 stream synchronizations inside grouped matrix multiplication and one at the loss read. Between the last two, the profiler recorded 1,099 GPU activities over about 31 ms of host time. The six longest GPU operations were FlexAttention backward kernels at 0.76–0.82 ms each. This healthy trace shows the range of work that can report an error at the loss read. It cannot identify the kernel active at the time of the original stall.

4. **Synchronous check.** A separate process ran all ten candidate batches, 14,081–14,090, at their scheduled depths with `CUDA_LAUNCH_BLOCKING=1` and fixed step-14,000 weights. All forward and backward passes completed with finite loss and gradients. This isolates the inputs and kernel shapes from optimizer changes. Neither test produced a new Xid. The separate `refcntRequestReference_IMPL` warning recurred only during profiling.

## Recommended recovery

Start a fresh process with `--resume-from runs/mantis_prime/mantis_prime_continue_1b_v1/ckpt_step_14000.pt` and the same run name. The [recovery code](../../models/kestrel25/recovery.py#L123) backs up interrupted logs before replaying the unsaved tail. There are 1,717 updates left, including 80 updates through the last logged point. The [original queue manifest](../../queues/mantis_prime_continue_1b.yaml) starts from the 100M pilot and is unsuitable for this restart.

Keep the data, schedule and model settings unchanged. Record the step, microbatch, depth and training phase before GPU work, then record which phase finishes. On a further incident, preserve the kernel log timestamp, process ID and NVIDIA diagnostics. Use a bounded synchronous replay to localize a reproducible failure. If stalls continue across unrelated batches, compare the same workload on another GPU or driver before attributing the failure to a specific model kernel.
