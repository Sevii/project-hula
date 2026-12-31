# Portia-28M GPU stalls on popos

On December 31, 2026, two Portia runs stopped with NVIDIA Xid 8 and CUDA 702. The trigger remains unknown. The best next experiment is to isolate the shared routed expert layer while keeping the same inputs, weights and precision. Both failures surfaced during or immediately after backpropagation.

## Recovery and evidence

The run `portia28_nextgen1b_1b_v1` used snapshot `20261230_232422_portia28_nextgen1b_1b`, an RTX 5070 Ti (SM 120), NVIDIA open driver 595.104.02 and PyTorch 2.14.1+cu130. Times are MST.

| Job | Last logged step | Positions | Xid 8 time | Where CUDA reported the timeout |
| --- | ---: | ---: | --- | --- |
| 309 | 14,670 | 661,389,312 | 02:10:15 | [Backward](../../models/mantis50/training.py#L261), device-to-host copy |
| 314 | 16,230 | 763,625,472 | 10:50:55 | [Loss read](../../models/mantis50/training.py#L262), stream synchronization |

The ten-step logging interval leaves two possible failure windows, 14,671–14,680 and 16,231–16,240. The watchdog's seven-second setting does not identify the duration of any individual kernel. [NVIDIA classifies Xid 8 as a GPU stall](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html). With [asynchronous execution](https://docs.pytorch.org/docs/2.14/notes/cuda.html#asynchronous-execution), earlier work may fail at a later synchronization.

- Both checkpoint archives passed integrity checks. All 72 model and 107 optimizer tensors checked at each recovery point were finite. The trainer restored the manifest, loader and schedule. Neither crash had an accompanying out-of-memory report. Peak allocated memory held at 7,321 MiB in both final 20-sample windows. The driver reported zero thermal slowdown time and zero PCIe replays when checked.
- At fixed step-14,000 weights, all ten candidate batches completed forward and backward on the original GPU. Job 314 then trained through the first failure window. Across the 70 overlapping samples, positions, cycles, valid-token counts, weighted losses and gradient norms matched job 309 exactly.
- CPU replay from step 16,000 checked 240 batches through 16,240. Shapes, input IDs, valid target IDs and token weights passed. All 24 overlapping records matched on positions, cycles and valid-token counts.
- Job 319 resumed at 748,552,192 positions using the original snapshot. The only training configuration override was `ckpt_every=250`, applied with `dataclasses.replace` after loading the resume config. The [trainer](../../models/mantis50/training.py#L659) saves at multiples of 250. Jobs 320–323 depend on successful completion in sequence.

Job 319 trained through the second failure window. All 24 overlapping samples matched job 314 exactly on weighted loss, gradient norm, positions, valid tokens and cycle depth. The step-16,250 archive passed integrity checks and restored on CPU at 764,936,192 positions with the 250-step interval saved in its configuration. This makes a repeatable failure on a particular input less likely. The reruns do not establish which kernel stalled.

## Cross-model evidence

The archived `/var/log/kern.log*` files contain ten Xid 8 events from December 24–31 on PCI 01:00. Nine coincide with GPU queue jobs that reported CUDA 702 and exited within six seconds. The driver reloaded on December 30 at 16:14, between the Nautilus and Portia incidents. The unassigned event was December 24 at 17:09:57.

| Date | GPU jobs in chronological order | Workloads |
| --- | --- | --- |
| Dec 26 | 52 | Kestrel-25 pilot |
| Dec 27 | 95, 96 | [Mantis-Prime continuation](mantis_prime_1b_cuda_timeout.md) |
| Dec 28 | 151, 177, 184 | Raptor maze training, Prime top-4 continuation and Stage 2 |
| Dec 30 | 264 | [Nautilus-24M pretraining](nautilus24_nextgen1b_1b_v1_cuda_timeout.md) |
| Dec 31 | 309, 314 | Portia-28M pretraining |

Job 184 reported the error inside the expert down projection. An earlier Prime profile placed all 48 device-to-host copies in one healthy backward pass under `GroupedMmBackward0`. Portia uses the same [routed expert implementation](../../models/trapdoor24/model.py#L437-L469). On this GPU and CUDA build, PyTorch 2.14.1's [dispatch conditions](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/GroupedBlas.cpp#L703-L723) select a [fallback that copies expert offsets to the CPU](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/GroupedMMUtils.h#L144-L183). Those waits can expose errors from earlier work. A traceback here alone cannot establish causation.

## How to isolate the cause

Run these experiments separately from production in the GPU queue. Keep the original snapshot and run directory intact. Use a fresh diagnostic output directory, record successful GPU-hours and steps as well as failures, and restart the process after a timeout.

1. **Localize the first failed operation.** Replay from 16,000 through 16,240 including optimizer updates and the validation at 16,023. Record step, microbatch, cycle depth, canvas phase, expert counts and the last completed GPU phase. Use a bounded buffer of CUDA events and host timestamps. Preserve the buffer and kernel log on error. On a short suspect interval, compare normal execution with `CUDA_LAUNCH_BLOCKING=1` and a targeted synchronization immediately before and after the suspect operation. Synchronous runs change timing and can hide a race.
2. **Test expert dispatch independently.** Capture one batch of sorted expert inputs, counts, weights and upstream gradients. Compare BF16 forward and backward with the original grouped operation and the per-expert linear path. Check outputs and gradients before stress testing. Include empty experts and highly skewed counts. The [backend selection](../../models/trapdoor24/model.py#L437) is independent of the custom kernel registry, so switching the registry to Torch alone will not bypass grouped multiplication.
3. **Isolate the remaining GPU paths.** If the error persists, change one factor per trial. Compare FlexAttention with the equivalent explicit mask, then the shared mHC kernels with their Torch implementations, then Portia canvas operations. Keep memory use within the same budget. Run [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) on the [Trapdoor](../../models/trapdoor24/kernels/verify.py) and [Portia](../../models/portia28/kernels/verify.py) microtests, starting with memcheck, then synccheck and racecheck. Extend failing tests to the captured shapes.
4. **Separate host and software effects.** If multiple implementations still stall, repeat the same workload on a second SM 120 GPU with matching software. Separately compare a different supported driver on the original host while holding PyTorch fixed. Compare faults per GPU-hour under comparable load. A single clean replay is weak evidence for an intermittent fault. Preserve local NVIDIA diagnostics and PCIe error counters before changing drivers or rebooting.
