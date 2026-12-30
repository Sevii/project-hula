# Nautilus-24M GPU timeout on popos

On December 30, 2026, **job 264 stopped after the NVIDIA watchdog detected a GPU stall**. CUDA returned error 702. The specific GPU operation that stalled remains unknown. The last verified recovery point is step 15,000.

The run used snapshot `20261230_011900_nautilus24_nextgen1b_1b`, an RTX 5070 Ti, driver 595.104.02 and PyTorch 2.14.1+cu130. Job 263 passed preflight. An earlier attempt with the same name, job 262, never started because its preflight failed an isolation assertion.

## Timeline

| Time (MST) | Evidence |
| --- | --- |
| 07:31:08 | Job 264 started training. |
| 10:47:41 | The trainer saved `ckpt_step_15000.pt` at 683,016,192 positions. |
| 11:08:03.719 | Step 15,790 reached 734,789,632 positions. Weighted loss was 2.0322 and gradient norm was 0.3185. |
| 11:08:16.635 | The kernel journal recorded a seven-second NVIDIA watchdog warning, followed by Xid 8 for Python PID 2251288 on PCI 01:00. |
| 11:08:18 | The queue recorded exit code 1 after CUDA returned 702 from `cuStreamSynchronize`. |

The last traceback frame is the [valid-token count](../../shared/optim.py#L110) after the [forward pass](../../models/mantis50/training.py#L223). Reading the scalar waits for pending GPU work. [PyTorch executes CUDA operations asynchronously](https://docs.pytorch.org/docs/2.14/notes/cuda.html#asynchronous-execution), so this frame cannot identify which kernel stalled. Logging every ten updates places the failure in steps 15,791–15,800.

All 1,604 logged samples had finite training losses and gradient norms. The last 20 temperatures were 66–70 °C and peak allocated memory held at 4,953 MiB. The driver reported zero thermal slowdown time and zero PCIe replays since reset. The journal showed no accompanying out-of-memory event. [Earlier watchdog stalls on the same host](mantis_prime_1b_cuda_timeout.md) affected other models. A shared runtime, driver or hardware issue remains plausible.

## Diagnostic checks

- The checkpoint passed archive validation and restored with the original manifest, optimizer, schedule and data loader. All 58 model tensors and 82 optimizer tensors checked were finite.
- CPU replay of steps 15,001–15,800 passed shape, token range and weight checks. All 79 overlapping log entries matched on cumulative positions, cycle depth and valid-token count.
- Under the GPU queue lock, all ten candidate batches passed BF16 forward and backward execution with the original custom kernels, scheduled depths and `CUDA_LAUNCH_BLOCKING=1`. Gradient norms ranged from 0.400 to 0.511. No new Xid appeared. Fixed step-15,000 weights and synchronous launches leave later model state and asynchronous timing untested.
- The diagnostics made no optimizer updates. No run files changed and training remained stopped.

## Recovery

[NVIDIA recommends restarting the application for Xid 8](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html). [CUDA error 702 requires a new process](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html). For a continuation, use the same snapshot and GPU queue with this trainer command.

```sh
python -m models.nautilus24.train \
  --run-name nautilus24_nextgen1b_1b_v1 \
  --resume-from runs/nautilus24/nautilus24_nextgen1b_1b_v1/ckpt_step_15000.pt
```

The [original queue job](../../queues/nautilus24_nextgen1b_1b.yaml) specifies a fresh run. The [resume path](../../models/kestrel25/recovery.py#L123) backs up interrupted logs and replays from the checkpoint. Of 4,837 remaining updates, 790 repeat work through the last logged point.
