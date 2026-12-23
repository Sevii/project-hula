"""Drop-in directory for DeepSeek 4.1 Flash CUDA (.cu) and Triton (.py) kernels.

Each custom kernel lives in its own subfolder (e.g. `rmsnorm_gate/`, `pass2_attn/`)
and registers itself via `hula.kernels.register_custom_kernel(op_name, fn)` using
`torch.library.custom_op` + `register_autograd` so it stays compatible with
`torch.compile` and full autograd.

Before enabling any custom kernel in training, validate it with:
    uv run python -m hula.kernels.verify --op <op_name> --backend custom --sanitizer
"""
