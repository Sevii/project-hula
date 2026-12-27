"""Regression checks for fused Kestrel conditioning, including the BF16 projection / FP32 codes path."""

import unittest

import torch

from models.kestrel25.kernels.custom.film_swiglu import film_swiglu_custom
from models.kestrel25.kernels.reference import film_swiglu_ref


def _inputs(n: int, device: str, dtype: torch.dtype):
    gu = torch.randn(n, 1024, device=device, dtype=dtype)
    return (
        gu,
        torch.randn(n, 4, 8, 64, device=device).tanh(),
        torch.randn(n, 4, device=device),
        torch.linspace(-0.5, 0.75, 8, device=device),
        torch.linspace(0.7, -0.3, 8, device=device),
    )


class TestFilmSwiGLU(unittest.TestCase):
    def test_reference_accumulates_in_fp32(self):
        torch.manual_seed(73)
        inputs = _inputs(7, "cpu", torch.bfloat16)
        inputs = tuple(
            x.bfloat16().requires_grad_() if i < 2 else x.requires_grad_()
            for i, x in enumerate(inputs)
        )
        full = tuple(x.detach().float().requires_grad_() for x in inputs)
        y = film_swiglu_custom(*inputs[0].chunk(2, -1), *inputs[1:])
        expected = film_swiglu_ref(*full[0].chunk(2, -1), *full[1:])
        torch.testing.assert_close(y, expected.bfloat16(), rtol=0, atol=0)
        dy = torch.randn_like(y)
        for actual, ref in zip(
            torch.autograd.grad(y, inputs, dy),
            torch.autograd.grad(expected, full, dy.float()),
            strict=True,
        ):
            torch.testing.assert_close(actual, ref.to(actual.dtype), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_compiled_mixed_backward(self):
        torch.manual_seed(73)
        inputs = tuple(
            x.requires_grad_() for x in _inputs(8192, "cuda", torch.bfloat16)
        )

        def fused(gu, codes, prior, shift, scale):
            return film_swiglu_custom(*gu.chunk(2, -1), codes, prior, shift, scale)

        y = torch.compile(fused, fullgraph=True)(*inputs)
        expected = film_swiglu_ref(*inputs[0].chunk(2, -1), *inputs[1:])
        torch.testing.assert_close(y.float(), expected.float(), atol=2e-5, rtol=0.01)
        # A non-contiguous upstream gradient exercises the backward layout conversion.
        dy = torch.randn_like(inputs[0])[:, ::2]
        actual_grads = torch.autograd.grad(y, inputs, dy)
        ref_grads = torch.autograd.grad(expected, inputs, dy)
        for i, (actual, ref) in enumerate(zip(actual_grads, ref_grads, strict=True)):
            atol = 2e-3 if i >= 3 else 2e-5
            rtol = 0.01 if i == 0 else 1e-5
            torch.testing.assert_close(
                actual.float(), ref.float(), atol=atol, rtol=rtol
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    @torch.inference_mode()
    def test_graph_reads_updated_rows(self):
        gu, *rest = _inputs(32, "cuda", torch.bfloat16)
        args = (*gu.chunk(2, -1), *rest)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                film_swiglu_custom(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = film_swiglu_custom(*args)
        for _ in range(3):
            gu.normal_()
            graph.replay()
            torch.testing.assert_close(out, film_swiglu_custom(*args), atol=0, rtol=0)
