"""Measure an entire single-image method, including all sampling passes."""

from time import perf_counter


def _cuda(device):
    if str(device) == "cpu":
        return None
    import torch

    if torch.device(device).type != "cuda":
        raise ValueError("Expected a CPU or CUDA device")
    return torch.cuda


def warmup(infer, *, device, runs=5):
    """Run once per method/configuration on a representative input."""
    if runs < 0:
        raise ValueError("runs must be nonnegative")
    cuda = _cuda(device)
    for _ in range(runs):
        infer()
    if cuda is not None:
        cuda.synchronize(device)


def benchmark_inference(infer, *, device):
    """Return (original output, measurements) from one zero-argument call."""
    cuda = _cuda(device)
    if cuda is not None:
        cuda.synchronize(device)
        cuda.reset_peak_memory_stats(device)

    start = perf_counter()
    output = infer()
    if cuda is not None:
        cuda.synchronize(device)
    elapsed_ms = (perf_counter() - start) * 1000

    peak = float("nan")
    if cuda is not None:
        peak = cuda.max_memory_allocated(device) / (1024 ** 2)
    return output, {"time_ms": elapsed_ms, "peak_memory_mb": peak}
