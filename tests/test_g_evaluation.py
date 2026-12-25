import math
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from src.evaluation import benchmark
from src.evaluation.segmentation import segmentation_metrics


class SegmentationTests(unittest.TestCase):
    def test_overlap(self):
        result = segmentation_metrics([[1, 1, 0]], [[0, 1, 1]])
        self.assertEqual(result, {"dice": 0.5, "iou": 1 / 3, "hd95": 1.0})

    def test_euclidean_distance(self):
        a = np.zeros((4, 5), dtype=bool)
        b = a.copy()
        a[0, 0] = b[3, 4] = True
        self.assertEqual(segmentation_metrics(a, b)["hd95"], 5)

    def test_pooled_percentile(self):
        a, b = [[1, 0, 1]], [[1, 0, 0]]
        for x, y in ((a, b), (b, a)):
            # Sorted distances [0, 0, 2] interpolate to 1.8.
            self.assertAlmostEqual(segmentation_metrics(x, y)["hd95"], 1.8)

    def test_identical_and_empty(self):
        for value in (0, 1):
            mask = np.full((5, 5), value)
            self.assertEqual(segmentation_metrics(mask, mask),
                             {"dice": 1, "iou": 1, "hd95": 0})
        for value in (0, 1):
            result = segmentation_metrics([[value]], [[1 - value]])
            self.assertEqual((result["dice"], result["iou"]), (0, 0))
            self.assertTrue(math.isnan(result["hd95"]))

    def test_invalid_masks(self):
        for bad in ([], [1], [[0.2]], [[np.nan]], [[1, 0]], [[[1]]]):
            with self.subTest(mask=bad), self.assertRaises(ValueError):
                segmentation_metrics(bad, [[1]])


class BenchmarkTests(unittest.TestCase):
    def test_cpu(self):
        infer = Mock()
        benchmark.warmup(infer, device="cpu")
        self.assertEqual(infer.call_count, 5)
        output, stats = benchmark.benchmark_inference(infer, device="cpu")
        self.assertEqual(infer.call_count, 6)
        self.assertIs(output, infer.return_value)
        self.assertGreaterEqual(stats["time_ms"], 0)
        self.assertTrue(math.isnan(stats["peak_memory_mb"]))

    def test_cuda_order(self):
        events = Mock()
        device = "cuda:1"
        events.clock.side_effect = [1, 1.125]
        events.cuda.max_memory_allocated.return_value = 3 * 1024 ** 2
        with patch.object(benchmark, "_cuda", return_value=events.cuda), \
                patch.object(benchmark, "perf_counter", events.clock):
            benchmark.warmup(events.infer, device=device, runs=1)
            _, stats = benchmark.benchmark_inference(events.infer, device=device)
        self.assertEqual(events.mock_calls, [
            call.infer(), call.cuda.synchronize(device),
            call.cuda.synchronize(device), call.cuda.reset_peak_memory_stats(device),
            call.clock(), call.infer(), call.cuda.synchronize(device), call.clock(),
            call.cuda.max_memory_allocated(device),
        ])
        self.assertEqual(stats, {"time_ms": 125, "peak_memory_mb": 3})

    def test_failure_propagates(self):
        with self.assertRaises(RuntimeError):
            benchmark.benchmark_inference(Mock(side_effect=RuntimeError), device="cpu")
