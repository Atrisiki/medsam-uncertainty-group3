"""F 的 CPU 测试，复用 C 的插值、sigmoid、熵和输出函数，无需数据或权重。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src.inference import prompt_voting as voting


BOX = [200, 300, 500, 650]
METHOD = Path(__file__).resolve().parents[1] / "configs/prompt_voting.yaml"


class SamplingTests(unittest.TestCase):
    def test_reproducible_per_sample(self):
        def sample(seed=42, name="etis-049"):
            return voting.sample_prompt_boxes(BOX, seed=seed, sample_id=name)

        boxes = sample()
        self.assertEqual(boxes.shape, (10, 4))
        self.assertEqual(boxes.dtype, np.float32)
        self.assertFalse(np.array_equal(boxes, sample(seed=43)))
        self.assertFalse(np.array_equal(boxes, sample(name="etis-147")))
        np.testing.assert_array_equal(boxes, sample())
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        scale = (boxes[:, 2:] - boxes[:, :2]) / [300, 350]
        self.assertTrue((abs(center - [350, 475]) <= 16).all())
        self.assertTrue((abs(scale - 1) <= 0.08).all())

    def test_clipping_preserves_positive_area(self):
        for box in ([0, 0, 1, 1], [1023, 1023, 1024, 1024], [0, 0, 1024, 1024]):
            boxes = voting.sample_prompt_boxes(torch.tensor([[box]]), sample_id="edge", seed=42)
            self.assertTrue(((boxes >= 0) & (boxes <= 1024)).all())
            self.assertTrue((boxes[:, :2] < boxes[:, 2:]).all())

    def test_invalid_box(self):
        for box in ([1, 1, 1, 3], [1, 1, 2, 1025], [0, np.nan, 4, 5], [BOX, BOX]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                voting.sample_prompt_boxes(box, sample_id="bad", seed=0)


class VotingTests(unittest.TestCase):
    def predict(self, logits, size, threshold=0.5):
        embedding = torch.zeros(1)
        with patch.object(voting, "encode_image", return_value=embedding) as encode, \
                patch.object(voting, "decode_logits", side_effect=logits) as decode:
            out = voting.predict_prompt_voting(
                torch.nn.Identity().eval(), torch.zeros(1), BOX, size,
                sample_id="case", seed=42, threshold=threshold,
            )
        encode.assert_called_once()
        self.assertEqual(decode.call_count, 10)
        self.assertTrue(all(call.args[1] is embedding for call in decode.call_args_list))
        expected = voting.sample_prompt_boxes(BOX, sample_id="case", seed=42)
        np.testing.assert_array_equal([c.args[2] for c in decode.call_args_list], expected)
        return out

    def test_hard_votes_tie_and_endpoints(self):
        # 第 0 到第 10 列分别获得 0 到 10 票。logit=0 必须计前景。
        counts = torch.arange(11).reshape(1, 1, 1, 11)
        logits = [torch.where(counts > i, 0., -10.) for i in range(10)]
        out = self.predict(logits, (1, 11))
        p = np.arange(11, dtype=np.float32)[None, :] / 10
        np.testing.assert_array_equal(out["prob_map"], p)
        np.testing.assert_array_equal(out["pred_mask"], p >= 0.5)
        u = out["uncertainty_map"]
        np.testing.assert_array_equal(u[0, [0, 10]], [0, 0])
        self.assertAlmostEqual(u[0, 5], np.log(2))
        np.testing.assert_array_equal(u, u[:, ::-1])
        expected = -p[:, 1:-1] * np.log(p[:, 1:-1]) - (1-p[:, 1:-1]) * np.log1p(-p[:, 1:-1])
        np.testing.assert_allclose(u[:, 1:-1], expected, atol=1e-7)
        self.assertEqual(out["pred_mask"].dtype, np.uint8)
        self.assertEqual(out["prob_map"].dtype, np.float32)
        self.assertEqual(u.dtype, np.float32)

    def test_resize_logits_before_sigmoid(self):
        # 第 3 个像素的 logit 为 0.25，若先 sigmoid 再插值则概率低于 0.5。
        logits = torch.tensor([[[[-1., 9.]]]])
        out = self.predict([logits] * 10, (1, 8))
        np.testing.assert_array_equal(out["prob_map"], [[0, 0, 1, 1, 1, 1, 1, 1]])

    def test_threshold_applies_twice(self):
        logits = [torch.tensor([[[[2., 2. if i < 6 else 0.]]]]) for i in range(10)]
        out = self.predict(logits, (1, 2), threshold=0.7)
        np.testing.assert_allclose(out["prob_map"], [[1, 0.6]])
        np.testing.assert_array_equal(out["pred_mask"], [[1, 0]])

    def test_nonfinite_probability(self):
        with self.assertRaises(ValueError):
            self.predict([torch.full((1, 1, 1, 1), float("nan"))] * 10, (1, 1))

    def test_runner_config(self):
        cfg = dict(seed=17, checkpoints=dict(seed42="weights.pth"),
                   methods=dict(prompt_voting=dict(checkpoint="seed42")),
                   prediction=dict(threshold=0.6), runtime=dict(device="cpu", precision="fp32"))
        with TemporaryDirectory() as tmp, patch.object(voting, "load_medsam") as load:
            path = Path(tmp) / "configs" / "experiment.yaml"
            path.parent.mkdir()
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            runner = voting.PromptVoting(path, METHOD)
            load.assert_called_once_with(Path(tmp).resolve() / "weights.pth", torch.device("cpu"),
                                         base_checkpoint=None)
            with patch.object(voting, "predict_prompt_voting") as predict:
                runner(None, BOX, (2, 3), sample_id="test")
                predict.assert_called_once_with(load.return_value, None, BOX, (2, 3),
                                                sample_id="test", seed=17, threshold=0.6,
                                                precision="fp32", settings=voting.PromptSettings())
            cfg["methods"]["prompt_voting"]["checkpoint"] = "seed43"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                voting.PromptVoting(path, METHOD)


if __name__ == "__main__":
    unittest.main()
