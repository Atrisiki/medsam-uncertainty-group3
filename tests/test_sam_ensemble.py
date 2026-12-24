"""CPU 接口回归测试。需要 A、C 的源码，无需数据、SAM 包或模型文件。"""
import hashlib
import io
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml
from torch import nn

from scripts import finetune_medsam as ft
from src.inference import sam_ensemble as ensemble


class Prompt(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, points, boxes, masks):
        self.box = boxes.clone()
        return boxes, self.bias

    def get_dense_pe(self):
        return self.bias


class Decoder(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(values, dtype=torch.float32).view(1, 1, 1, 2))

    def forward(self, **kwargs):
        assert kwargs["multimask_output"] is False
        return self.logits, None


def model(values=(0, 0)):
    sam = nn.Module()
    sam.image_encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(3, 1, 1))
    sam.prompt_encoder = Prompt()
    sam.mask_decoder = Decoder(values)
    return sam.eval()


class EnsembleTest(unittest.TestCase):
    image = torch.zeros(3, 1024, 1024)
    box = [1, 2, 300, 400]

    def test_original_resolution_then_sigmoid_and_population_variance(self):
        models = [model((-4, 0)), model(), model((0, 2))]
        out = ensemble.predict_sam_ensemble(models, self.image, self.box, (1, 3), threshold=0.5)
        probs = torch.tensor([[-4., -2., 0.], [0., 0., 0.], [0., 1., 2.]]).sigmoid().numpy()
        np.testing.assert_allclose(out["prob_map"], probs.mean(0, keepdims=True), rtol=1e-6)
        np.testing.assert_allclose(out["uncertainty_map"], probs.var(0, keepdims=True), rtol=1e-6)
        np.testing.assert_array_equal(out["pred_mask"], [[0, 0, 1]])
        self.assertEqual(out["pred_mask"].dtype, np.uint8)
        for key in ("prob_map", "uncertainty_map"):
            self.assertEqual(out[key].dtype, np.float32)
        for sam in models:
            self.assertEqual(sam.prompt_encoder.box.tolist(), [self.box])

    def test_config_and_tie(self):
        cfg = {"runtime": {"device": "cpu", "precision": "fp32"},
               "prediction": {"threshold": 0.5},
               "checkpoints": {f"seed{i}": f"{i}.pth" for i in (42, 43, 44)}}
        method = Path("configs/sam_ensemble.yaml").read_text(encoding="utf-8")
        with patch.object(Path, "read_text", side_effect=[yaml.safe_dump(cfg), method]), \
                patch.object(ensemble, "load_medsam", side_effect=[model() for _ in range(3)]) as loader:
            runner = ensemble.SAMEnsemble()
            result = runner(self.image, self.box, (2, 1))
            self.assertEqual(loader.call_count, 3)
            self.assertEqual([p.name for p in runner.checkpoints], ["42.pth", "43.pth", "44.pth"])
            self.assertTrue(result["pred_mask"].all())
            self.assertFalse(result["uncertainty_map"].any())
        cfg["checkpoints"]["seed44"] = "42.pth"
        with patch.object(Path, "read_text", side_effect=[yaml.safe_dump(cfg), method]):
            with self.assertRaises(ValueError):
                ensemble.SAMEnsemble()

    def test_freezing_and_best_epoch(self):
        sam = model()
        sample = SimpleNamespace(image=np.zeros((2, 3, 3), dtype=np.uint8),
                                 mask=np.ones((2, 3), dtype=np.uint8), original_size=(2, 3))
        items = ft.cache_inputs(sam, [sample], "cpu", False)
        cfg = dict(device="cpu", epochs=3, learning_rate=0.01, weight_decay=0.01,
                   validation_threshold=0.5)
        snapshots = []

        def score(net, *args):
            snapshots.append(net.mask_decoder.logits.detach().clone())
            return [0.8, 0.8, 0.7][len(snapshots) - 1]

        with patch.object(ft, "validate", side_effect=score):
            ft.fit(sam, items, items, cfg, 42, io.StringIO())
        self.assertTrue(torch.equal(sam.mask_decoder.logits, snapshots[0]))
        self.assertFalse(torch.equal(snapshots[0], snapshots[-1]))
        for name, p in sam.named_parameters():
            self.assertEqual(p.requires_grad, name.startswith("mask_decoder."))
            self.assertEqual(p.grad is not None, p.requires_grad)

    def test_validation_is_mean_of_images(self):
        box = torch.tensor([self.box])
        items = [(self.image, box, torch.ones(1, 2)), (self.image, box, torch.zeros(2, 3))]
        self.assertEqual(ft.validate(model(), items, "cpu", 0.5), 0.5)

    def test_export_full_best_model_and_checksum(self):
        sam = model((-3, 5))
        stream = io.BytesIO()

        def in_memory(mode):
            stream.seek(0)
            return nullcontext(stream)

        with patch.object(Path, "open", side_effect=in_memory):
            rows = ft.export(sam, [0.4, 0.8, 0.8], 43, Path("."))
        self.assertEqual([r[3] for r in rows], [0, 1, 0])
        self.assertEqual(rows[1][4], "medsam_etis_seed43.pth")
        self.assertEqual(rows[1][5], hashlib.sha256(stream.getvalue()).hexdigest())
        stream.seek(0)
        restored = model()
        restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
        self.assertTrue(torch.equal(restored.mask_decoder.logits, sam.mask_decoder.logits))

    def test_smoke_rejects_duplicate_predictions(self):
        sample = SimpleNamespace(image=np.zeros((2, 3, 3), dtype=np.uint8),
                                 mask=np.ones((2, 3), dtype=np.uint8),
                                 sample_id="synthetic", original_size=(2, 3))
        runner = SimpleNamespace(models=[model(), model((1, 1)), model((2, 2))],
                                 precision="fp32", checkpoint_ids=["seed42", "seed43", "seed44"])
        with patch("src.data.dataset.ETISDataset", return_value=[sample]):
            ensemble.check_members(runner, None, None)
            runner.models[1] = model()
            with self.assertRaises(ValueError):
                ensemble.check_members(runner, None, None)


if __name__ == "__main__":
    unittest.main()
