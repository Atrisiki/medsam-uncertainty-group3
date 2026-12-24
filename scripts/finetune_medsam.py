"""E · 在 A 的 ETIS 划分上仅微调 MedSAM 掩膜解码器。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIELDS = ["seed", "epoch", "val_dice", "is_best", "checkpoint_id", "checkpoint_sha256"]


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(path):
    return (ROOT / Path(path).expanduser()).resolve()


def check_splits(train, val):
    for field in ("sample_id", "image_path", "mask_path", "sequence_id"):
        train_values = {getattr(r, field).casefold() for r in train.records}
        val_values = {getattr(r, field).casefold() for r in val.records}
        if (train_values & val_values) - {""}:
            raise ValueError(f"训练与验证清单存在重复的 {field}")


@torch.no_grad()
def cache_inputs(model, dataset, device, smoke):
    """冻结的图像编码结果保存在 CPU，使用 no_grad 以便解码器反向传播。"""
    from src.data.preprocess import mask_bbox, prepare_input, scale_bbox

    items = []
    for index in range(min(len(dataset), 2) if smoke else len(dataset)):
        sample = dataset[index]
        image = torch.from_numpy(prepare_input(sample.image))[None].to(device)
        embedding = model.image_encoder(image).cpu()
        box = scale_bbox(mask_bbox(sample.mask), sample.original_size)
        items.append((embedding, torch.from_numpy(box)[None], torch.from_numpy(sample.mask)))
    return items


def forward(model, item, device):
    from src.inference.common import restore_logits

    embedding, box, mask = item
    with torch.no_grad():
        sparse, dense = model.prompt_encoder(points=None, boxes=box.to(device), masks=None)
        pe = model.prompt_encoder.get_dense_pe()
    logits, _ = model.mask_decoder(
        image_embeddings=embedding.to(device), image_pe=pe,
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return restore_logits(logits, mask.shape), mask.to(device, dtype=torch.float32)


def train_epoch(model, items, device, optimizer, rng):
    model.mask_decoder.train()
    for index in rng.sample(range(len(items)), len(items)):
        optimizer.zero_grad(set_to_none=True)
        logits, gt = forward(model, items[index], device)
        prob = logits.sigmoid()
        dice = (2 * (prob * gt).sum() + 1) / (prob.sum() + gt.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logits, gt) + (1 - dice)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练损失非有限值")
        loss.backward()
        optimizer.step()


@torch.no_grad()
def validate(model, items, device, threshold):
    model.eval()
    scores = []
    for item in items:
        logits, gt = forward(model, item, device)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("验证 logit 非有限值")
        pred = logits.sigmoid() >= threshold
        denom = pred.sum() + gt.sum()
        scores.append((2 * (pred * gt).sum() / denom).item() if denom else 1.0)
    return math.fsum(scores) / len(scores)


def fit(model, train, val, cfg, seed, log):
    """保留最佳解码器的独立副本，平分时保留最早的轮次。"""
    model.eval().requires_grad_(False)
    model.mask_decoder.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        model.mask_decoder.parameters(), lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )
    rng = random.Random(seed)
    scores, best, best_state = [], -1.0, None
    for epoch in range(1, cfg["epochs"] + 1):
        train_epoch(model, train, cfg["device"], optimizer, rng)
        score = validate(model, val, cfg["device"], cfg["validation_threshold"])
        scores.append(score)
        print(f"seed={seed} epoch={epoch} val_dice={score:.8f}", file=log, flush=True)
        print(f"seed={seed} epoch={epoch} val_dice={score:.8f}", flush=True)
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.mask_decoder.state_dict().items()}
    model.mask_decoder.load_state_dict(best_state)
    return scores


def export(model, scores, seed, folder):
    name = f"medsam_etis_seed{seed}.pth"
    path = folder / name
    with path.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    checksum = digest(path)
    best_epoch = scores.index(max(scores)) + 1
    return [
        (seed, epoch, score, int(epoch == best_epoch),
         name if epoch == best_epoch else "", checksum if epoch == best_epoch else "")
        for epoch, score in enumerate(scores, 1)
    ]


def record_run(out, cfg, seeds, smoke):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

    device = torch.device(cfg["device"])
    record = {
        "command": sys.argv, "config": cfg, "run_seeds": seeds, "smoke": smoke,
        "git_commit": git("rev-parse", "HEAD").strip(), "git_status": git("status", "--short"),
        "python": sys.version, "platform": platform.platform(), "torch": str(torch.__version__),
        "numpy": np.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "sha256": {k: digest(resolve(cfg[k])) for k in ("base_checkpoint", "train_csv", "val_csv")},
    }
    (out / "summary/run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (out / "summary/changes.patch").write_text(git("diff", "HEAD", "--", "src", "scripts", "configs"),
                                                encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/finetune_medsam.yaml")
    parser.add_argument("--output", type=Path, required=True, help="仓库外的新运行目录")
    parser.add_argument("--seed", type=int, help="省略则按顺序训练全部三个种子")
    parser.add_argument("--base-checkpoint")
    parser.add_argument("--data-root")
    parser.add_argument("--device", choices=("cuda:0", "cpu"))
    parser.add_argument("--smoke", action="store_true", help="各取 train/val 前两项，训练一轮，不导出正式权重")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    for key in ("base_checkpoint", "data_root", "device"):
        if getattr(args, key):
            cfg[key] = getattr(args, key)
    if (cfg["seeds"] != [42, 43, 44] or cfg["frozen"] != ["image_encoder", "prompt_encoder"]
            or cfg["trainable"] != "mask_decoder" or cfg["optimizer"] != "AdamW"
            or cfg["batch_size"] != 1 or cfg["epochs"] < 1 or cfg["validation_threshold"] != 0.5):
        parser.error("请检查训练种子、冻结模块、优化器、批大小、轮次和阈值")
    if args.seed is not None and args.seed not in cfg["seeds"]:
        parser.error("种子须为 42、43 或 44")
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    if args.smoke:
        seeds, cfg["epochs"] = seeds[:1], 1
    device = cfg["device"]
    if device != "cpu":
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
        if device != "cuda:0" or not visible or "," in visible or torch.cuda.device_count() != 1:
            parser.error("先用 CUDA_VISIBLE_DEVICES 指定一张可用显卡，逻辑设备使用 cuda:0")
    out = args.output.expanduser().resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error("--output 必须是仓库外尚不存在的目录")
    base = resolve(cfg["base_checkpoint"])
    if digest(base, "md5") != cfg["base_md5"]:
        parser.error("初始权重与官方文件校验值不一致")

    from src.data.dataset import ETISDataset
    from src.inference.common import load_medsam

    train = ETISDataset(resolve(cfg["data_root"]), resolve(cfg["train_csv"]))
    val = ETISDataset(resolve(cfg["data_root"]), resolve(cfg["val_csv"]))
    check_splits(train, val)
    out.mkdir(parents=True, exist_ok=False)
    for subdir in ("logs", "summary", "checkpoints"):
        (out / subdir).mkdir()
    record_run(out, cfg, seeds, args.smoke)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cached = None
    csv_name = "smoke.csv" if args.smoke else "validation_dice.csv"
    with (out / "summary" / csv_name).open("x", newline="", encoding="utf-8") as table:
        writer = csv.writer(table, lineterminator="\n")
        writer.writerow(FIELDS)
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = load_medsam(base, device)
            if cached is None:
                cached = (cache_inputs(model, train, device, args.smoke),
                          cache_inputs(model, val, device, args.smoke))
            with (out / "logs" / f"seed{seed}.log").open("x", encoding="utf-8") as log:
                scores = fit(model, *cached, cfg, seed, log)
            if args.smoke:
                writer.writerow((seed, 1, scores[0], 1, "", ""))
            else:
                writer.writerows(export(model, scores, seed, out / "checkpoints"))
            table.flush()
            del model


if __name__ == "__main__":
    main()
