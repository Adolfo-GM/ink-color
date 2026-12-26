"""Train the 'ultra-color' LoRA for Ink-Color: vibrant, hue-free colorization without altering base weights."""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ink_color.lora import inject_lora, lora_parameters, save_lora
from ink_color.model import InkColor, rgb_to_ycbcr
from train import DEFAULT_DATA, augment_patch, load_images, seed_everything


ROOT = Path(__file__).resolve().parent
BASE_WEIGHTS = ROOT / "weights" / "ink-color-best.pt"
LORA_OUT = ROOT / "weights" / "ultra-color-lora.pt"


def hue_invariant_chroma_loss(pred_c: torch.Tensor, target_c: torch.Tensor, n_angles: int = 12) -> torch.Tensor:
    """
    Minimum L1 error over n_angles hue rotations of target chroma (scaled up for vibrancy).
    This preserves relative color harmony and region contrast while NEVER penalizing
    the model for committing to a different hue!
    """
    # Boost target chroma slightly so the LoRA learns vivid, confident colors
    target_vivid = (target_c * 1.35).clamp(-0.48, 0.48)
    cb, cr = target_vivid[:, 0:1], target_vivid[:, 1:2]
    losses = []
    for k in range(n_angles):
        ang = 2.0 * math.pi * (k / n_angles)
        c, s = math.cos(ang), math.sin(ang)
        rcb = c * cb - s * cr
        rcr = s * cb + c * cr
        rot = torch.cat([rcb, rcr], dim=1)
        # Per-sample L1 so each image in the batch can pick its own best hue rotation
        l1 = (pred_c - rot).abs().mean(dim=(1, 2, 3))
        losses.append(l1)
    best_per_sample = torch.stack(losses, dim=0).amin(dim=0)
    return best_per_sample.mean()


def edge_aware_chroma_smoothness(chroma: torch.Tensor, luma: torch.Tensor) -> torch.Tensor:
    """Keep colors smooth inside flat regions while snapping sharply to luminance edges."""
    dx_c = (chroma[:, :, :, 1:] - chroma[:, :, :, :-1]).abs()
    dy_c = (chroma[:, :, 1:, :] - chroma[:, :, :-1, :]).abs()
    dx_y = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs()
    dy_y = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs()
    wx = torch.exp(-15.0 * dx_y)
    wy = torch.exp(-15.0 * dy_y)
    return 0.5 * ((dx_c * wx).mean() + (dy_c * wy).mean())


def train_lora(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    images = load_images(Path(args.data))
    print(f"Loaded {len(images)} images from {args.data}")

    # Load frozen base Ink-Color weights
    ck = torch.load(Path(args.base), map_location="cpu", weights_only=True)
    net = InkColor(**ck.get("config", {}))
    net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    net = net.to(device)

    n_wrapped = inject_lora(net, rank=args.rank, alpha=args.alpha)
    net = net.to(device)
    params = lora_parameters(net)
    n_lora = sum(p.numel() for p in params)
    print(f"Injected ultra-color LoRA into {n_wrapped} Conv2d layers ({n_lora:,} trainable params, ~{n_lora*2/1024:.1f} KB FP16)")

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    use_amp = device.type == "cuda"
    t0 = time.time()

    for step in range(1, args.steps + 1):
        net.train()
        prog = step / max(1, args.steps)
        lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch_list = [
            augment_patch(images[random.randrange(len(images))][1], args.patch, device)
            for _ in range(args.batch)
        ]
        rgb = torch.stack(batch_list, dim=0)
        ycbcr = rgb_to_ycbcr(rgb)
        luma = ycbcr[:, 0:1]
        target_c = ycbcr[:, 1:3]

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_c = net.forward_chroma(luma)
            # 1. Hue-invariant vivid chroma loss (no penalty for guessing a different hue!)
            loss_hue_free = hue_invariant_chroma_loss(pred_c, target_c, n_angles=12)
            # 2. Chroma magnitude (saturation) matching with 1.35x vibrancy target
            pred_mag = torch.sqrt(pred_c.square().sum(dim=1, keepdim=True) + 1e-6)
            targ_mag = torch.sqrt(target_c.square().sum(dim=1, keepdim=True) + 1e-6) * 1.35
            loss_sat = (pred_mag - targ_mag.clamp(0.0, 0.45)).abs().mean()
            # 3. Edge-aware smoothness so colors stay clean inside anime regions
            loss_tv = edge_aware_chroma_smoothness(pred_c, luma)
            loss = loss_hue_free + 0.6 * loss_sat + 0.35 * loss_tv

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            avg_sat = float(pred_mag.mean().item())
            print(
                f"step {step:4d}/{args.steps} | loss={loss.item():.4f} | "
                f"hue_free={loss_hue_free.item():.4f} | avg_chroma={avg_sat:.4f} | {time.time()-t0:.1f}s"
            )

    save_lora(
        net,
        Path(args.out),
        name="ultra-color",
        rank=args.rank,
        alpha=args.alpha,
        meta=dict(steps=args.steps, params=n_lora),
    )
    print(f"Saved ultra-color LoRA to {args.out} in {time.time()-t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train ultra-color LoRA for Ink-Color")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--out", type=str, default=str(LORA_OUT))
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_lora(args)


if __name__ == "__main__":
    main()
