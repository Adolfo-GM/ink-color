"""
Train the 'edge-rgb' LoRA for Ink-Color:
- ZERO penalty for which hue/color it chooses.
- Penalizes greyscale/muted pixels (pushes bold saturation).
- Enforces full RGB / balanced Cb & Cr diversity (anti-warm-wash: forces cool blues/cyans/greens
  alongside warm reds/yellows/magentas across different parts).
- Snaps color transitions cleanly to luminance/linework edges.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch

from ink_color.lora import inject_lora, lora_parameters, save_lora
from ink_color.model import InkColor, rgb_to_ycbcr
from train import DEFAULT_DATA, augment_patch, load_images, seed_everything


ROOT = Path(__file__).resolve().parent
BASE_WEIGHTS = ROOT / "weights" / "ink-color-best.pt"
LORA_OUT = ROOT / "weights" / "edge-rgb-lora.pt"


def anti_greyscale_loss(pred_c: torch.Tensor, luma: torch.Tensor, min_sat: float = 0.18) -> torch.Tensor:
    """Penalize muted/greyscale pixels on mid-tone regions (leaving pure white/black clean)."""
    # Mid-tone mask: 1.0 for luma in [0.12, 0.90], smoothly 0 near pure black/white
    mid_mask = ((luma - 0.05) * 10.0).clamp(0.0, 1.0) * ((0.96 - luma) * 12.0).clamp(0.0, 1.0)
    mag = torch.sqrt(pred_c.square().sum(dim=1, keepdim=True) + 1e-6)
    # Hinge loss: penalize whenever chroma magnitude < min_sat
    deficit = (min_sat - mag).clamp_min(0.0)
    return (deficit * mid_mask).mean()


def rgb_wheel_balance_loss(pred_c: torch.Tensor, target_std: float = 0.14) -> torch.Tensor:
    """
    Force full RGB spectrum usage across each image:
    1. Penalize global chroma mean toward 0 (kills uniform warm/pink/yellow filter wash!).
    2. Push BOTH Cb (blue-yellow) and Cr (red-green) spatial std toward target_std
       so cool and warm hues both appear strongly in different parts.
    """
    mean_drift = pred_c.mean(dim=(2, 3)).abs().mean()
    cb_std = pred_c[:, 0].std(dim=(1, 2))
    cr_std = pred_c[:, 1].std(dim=(1, 2))
    std_loss = (target_std - cb_std).clamp_min(0.0).mean() + (target_std - cr_std).clamp_min(0.0).mean()
    return mean_drift * 1.5 + std_loss * 2.0


def edge_snap_loss(pred_c: torch.Tensor, luma: torch.Tensor) -> torch.Tensor:
    """Encourage clean flat color inside regions and crisp color switches across linework edges."""
    dx_y = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs()
    dy_y = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs()

    dx_pc = (pred_c[:, :, :, 1:] - pred_c[:, :, :, :-1]).abs().sum(dim=1, keepdim=True)
    dy_pc = (pred_c[:, :, 1:, :] - pred_c[:, :, :-1, :]).abs().sum(dim=1, keepdim=True)

    edge_x = (dx_y * 10.0).clamp(0.0, 1.0)
    edge_y = (dy_y * 10.0).clamp(0.0, 1.0)
    flat_x = 1.0 - edge_x
    flat_y = 1.0 - edge_y

    # Inside flat regions: keep chroma smooth (no noisy speckles)
    flat_smooth = 0.5 * ((dx_pc * flat_x).mean() + (dy_pc * flat_y).mean())
    # Across strong edges: reward color jump up to 0.25
    edge_jump = 0.5 * (
        ((0.25 - dx_pc).clamp_min(0.0) * edge_x).mean()
        + ((0.25 - dy_pc).clamp_min(0.0) * edge_y).mean()
    )
    return flat_smooth * 1.2 + edge_jump * 0.8


def train_edge_rgb(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    images = load_images(Path(args.data))
    print(f"Loaded {len(images)} images from {args.data}")

    ck = torch.load(Path(args.base), map_location="cpu", weights_only=True)
    net = InkColor(**ck.get("config", {}))
    net.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    net = net.to(device)

    n_wrapped = inject_lora(net, rank=args.rank, alpha=args.alpha)
    net = net.to(device)
    params = lora_parameters(net)
    n_lora = sum(p.numel() for p in params)
    print(f"Injected edge-rgb LoRA into {n_wrapped} Conv2d layers ({n_lora:,} trainable params, ~{n_lora*2/1024:.1f} KB FP16)")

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
        luma = rgb_to_ycbcr(rgb)[:, 0:1]

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_c = net.forward_chroma(luma)
            loss_sat = anti_greyscale_loss(pred_c, luma, min_sat=0.18)
            loss_rgb = rgb_wheel_balance_loss(pred_c, target_std=0.14)
            loss_edge = edge_snap_loss(pred_c, luma)
            loss = 2.0 * loss_sat + 1.5 * loss_rgb + 1.0 * loss_edge

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            cb_s = float(pred_c[:, 0].std(dim=(1, 2)).mean().item())
            cr_s = float(pred_c[:, 1].std(dim=(1, 2)).mean().item())
            mag = float(torch.sqrt(pred_c.square().sum(dim=1) + 1e-6).mean().item())
            print(
                f"step {step:4d}/{args.steps} | loss={loss.item():.4f} | "
                f"cb_std={cb_s:.4f} cr_std={cr_s:.4f} | avg_chroma={mag:.4f} | {time.time()-t0:.1f}s"
            )

    save_lora(
        net,
        Path(args.out),
        name="edge-rgb",
        rank=args.rank,
        alpha=args.alpha,
        meta=dict(steps=args.steps, params=n_lora),
    )
    print(f"Saved edge-rgb LoRA to {args.out} in {time.time()-t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train edge-rgb LoRA for Ink-Color")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--out", type=str, default=str(LORA_OUT))
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--seed", type=int, default=303)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_edge_rgb(args)


if __name__ == "__main__":
    main()
