"""Train the '-edge' LoRA for Ink-Color: per-part color separation across edges without global tinting."""
import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ink_color.lora import inject_lora, lora_parameters, save_lora
from ink_color.model import InkColor, rgb_to_ycbcr
from train import DEFAULT_DATA, augment_patch, load_images, seed_everything


ROOT = Path(__file__).resolve().parent
BASE_WEIGHTS = ROOT / "weights" / "ink-color-best.pt"
LORA_OUT = ROOT / "weights" / "edge-lora.pt"


def zero_centered_hue_invariant_loss(pred_c: torch.Tensor, target_c: torch.Tensor, n_angles: int = 12) -> torch.Tensor:
    """
    Hue-invariant loss on ZERO-CENTERED chroma (removes any global filter shortcut!)
    so the model must match relative per-part color differences across regions.
    """
    p = pred_c - pred_c.mean(dim=(2, 3), keepdim=True)
    t = (target_c - target_c.mean(dim=(2, 3), keepdim=True)) * 1.3
    cb, cr = t[:, 0:1], t[:, 1:2]
    losses = []
    for k in range(n_angles):
        ang = 2.0 * math.pi * (k / n_angles)
        c, s = math.cos(ang), math.sin(ang)
        rot = torch.cat([c * cb - s * cr, s * cb + c * cr], dim=1)
        losses.append((p - rot).abs().mean(dim=(1, 2, 3)))
    return torch.stack(losses, dim=0).amin(dim=0).mean()


def chroma_diversity_loss(pred_c: torch.Tensor, target_c: torch.Tensor) -> torch.Tensor:
    """Match spatial chroma standard deviation so different parts get distinct colors."""
    pred_std = pred_c.std(dim=(2, 3))
    targ_std = target_c.std(dim=(2, 3)) * 1.35
    return (pred_std - targ_std).abs().mean()


def edge_chroma_contrast_loss(pred_c: torch.Tensor, target_c: torch.Tensor, luma: torch.Tensor) -> torch.Tensor:
    """
    At luminance boundaries (linework / part edges), reward matching the chroma jump magnitude;
    inside flat regions (low |grad Y|), keep chroma clean and smooth.
    """
    dx_y = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs()
    dy_y = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs()

    dx_pc = (pred_c[:, :, :, 1:] - pred_c[:, :, :, :-1]).abs().sum(dim=1, keepdim=True)
    dy_pc = (pred_c[:, :, 1:, :] - pred_c[:, :, :-1, :]).abs().sum(dim=1, keepdim=True)
    dx_tc = (target_c[:, :, :, 1:] - target_c[:, :, :, :-1]).abs().sum(dim=1, keepdim=True) * 1.35
    dy_tc = (target_c[:, :, 1:, :] - target_c[:, :, :-1, :]).abs().sum(dim=1, keepdim=True) * 1.35

    # Edge mask (high where luminance changes sharply) vs flat mask
    edge_x = (dx_y * 8.0).clamp(0.0, 1.0)
    edge_y = (dy_y * 8.0).clamp(0.0, 1.0)
    flat_x = 1.0 - edge_x
    flat_y = 1.0 - edge_y

    jump_loss = 0.5 * (
        ((dx_pc - dx_tc).abs() * edge_x).mean() + ((dy_pc - dy_tc).abs() * edge_y).mean()
    )
    flat_loss = 0.5 * ((dx_pc * flat_x).mean() + (dy_pc * flat_y).mean())
    return jump_loss * 3.0 + flat_loss * 0.4


def train_edge_lora(args: argparse.Namespace) -> None:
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
    print(f"Injected -edge LoRA into {n_wrapped} Conv2d layers ({n_lora:,} trainable params, ~{n_lora*2/1024:.1f} KB FP16)")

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
            loss_parts = zero_centered_hue_invariant_loss(pred_c, target_c, n_angles=12)
            loss_div = chroma_diversity_loss(pred_c, target_c)
            loss_edge = edge_chroma_contrast_loss(pred_c, target_c, luma)
            # Mildly anchor global mean so it doesn't drift into a single-color wash
            loss_mean = (pred_c.mean(dim=(2, 3)) - target_c.mean(dim=(2, 3))).abs().mean()
            loss = loss_parts + 1.2 * loss_div + 1.0 * loss_edge + 0.25 * loss_mean

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            p_std = float(pred_c.std(dim=(2, 3)).mean().item())
            t_std = float(target_c.std(dim=(2, 3)).mean().item())
            print(
                f"step {step:4d}/{args.steps} | loss={loss.item():.4f} | "
                f"parts={loss_parts.item():.4f} | pred_std={p_std:.4f} (targ={t_std:.4f}) | {time.time()-t0:.1f}s"
            )

    save_lora(
        net,
        Path(args.out),
        name="-edge",
        rank=args.rank,
        alpha=args.alpha,
        meta=dict(steps=args.steps, params=n_lora),
    )
    print(f"Saved -edge LoRA to {args.out} in {time.time()-t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train -edge LoRA for Ink-Color")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--out", type=str, default=str(LORA_OUT))
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_edge_lora(args)


if __name__ == "__main__":
    main()
