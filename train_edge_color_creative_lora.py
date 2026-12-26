"""
Train the 'edge-color-creative' LoRA for Ink-Color:
1. Guesses a main dominant color (hue) for the image (hue-free: zero penalty for which main hue it picks).
2. Builds a harmonious 4-color split-complementary anime palette anchored to that main hue.
3. Assigns each edge-bounded object to its best-fitting color from that palette (flat inside edges,
   crisp switches across edges, balanced usage across all palette colors, pure white/black kept clean).
"""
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
LORA_OUT = ROOT / "weights" / "edge-color-creative-lora.pt"


def build_palette_from_main(pred_c: torch.Tensor, radius: float = 0.20) -> torch.Tensor:
    """
    From predicted chroma (B,2,H,W), infer each image's main hue angle theta_main
    (using the strongest-chroma direction) and construct a 4-color harmonious palette (B,4,2):
      - p0: Main color (theta_main, radius)
      - p1: Split-complement A (theta_main + 145 deg, radius * 0.95)
      - p2: Split-complement B (theta_main - 145 deg, radius * 0.90)
      - p3: Soft warm/neutral highlight (theta_main + 35 deg, radius * 0.35)
    """
    b = pred_c.shape[0]
    # Dominant vector weighted by chroma magnitude so neutral pixels don't dominate
    mag = torch.sqrt(pred_c.square().sum(dim=1, keepdim=True) + 1e-6)
    dom = (pred_c * mag).mean(dim=(2, 3))  # (B, 2)
    theta = torch.atan2(dom[:, 1], dom[:, 0]).detach()  # (B,) — hue choice is free!

    offsets = torch.tensor([0.0, 2.53, -2.53, 0.61], device=pred_c.device, dtype=pred_c.dtype)  # 0, +145, -145, +35 deg
    radii = torch.tensor([radius, radius * 0.95, radius * 0.90, radius * 0.35], device=pred_c.device, dtype=pred_c.dtype)

    angles = theta.unsqueeze(1) + offsets.unsqueeze(0)  # (B, 4)
    cb = torch.cos(angles) * radii.unsqueeze(0)
    cr = torch.sin(angles) * radii.unsqueeze(0)
    return torch.stack([cb, cr], dim=-1)  # (B, 4, 2)


def palette_object_loss(pred_c: torch.Tensor, luma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    1. Snap every non-white/non-black pixel toward its nearest color in the image's 4-color palette.
    2. Reward balanced usage across all 4 palette colors so distinct objects get distinct palette colors.
    3. Keep pure white/black backgrounds clean.
    """
    b, _, h, w = pred_c.shape
    palette = build_palette_from_main(pred_c, radius=0.20)  # (B, 4, 2)
    # Reshape pred_c to (B, H*W, 1, 2) and palette to (B, 1, 4, 2)
    pix = pred_c.permute(0, 2, 3, 1).reshape(b, h * w, 1, 2)
    pal = palette.unsqueeze(1)
    dists = torch.sqrt((pix - pal).square().sum(dim=-1) + 1e-6)  # (B, HW, 4)

    # Mid-tone mask (leave pure white/black clean)
    mid_mask = (((luma - 0.05) * 10.0).clamp(0.0, 1.0) * ((0.96 - luma) * 14.0).clamp(0.0, 1.0)).reshape(b, h * w)
    bg_mask = 1.0 - mid_mask

    # Nearest-palette-color snap loss
    min_dist = dists.amin(dim=-1)  # (B, HW)
    snap_loss = (min_dist * mid_mask).mean()

    # Keep pure white/black neutral
    bg_neutral = (pred_c.abs().sum(dim=1).reshape(b, h * w) * bg_mask).mean()

    # Soft assignment probabilities -> encourage using all 4 palette colors across objects
    probs = F.softmax(-dists * 18.0, dim=-1)  # (B, HW, 4)
    usage = (probs * mid_mask.unsqueeze(-1)).sum(dim=1) / (mid_mask.sum(dim=1, keepdim=True) + 1e-4)  # (B, 4)
    # Target at least ~15-25% usage per palette color (entropy / L1 to uniform 0.25)
    balance_loss = (usage - 0.25).abs().mean()

    return snap_loss + 0.8 * bg_neutral, balance_loss


def edge_lock_loss(pred_c: torch.Tensor, luma: torch.Tensor) -> torch.Tensor:
    """Keep color flat inside edge-bounded objects and crisp right at linework boundaries."""
    dx_y = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs()
    dy_y = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs()
    dx_c = (pred_c[:, :, :, 1:] - pred_c[:, :, :, :-1]).abs().sum(dim=1, keepdim=True)
    dy_c = (pred_c[:, :, 1:, :] - pred_c[:, :, :-1, :]).abs().sum(dim=1, keepdim=True)

    wx = torch.exp(-16.0 * dx_y)
    wy = torch.exp(-16.0 * dy_y)
    return 0.5 * ((dx_c * wx).mean() + (dy_c * wy).mean())


def train_creative(args: argparse.Namespace) -> None:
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
    print(f"Injected edge-color-creative LoRA into {n_wrapped} Conv2d layers ({n_lora:,} trainable params, ~{n_lora*2/1024:.1f} KB FP16)")

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    use_amp = device.type == "cuda"
    t0 = time.time()

    for step in range(1, args.steps + 1):
        net.train()
        prog = step / max(1, args.steps)
        lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        rgb = torch.stack([augment_patch(images[random.randrange(len(images))][1], args.patch, device) for _ in range(args.batch)], dim=0)
        luma = rgb_to_ycbcr(rgb)[:, 0:1]

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_c = net.forward_chroma(luma)
            loss_snap, loss_bal = palette_object_loss(pred_c, luma)
            loss_edge = edge_lock_loss(pred_c, luma)
            loss = 1.8 * loss_snap + 1.4 * loss_bal + 1.0 * loss_edge

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            mag = float(torch.sqrt(pred_c.square().sum(dim=1) + 1e-6).mean().item())
            print(
                f"step {step:4d}/{args.steps} | loss={loss.item():.4f} | "
                f"snap={loss_snap.item():.4f} bal={loss_bal.item():.4f} | chroma={mag:.4f} | {time.time()-t0:.1f}s"
            )

    save_lora(
        net,
        Path(args.out),
        name="edge-color-creative",
        rank=args.rank,
        alpha=args.alpha,
        meta=dict(steps=args.steps, params=n_lora),
    )
    print(f"Saved edge-color-creative LoRA to {args.out} in {time.time()-t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train edge-color-creative palette LoRA for Ink-Color")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--out", type=str, default=str(LORA_OUT))
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2.0e-3)
    p.add_argument("--seed", type=int, default=606)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_creative(args)


if __name__ == "__main__":
    main()
