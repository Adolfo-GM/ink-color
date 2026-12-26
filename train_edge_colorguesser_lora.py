"""
Train the 'edge-colorguesser' LoRA for Ink-Color:
Combines PatchGAN realism (natural skin, pure white backgrounds, no global tint)
with bold hue-free per-part color commitment so hair, eyes, hats, and accents pop vividly.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import spectral_norm

from ink_color.lora import inject_lora, lora_parameters, save_lora
from ink_color.model import InkColor, rgb_to_ycbcr
from train import DEFAULT_DATA, augment_patch, load_images, seed_everything


ROOT = Path(__file__).resolve().parent
BASE_WEIGHTS = ROOT / "weights" / "ink-color-best.pt"
LORA_OUT = ROOT / "weights" / "edge-colorguesser-lora.pt"


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 3, base_c: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, base_c, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_c, base_c * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_c * 2, base_c * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_c * 4, base_c * 4, 4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_c * 4, 1, 4, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def zero_centered_hue_free_loss(pred_c: torch.Tensor, target_c: torch.Tensor, boost: float = 1.75, n_angles: int = 12) -> torch.Tensor:
    p = pred_c - pred_c.mean(dim=(2, 3), keepdim=True)
    t = ((target_c - target_c.mean(dim=(2, 3), keepdim=True)) * boost).clamp(-0.48, 0.48)
    cb, cr = t[:, 0:1], t[:, 1:2]
    losses = []
    for k in range(n_angles):
        ang = 2.0 * math.pi * (k / n_angles)
        c, s = math.cos(ang), math.sin(ang)
        rot = torch.cat([c * cb - s * cr, s * cb + c * cr], dim=1)
        losses.append((p - rot).abs().mean(dim=(1, 2, 3)))
    return torch.stack(losses, dim=0).amin(dim=0).mean()


def train_colorguesser(args: argparse.Namespace) -> None:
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
    g_params = lora_parameters(net)
    n_lora = sum(p.numel() for p in g_params)
    print(f"Injected edge-colorguesser LoRA into {n_wrapped} Conv2d layers ({n_lora:,} trainable params, ~{n_lora*2/1024:.1f} KB FP16)")

    disc = PatchDiscriminator(in_ch=3, base_c=64).to(device)
    opt_g = torch.optim.AdamW(g_params, lr=args.lr_g, betas=(0.5, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.99), weight_decay=1e-4)

    use_amp = device.type == "cuda"
    t0 = time.time()

    for step in range(1, args.steps + 1):
        net.train()
        disc.train()

        batch_list = [
            augment_patch(images[random.randrange(len(images))][1], args.patch, device)
            for _ in range(args.batch)
        ]
        rgb = torch.stack(batch_list, dim=0)
        ycbcr_real = rgb_to_ycbcr(rgb)
        luma = ycbcr_real[:, 0:1]
        target_c = ycbcr_real[:, 1:3]

        # 1. Discriminator step
        opt_d.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            with torch.no_grad():
                pred_c_det = net.forward_chroma(luma)
                ycbcr_fake_det = torch.cat([luma, pred_c_det], dim=1)
            d_real = disc(ycbcr_real)
            d_fake = disc(ycbcr_fake_det)
            loss_d = (1.0 - d_real).clamp_min(0.0).mean() + (1.0 + d_fake).clamp_min(0.0).mean()
        loss_d.backward()
        opt_d.step()

        # 2. Generator (edge-colorguesser LoRA) step
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_c = net.forward_chroma(luma)
            ycbcr_fake = torch.cat([luma, pred_c], dim=1)
            loss_adv = -disc(ycbcr_fake).mean()
            loss_hue_free = zero_centered_hue_free_loss(pred_c, target_c, boost=1.75, n_angles=12)
            loss_std = (pred_c.std(dim=(2, 3)) - (target_c.std(dim=(2, 3)) * 1.6).clamp(0.0, 0.35)).abs().mean()
            loss_l1 = (pred_c - target_c).abs().mean()
            loss_g = 0.12 * loss_adv + 0.8 * loss_hue_free + 0.9 * loss_std + 0.35 * loss_l1
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 1.0)
        opt_g.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            p_std = float(pred_c.std(dim=(2, 3)).mean().item())
            t_std = float(target_c.std(dim=(2, 3)).mean().item())
            print(
                f"step {step:4d}/{args.steps} | D={loss_d.item():.3f} | G={loss_g.item():.4f} | "
                f"std={p_std:.4f}/{t_std:.4f} | {time.time()-t0:.1f}s"
            )

    save_lora(
        net,
        Path(args.out),
        name="edge-colorguesser",
        rank=args.rank,
        alpha=args.alpha,
        meta=dict(steps=args.steps, params=n_lora),
    )
    print(f"Saved edge-colorguesser LoRA to {args.out} in {time.time()-t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train edge-colorguesser LoRA for Ink-Color")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--out", type=str, default=str(LORA_OUT))
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr-g", type=float, default=1.2e-3)
    p.add_argument("--lr-d", type=float, default=4.0e-4)
    p.add_argument("--seed", type=int, default=505)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_colorguesser(args)


if __name__ == "__main__":
    main()
