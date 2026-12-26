"""
Train the 'gan-color' LoRA for Ink-Color using a Spectral-Norm PatchGAN Discriminator + mild L1.
The discriminator sees (Y, Cb, Cr) so it rejects BOTH greyscale/beige washout AND fake duotone filters,
forcing realistic, vibrant, semantically plausible anime coloring.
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
LORA_OUT = ROOT / "weights" / "gan-color-lora.pt"


class PatchDiscriminator(nn.Module):
    """Lightweight Spectral-Norm PatchGAN discriminator operating on (Y, Cb, Cr)."""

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


def train_gan_color(args: argparse.Namespace) -> None:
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
    print(f"Injected gan-color LoRA into {n_wrapped} Conv2d layers ({n_lora:,} trainable params, ~{n_lora*2/1024:.1f} KB FP16)")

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

        # --- 1. Update Discriminator (HingeGAN) ---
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

        # --- 2. Update Generator (gan-color LoRA only) ---
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_c = net.forward_chroma(luma)
            ycbcr_fake = torch.cat([luma, pred_c], dim=1)
            loss_adv = -disc(ycbcr_fake).mean()
            # Mild L1 + saturation-std matching so colors stay realistic & vivid
            loss_l1 = (pred_c - target_c).abs().mean()
            loss_std = (pred_c.std(dim=(2, 3)) - target_c.std(dim=(2, 3)) * 1.15).abs().mean()
            loss_g = 0.08 * loss_adv + 1.0 * loss_l1 + 0.6 * loss_std
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 1.0)
        opt_g.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            p_std = float(pred_c.std(dim=(2, 3)).mean().item())
            t_std = float(target_c.std(dim=(2, 3)).mean().item())
            print(
                f"step {step:4d}/{args.steps} | D={loss_d.item():.3f} | G={loss_g.item():.4f} "
                f"(adv={loss_adv.item():.3f}, l1={loss_l1.item():.4f}) | "
                f"std={p_std:.4f}/{t_std:.4f} | {time.time()-t0:.1f}s"
            )

    save_lora(
        net,
        Path(args.out),
        name="gan-color",
        rank=args.rank,
        alpha=args.alpha,
        meta=dict(steps=args.steps, params=n_lora),
    )
    print(f"Saved gan-color LoRA to {args.out} in {time.time()-t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description="Train gan-color LoRA with PatchGAN discriminator")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--out", type=str, default=str(LORA_OUT))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr-g", type=float, default=1.0e-3)
    p.add_argument("--lr-d", type=float, default=4.0e-4)
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_gan_color(args)


if __name__ == "__main__":
    main()
