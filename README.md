# ink-color

Compact arbitrary-size greyscale-to-color model in PyTorch, built on the `ink` residual backbone. `ink-color` has **724,994 parameters** (1.45 MB in FP16), predicts chroma while retaining input luminance in YCbCr, supports any resolution and aspect ratio, and ships with 8 isolated toggleable LoRA adapters.

**We recommend either the base model or the GAN Color LoRA as your default.** Run without a flag for the base model or use `--gan-color` for GAN Color. Try the other seven adapters for more creative renderings.

![One grayscale eye, Ink-Color base colorization and the GAN Color adapter, with Ink-2 enlargement](examples/colorize_overview.png)

Iris-2 generated the source at 448 × 672 with upscaling disabled. We reduced it to 112 × 168 and cropped one eye. Ink-Color receives only the [32 × 24 grayscale crop](examples/eye-gray.png). Every color result shown here uses one **Ink-2 4× pass after colorization** to reach 128 × 96. The input is magnified for comparison. [Download the individual PNGs](examples/).

## LoRA Adapters

Every LoRA is stored as an isolated weight file (219-455 KB in FP16). When disabled, the base output is bit-for-bit identical.

![Ink-Color base and all eight adapters, each followed by Ink-2 at 4×](examples/lora_gallery.png)

| Flag | Weights | Description |
|---|---|---|
| (none) | `weights/ink-color-best.pt` | Base luminance-preserving colorizer (recommended) |
| `--gan-color` | `weights/gan-color-lora.pt` | PatchGAN natural anime colorization (recommended) |
| `--edge-color-creative` | `weights/edge-color-creative-lora.pt` | 4-color split-complementary palette across edges |
| `--ultra-color` | `weights/ultra-color-lora.pt` | Hue-free vivid saturation boost |
| `--edge` | `weights/edge-lora.pt` | Per-part edge-transition color separation |
| `--edge-vibrant` | `weights/edge-vibrant-lora.pt` | Higher-saturation per-part color separation |
| `--super-edge-vibrant` | `weights/super-edge-vibrant-lora.pt` | Maximum per-part anime color pop |
| `--edge-rgb` | `weights/edge-rgb-lora.pt` | Full-spectrum anti-greyscale pop-art duotone |
| `--edge-colorguesser` | `weights/edge-colorguesser-lora.pt` | PatchGAN combined with hue-free region guessing |

## Quickstart

For colorization alone, run the following from this repository.

```sh
python -m pip install -r requirements.txt
python colorize.py examples/eye-gray.png color.png
```

To reproduce the examples, clone [Ink-2](https://github.com/Adolfo-GM/ink-2) beside this repository. The optional `--ink-2` flag runs its upscaler after Ink-Color. You can also choose `2x` or supply another checkout with `--ink-2-dir /path/to/ink-2`.

```sh
git clone https://github.com/Adolfo-GM/ink-2.git ../ink-2
python colorize.py examples/eye-gray.png base.png --ink-2 4x --device cpu
python colorize.py examples/eye-gray.png gan.png --gan-color --ink-2 4x --device cpu
python colorize.py examples/eye-gray.png creative.png --edge-color-creative --ink-2 4x --device cpu
```

## Training

```sh
# Base model
python train.py --data /path/to/images --steps 1200 --batch 16 --patch 256

# Example LoRA trainers
python train_gan_color_lora.py --data /path/to/images --steps 400
python train_edge_color_creative_lora.py --data /path/to/images --steps 250
```

## License

Apache License 2.0. Copyright 2026 Adolfo GM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
