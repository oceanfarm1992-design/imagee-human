"""Generate images with IDKiro/sdxs-512-0.9 (one-step text-to-image, runs on CPU)."""
import argparse
import json
import os
import re
from pathlib import Path

import urllib.request

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

MODEL = "IDKiro/sdxs-512-0.9"
RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"
UPSCALERS = {
    2: f"{RELEASES}/v0.2.1/RealESRGAN_x2plus.pth",  # native 2x, ~4x faster than x4plus
    4: f"{RELEASES}/v0.1.0/RealESRGAN_x4plus.pth",  # used for 3x and 4x
}
UPSCALER_DIR = Path(os.path.expanduser("~/.cache/upscaler"))


def load_upscaler(scale: int):
    """Real-ESRGAN (AI upscaler), loaded through spandrel."""
    from spandrel import ImageModelDescriptor, ModelLoader

    url = UPSCALERS[2 if scale == 2 else 4]
    path = UPSCALER_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        UPSCALER_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name}")
        urllib.request.urlretrieve(url, path)
    model = ModelLoader().load_from_file(str(path))
    assert isinstance(model, ImageModelDescriptor)
    model.eval()
    return model


@torch.no_grad()
def upscale(model, image: Image.Image, scale: int) -> Image.Image:
    """Upscale with Real-ESRGAN, then resize to the requested scale if needed."""
    x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0)
    y = model(x).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    big = Image.fromarray((y * 255.0).round().astype(np.uint8))
    target = (image.width * scale, image.height * scale)
    if big.size != target:
        big = big.resize(target, Image.LANCZOS)
    return big


def parse_prompts(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.startswith("["):
        prompts = json.loads(raw)
    else:
        prompts = raw.splitlines()
    prompts = [p.strip() for p in prompts if p and p.strip()]
    if not prompts:
        raise SystemExit("No prompt given")
    return prompts


def parse_size(text: str) -> tuple[int, int] | None:
    text = text.strip().lower()
    if not text:
        return None
    w, h = re.split(r"[x*, ]+", text)
    return int(w), int(h)


def round8(v: float) -> int:
    return max(64, int(round(v / 8)) * 8)


def plan_size(target: tuple[int, int]) -> tuple[int, int, int]:
    """Pick a generation size near the model's native 512px with the target's shape,
    and the upscale factor needed to reach the target."""
    tw, th = target
    area = 512 * 512 * (1.0 if tw == th else 1.25)
    k = (area / (tw * th)) ** 0.5
    gw, gh = round8(tw * k), round8(th * k)
    # allow a small final resize (<=1.3x) so e.g. 1080p can use the fast 2x upscaler
    scale = next((s for s in (1, 2, 3, 4) if gw * s * 1.3 >= tw and gh * s * 1.3 >= th), 4)
    return gw, gh, scale


def fit(image: Image.Image, target: tuple[int, int]) -> Image.Image:
    """Center-crop to the target's aspect ratio, then resize to exactly the target."""
    tw, th = target
    w, h = image.size
    if w * th > h * tw:
        nw = round(h * tw / th)
        image = image.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    elif w * th < h * tw:
        nh = round(w * th / tw)
        image = image.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return image if image.size == target else image.resize(target, Image.LANCZOS)


def slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:50] or "image"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=os.environ.get("PROMPT", ""),
                    help="One prompt, several prompts one per line, or a JSON list")
    ap.add_argument("--count", type=int, default=int(os.environ.get("COUNT", "1") or 1),
                    help="Images per prompt")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "-1") or -1),
                    help="-1 = random")
    ap.add_argument("--width", type=int, default=int(os.environ.get("WIDTH", "512") or 512))
    ap.add_argument("--height", type=int, default=int(os.environ.get("HEIGHT", "512") or 512))
    ap.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "1") or 1))
    ap.add_argument("--upscale", type=int, default=int(os.environ.get("UPSCALE", "1") or 1),
                    choices=[1, 2, 3, 4], help="1 = off, 2 = 1024px, 4 = 2048px from 512")
    ap.add_argument("--size", default=os.environ.get("SIZE", ""),
                    help="Final size, e.g. 1920x1080. Picks generation size and upscale for you.")
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "output"))
    args = ap.parse_args()

    prompts = parse_prompts(args.prompt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    target = parse_size(args.size)
    if target:
        args.width, args.height, args.upscale = plan_size(target)
        print(f"size {target[0]}x{target[1]}: generate {args.width}x{args.height}, upscale {args.upscale}x")

    torch.set_num_threads(os.cpu_count() or 4)
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cpu")
    upscaler = load_upscaler(args.upscale) if args.upscale > 1 else None

    base_seed = args.seed if args.seed >= 0 else int.from_bytes(os.urandom(4), "little")
    manifest = []
    n = 0
    for pi, prompt in enumerate(prompts):
        for k in range(args.count):
            seed = base_seed + n
            gen = torch.Generator("cpu").manual_seed(seed)
            image = pipe(
                prompt,
                num_inference_steps=args.steps,
                guidance_scale=0,
                width=args.width,
                height=args.height,
                generator=gen,
            ).images[0]
            if upscaler is not None:
                image = upscale(upscaler, image, args.upscale)
            if target:
                image = fit(image, target)
            name = f"{pi + 1:03d}-{k + 1:02d}-{slug(prompt)}.png"
            image.save(out / name)
            manifest.append({"file": name, "prompt": prompt, "seed": seed,
                             "width": image.width, "height": image.height})
            print(f"saved {name} {image.width}x{image.height} (seed {seed})")
            n += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
