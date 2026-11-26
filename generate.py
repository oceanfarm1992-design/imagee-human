"""Generate images with IDKiro/sdxs-512-0.9 (one-step text-to-image, runs on CPU)."""
import argparse
import json
import os
import re
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

MODEL = "IDKiro/sdxs-512-0.9"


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
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "output"))
    args = ap.parse_args()

    prompts = parse_prompts(args.prompt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(os.cpu_count() or 4)
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cpu")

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
            name = f"{pi + 1:03d}-{k + 1:02d}-{slug(prompt)}.png"
            image.save(out / name)
            manifest.append({"file": name, "prompt": prompt, "seed": seed})
            print(f"saved {name} (seed {seed})")
            n += 1

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
