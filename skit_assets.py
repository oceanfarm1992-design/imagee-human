"""Generate Auto-Video-Flows skit reference images with this repo's model.

Reads Auto-Video-Flows' config/skit.json ("style", "cap_rule", "frame_rule") and one
niche file (config/niches/<niche>.json -> "skit" -> "cast" / "locations") and writes:

  <out>/characters/<cast_id>.png      full-body character sheet, plain background
  <out>/locations/<location_id>.png   empty background plate, no people, no text

Example:
  python skit_assets.py --skit ../Auto-Video-Flows/config/skit.json \
      --niche ../Auto-Video-Flows/config/niches/men_psychology.json \
      --out ../Auto-Video-Flows/assets/skit/men_psychology --only-missing

Note: SDXS is a one-step 512px model and cannot spell. The cap text from cap_rule is
put in the prompt, but the name on the cap will usually come out unreadable.
"""
import argparse
import json
import os
from pathlib import Path

SIZE = (1080, 1920)  # vertical 9:16


def text(value) -> str:
    """Config fields may be a string or a list of strings."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value if v)
    return str(value or "").strip()


def items(value, desc_keys=("look", "description", "desc", "prompt", "label", "name")):
    """Yield (id, entry) from a list of {"id": ...} dicts or an {id: entry} mapping."""
    if isinstance(value, dict):
        for key, entry in value.items():
            yield key, entry if isinstance(entry, dict) else {"description": entry}
    else:
        for entry in value or []:
            if isinstance(entry, str):
                yield entry, {"description": entry.replace("_", " ")}
            else:
                yield entry["id"], entry


def describe(entry: dict, keys) -> str:
    return next((text(entry[k]) for k in keys if entry.get(k)), "")


def character_prompt(skit: dict, member: dict, cid: str) -> str:
    label = text(member.get("label") or cid).upper()
    cap = text(skit.get("cap_rule")) or "wears a baseball cap with their NAME printed in white capitals"
    cap = cap.replace("their NAME", f"the name {label}").replace("NAME", label)
    parts = [
        text(skit.get("style")) or "flat 2D adult-sitcom cartoon, thick black outlines",
        f"full-body character design sheet of one character, {describe(member, ('look', 'description'))}",
        f"{cap}, baseball cap with the text \"{label}\" in white capital letters",
        "standing, front view, whole body visible head to shoes, centered",
        "plain flat light grey background, nothing else",
        text(skit.get("frame_rule")) or "vertical 9:16",
    ]
    return ", ".join(p for p in parts if p)


def location_prompt(skit: dict, loc: dict, lid: str) -> str:
    what = describe(loc, ("look", "description", "desc", "prompt", "label", "name")) or lid.replace("_", " ")
    parts = [
        text(skit.get("style")) or "flat 2D adult-sitcom cartoon, thick black outlines",
        f"empty background plate of {what}",
        "no people, no characters, empty scene, no text, no letters, no signs",
        text(skit.get("frame_rule")) or "vertical 9:16",
    ]
    return ", ".join(p for p in parts if p)


def jobs(skit: dict, niche: dict, out: Path):
    section = niche.get("skit", niche)
    for cid, member in items(section.get("cast")):
        yield out / "characters" / f"{cid}.png", character_prompt(skit, member, cid)
    for lid, loc in items(section.get("locations")):
        yield out / "locations" / f"{lid}.png", location_prompt(skit, loc, lid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skit", required=True, help="Auto-Video-Flows config/skit.json")
    ap.add_argument("--niche", required=True, help="Auto-Video-Flows config/niches/<niche>.json")
    ap.add_argument("--out", required=True, help="assets/skit/<niche>")
    ap.add_argument("--only-missing", action="store_true", help="skip files that already exist")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dry-run", action="store_true", help="print prompts only")
    args = ap.parse_args()

    skit = json.loads(Path(args.skit).read_text(encoding="utf-8"))
    niche = json.loads(Path(args.niche).read_text(encoding="utf-8"))
    todo = [(p, prompt) for p, prompt in jobs(skit, niche, Path(args.out))
            if not (args.only_missing and p.exists())]
    if not todo:
        print("nothing to do")
        return
    if args.dry_run:
        for path, prompt in todo:
            print(f"{path}\n  {prompt}")
        return

    import torch
    from diffusers import StableDiffusionPipeline

    from generate import MODEL, fit, load_upscaler, plan_size, upscale

    width, height, scale = plan_size(SIZE)
    torch.set_num_threads(os.cpu_count() or 4)
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    upscaler = load_upscaler(scale) if scale > 1 else None

    manifest = []
    for i, (path, prompt) in enumerate(todo):
        gen = torch.Generator("cpu").manual_seed(args.seed + i)
        image = pipe(prompt, num_inference_steps=1, guidance_scale=0,
                     width=width, height=height, generator=gen).images[0]
        if upscaler is not None:
            image = upscale(upscaler, image, scale)
        image = fit(image, SIZE)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        manifest.append({"file": str(path), "prompt": prompt, "seed": args.seed + i})
        print(f"saved {path}")
    (Path(args.out) / "imagee_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
