"""Ask Qwen to inspect a proposed delivery destination from its RGB context.

This observer supplies visual evidence to an agent. It does not move the robot,
authorize release or replace the reachable-surface and collision checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

QUESTION = (
    "A mobile robot must deliver a bottle to the writing desk in a bedroom. "
    "The pink outline marks a single proposed piece of furniture. "
    "Look at the object and the rest of the room. Is the marked object the requested writing desk? "
    "A = yes, a writing desk in a bedroom. B = no, another object or room. "
    "C = cannot verify this from the image; request another view. "
    "Reply with one letter: A, B, or C."
)
DECISIONS = ("desk", "other", "inspect")


def candidate_box(rgb, overlay):
    pixels = np.asarray(rgb, dtype=float)
    paint = 0.55 * pixels + 0.45 * np.array([30, 220, 60])
    saved = np.asarray(overlay, dtype=float)
    marked = np.linalg.norm(saved - paint, axis=2) + 10 < np.linalg.norm(saved - pixels, axis=2)
    mask = Image.fromarray((255 * marked).astype("uint8")).filter(ImageFilter.MedianFilter(3))
    return mask.getbbox()


def outline(rgb, box):
    view = rgb.convert("RGB").copy()
    ImageDraw.Draw(view).rectangle(box, outline=(247, 27, 144), width=3)
    return view


class DeskObserver:
    def __init__(self, checkpoint, device="cpu"):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(
            checkpoint, local_files_only=True, min_pixels=64 * 64, max_pixels=384 * 32 * 32
        )
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        ).eval().to(device)

    def select(self, image, question, letters):
        """Score visual choices in one forward pass using their answer tokens."""
        import torch

        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in letters]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("answer letters must map to individual tokens")
        content = [{"type": "image"}, {"type": "text", "text": question}]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            scores = self.model(**inputs, logits_to_keep=1).logits[0, -1, [tokens[0] for tokens in ids]].float()
        return int(scores.argmax()), scores.cpu().tolist()

    def inspect(self, rgb, box):
        choice, logits = self.select(outline(rgb, box), QUESTION, "ABC")
        return {"decision": DECISIONS[choice], "choice_logits": logits}


def remembered_view(episode, label="desk"):
    """Resolve the RGB and saved segmentation for the desk selected by the last skill."""
    statefile = episode / "state.npz"
    if not statefile.exists():
        return None
    with np.load(statefile, allow_pickle=False) as state:
        record = json.loads(str(state["memory"])).get(label)
    ledger = episode / "observations.jsonl"
    if not record or not ledger.is_file():
        return None
    with ledger.open() as stream:
        observations = [json.loads(line) for line in stream if line.strip()]
    matched = next((r for r in reversed(observations)
                    if r["label"] == "desk" and r["stamp"] == record["stamp"]), None)
    if matched is None:
        return None
    frame = matched["frame"]
    final_mask = next(r for r in reversed(observations) if r["frame"] == frame)
    if final_mask["label"] != "desk":
        return None
    view = episode / f"view-{frame:04d}.jpg"
    mask = episode / f"mask-{frame:04d}.jpg"
    if not view.is_file() or not mask.is_file():
        return None
    with Image.open(view) as raw:
        rgb = raw.convert("RGB")
    with Image.open(mask) as overlay:
        box = candidate_box(rgb, overlay.convert("RGB"))
    if not box:
        return None
    return rgb, box, {"frame": frame, "observation_stamp": matched["stamp"], "room_hint": matched["room_hint"]}


def read_desk_view(data, ep, observer=None):
    """Inspect the selected proposal; file and frame selection use only agent observations."""
    sample = remembered_view(Path(ep))
    if sample is None:
        return {"decision": "inspect", "reason": "no saved RGB and mask for the selected desk"}
    rgb, box, meta = sample
    if observer is None:
        observer = DeskObserver(Path(data) / "models/Qwen3-VL-8B-Instruct")
    return {**observer.inspect(rgb, box), **meta, "box": box}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rgb", type=Path)
    source.add_argument("--episode", type=Path, help="use the selected desk from the most recent saved skill state")
    parser.add_argument("--box", type=int, nargs=4, metavar=("L", "T", "R", "B"))
    parser.add_argument("--label", default="desk", help="optionally use the saved room-qualified desk label")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.episode:
        if args.box:
            parser.error("--episode resolves its own proposal box")
        sample = remembered_view(args.episode, args.label)
        if sample is None:
            print(json.dumps({"decision": "inspect", "reason": "no saved RGB and mask for the selected desk"}))
            return
        rgb, box, meta = sample
    else:
        if not args.box:
            parser.error("--rgb requires --box L T R B")
        rgb = Image.open(args.rgb).convert("RGB")
        box, meta = args.box, {}
    eye = DeskObserver(args.checkpoint, args.device)
    print(json.dumps({**eye.inspect(rgb, box), **meta, "box": box}))


if __name__ == "__main__":
    main()
