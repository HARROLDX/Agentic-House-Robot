"""Localize a named visual target from raw RGB, or request another view."""
import json
import re


def target_prompt(label, size, noun="target"):
    return (
        f"Find the {label} in this image. "
        "Return a bounding box [left, top, right, bottom] with both axes normalized to 0 through 1000. "
        f"If the {noun} is not visible, reply NONE. "
        "Do not guess the location of an unseen object. Return only the box or NONE."
    )


def ground_target(observer, rgb, label, noun="target"):
    import torch

    prompt = target_prompt(label, rgb.size, noun)
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    question = observer.processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    inputs = observer.processor(text=[question], images=[rgb], return_tensors="pt").to(observer.model.device)
    with torch.inference_mode():
        ids = observer.model.generate(**inputs, max_new_tokens=45, do_sample=False)
    reply = observer.processor.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    grid = inputs.image_grid_thw[0].tolist()
    patch = observer.processor.image_processor.patch_size
    input_size = int(grid[2] * patch), int(grid[1] * patch)
    return parse_reply(reply, rgb.size, input_size)


def parse_reply(reply, camera_size, input_size):
    """Convert the normalized Qwen3-VL box to camera pixels."""
    meta = {"reply": reply, "input_size": list(input_size), "camera_size": list(camera_size)}
    if reply.upper().strip(". ") == "NONE":
        return {**meta, "choice": "inspect"}
    payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip(), flags=re.IGNORECASE)
    try:
        values = json.loads(payload)
    except (ValueError, TypeError):
        values = None
    if isinstance(values, list) and len(values) == 1 and isinstance(values[0], dict):
        values = values[0]
    if isinstance(values, dict):
        values = values.get("bbox_2d")
    if isinstance(values, list) and len(values) == 4 and all(type(v) in (float, int) for v in values):
        left, top, right, bottom = values
        width, height = 1000, 1000
        if 0 <= left < right <= width and 0 <= top < bottom <= height:
            w, h = camera_size
            return {**meta, "choice": "point", "model_box": values,
                    "box": [left / width * w, top / height * h, right / width * w, bottom / height * h]}
    return {**meta, "choice": "invalid"}
