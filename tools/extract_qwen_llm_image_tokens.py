import gc
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# Compatibility for Qwen2.5-VL with the project's torch version.
if not hasattr(torch, "compiler"):
    class _CompilerCompat:
        @staticmethod
        def disable(*args, **kwargs):
            def decorator(fn):
                return fn
            return decorator

    torch.compiler = _CompilerCompat()

for _name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
    if not hasattr(torch, _name):
        setattr(torch, _name, torch.float16)

from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".webm", ".mov", ".m4v")
PROMPT = "Describe the salient human action, pose, objects, and scene in this video frame."
HIDDEN_LAYERS = (8, 16, 28)


def list_videos(video_root):
    return sorted(
        path for path in video_root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTS
    )


@torch.no_grad()
def infer_image_token_features(model, processor, pil_images, max_pixels):
    messages = [
        [{
            "role": "user",
            "content": [
                {"type": "image", "image": image, "max_pixels": max_pixels},
                {"type": "text", "text": PROMPT},
            ],
        }]
        for image in pil_images
    ]
    texts = [processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True) for message in messages]
    image_inputs, video_inputs = process_vision_info(messages)
    device = next(model.parameters()).device
    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    output = model(**inputs, output_hidden_states=True, return_dict=True)
    hidden_states = output.hidden_states
    last_layer_index = len(hidden_states) - 1
    if last_layer_index != HIDDEN_LAYERS[-1]:
        raise RuntimeError(
            f"Expected {HIDDEN_LAYERS[-1]} Qwen decoder layers, got {last_layer_index}."
        )
    image_token_id = model.config.image_token_id
    image_mask = inputs.input_ids.eq(image_token_id)

    pooled_by_layer = {}
    for layer_index in HIDDEN_LAYERS:
        pooled = []
        for hidden, mask in zip(hidden_states[layer_index], image_mask):
            if not mask.any():
                raise RuntimeError("Qwen input has no image tokens; cannot build frame semantics.")
            pooled.append(hidden[mask].mean(dim=0))
        pooled_by_layer[layer_index] = torch.stack(pooled).to(
            device="cpu", dtype=torch.float16
        )
    return pooled_by_layer


def main():
    video_root = Path(os.getenv(
        "THUMOS_VIDEO_ROOT",
        "/mnt/nvme1n1/zhouzhewen/OpenTAD-main/data/thumos-14/raw_data/video",
    ))
    save_root = Path(os.getenv(
        "QWEN_FEATURE_ROOT",
        "/mnt/nvme1n1/zhouzhewen/actionteller/qwen/data/thumos_hidden/frames_llm_image_tokens_layers_8_16_28",
    ))
    model_dir = os.getenv(
        "QWEN_MODEL_DIR",
        "/mnt/nvme1n1/zhouzhewen/actionteller/qwen/Qwen2.5-VL-7B-Instruct",
    )
    stride = int(os.getenv("QWEN_FRAME_STRIDE", "4"))
    qwen_batch = int(os.getenv("QWEN_BATCH_SIZE", "10"))
    max_pixels = int(os.getenv("QWEN_MAX_PIXELS", str(160 * 160)))
    video_limit = int(os.getenv("QWEN_VIDEO_LIMIT", "0"))

    save_root.mkdir(parents=True, exist_ok=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_dir)
    model.eval()

    videos = list_videos(video_root)
    if video_limit > 0:
        videos = videos[:video_limit]
    print(f"[INFO] found {len(videos)} videos; output={save_root}")

    for number, video in enumerate(videos, 1):
        output_dir = save_root / video.stem
        packed_path = output_dir / "packed.pt"
        if packed_path.exists():
            print(f"[SKIP] ({number}/{len(videos)}) {video.stem}")
            continue

        try:
            reader = cv2.VideoCapture(str(video))
            if not reader.isOpened():
                raise RuntimeError(f"OpenCV cannot open video: {video}")

            frame_count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count <= 0:
                raise RuntimeError(f"OpenCV reports no frames: {video}")

            features = {layer_index: [] for layer_index in HIDDEN_LAYERS}
            indices = []
            images, image_indices = [], []
            for frame_index in range(frame_count):
                ok, frame = reader.read()
                if not ok:
                    raise RuntimeError(f"OpenCV failed at frame {frame_index}: {video}")
                if frame_index % stride != 0:
                    continue

                images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                image_indices.append(frame_index)
                if len(images) == qwen_batch:
                    batch_features = infer_image_token_features(
                        model, processor, images, max_pixels
                    )
                    for layer_index in HIDDEN_LAYERS:
                        features[layer_index].append(batch_features[layer_index])
                    indices.append(torch.tensor(image_indices, dtype=torch.int32))
                    images, image_indices = [], []

            reader.release()
            if images:
                batch_features = infer_image_token_features(
                    model, processor, images, max_pixels
                )
                for layer_index in HIDDEN_LAYERS:
                    features[layer_index].append(batch_features[layer_index])
                indices.append(torch.tensor(image_indices, dtype=torch.int32))
            if not features[HIDDEN_LAYERS[-1]]:
                raise RuntimeError(f"No sampled frames: {video}")

            pooled_by_layer = {
                str(layer_index): torch.cat(features[layer_index], dim=0)
                for layer_index in HIDDEN_LAYERS
            }
            pooled_h28 = pooled_by_layer[str(HIDDEN_LAYERS[-1])]
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "video_name": video.stem,
                    "video_path": str(video),
                    "stride": stride,
                    "frame_idx": torch.cat(indices, dim=0),
                    # Keep the original key as the exact H28 compatibility path for experiment 08.
                    "pooled": pooled_h28,
                    "pooled_layers": pooled_by_layer,
                    "hidden_layers": list(HIDDEN_LAYERS),
                    "hidden_dim": pooled_h28.shape[-1],
                    "max_pixels": max_pixels,
                    "feature_type": "qwen2_5_vl_hidden_layers_8_16_28_image_token_mean",
                    "prompt": PROMPT,
                    "model_dir": model_dir,
                },
                packed_path,
            )
            layer_shapes = {
                layer_index: tuple(pooled_by_layer[str(layer_index)].shape)
                for layer_index in HIDDEN_LAYERS
            }
            print(f"[OK] ({number}/{len(videos)}) {video.stem} {layer_shapes}")
        except Exception as error:
            print(f"[ERR] ({number}/{len(videos)}) {video.name}: {error!r}")
            torch.cuda.empty_cache()
            gc.collect()


if __name__ == "__main__":
    main()
