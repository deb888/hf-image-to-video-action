#!/usr/bin/env python3
"""Generate a short action video from a still photo using a Hugging Face Space.

Model/Space: Upsampler/wan-2-2-14b-image-to-video
  (Wan 2.2 14B image-to-video, Gradio Space, endpoint /generate_video)
  https://huggingface.co/spaces/Upsampler/wan-2-2-14b-image-to-video

Usage:
    export HF_TOKEN="hf_..."          # Hugging Face token (PRO account recommended)
    python generate_action_video.py --image photo.jpg --prompt "walks forward..." \
        --output action-video.mp4 --duration 5

The script uploads the image + prompt to the Space, waits for the
generation to finish, and saves the returned video locally.
No token value is ever written to a file or printed by this script.
"""

import argparse
import os
import shutil
import sys
import time

from gradio_client import Client, handle_file

SPACE_ID = "Upsampler/wan-2-2-14b-image-to-video"

DEFAULT_PROMPT = (
    "The same man from the photo, face exactly unchanged, no morphing, "
    "in his black leather jacket, walks confidently forward toward the "
    "camera through a rainy neon-lit city street at night, blue cinematic "
    "light, his coat and hair moving in the wind, rain falling around him, "
    "camera slowly pushing in, ultra-realistic action-movie style, "
    "strong visible motion."
)

DEFAULT_NEGATIVE_PROMPT = (
    "morphing face, face change, different face, distorted face, "
    "blurry face, low quality, static, still image, no motion, "
    "deformed hands, extra fingers, worst quality, JPEG artifacts"
)


def generate(image: str, prompt: str, output: str, duration: float = 5.0,
             steps: float = 8, seed: int = 7) -> str:
    """Run the Space and save the generated video to `output`. Returns output path."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Export your Hugging Face token first.")

    if not os.path.isfile(image):
        raise SystemExit(f"Image not found: {image}")

    client = Client(SPACE_ID, token=token, httpx_kwargs={"timeout": 300})
    print(f"Submitting job to {SPACE_ID} ...", flush=True)
    t0 = time.time()
    result = client.predict(
        input_image=handle_file(image),
        prompt=prompt,
        steps=steps,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        duration_seconds=duration,
        guidance_scale=1,
        guidance_scale_2=1,
        seed=seed,
        randomize_seed=False,
        end_image=None,
        api_name="/generate_video",
    )
    print(f"Done in {time.time() - t0:.1f}s", flush=True)

    # gradio_client returns (video_path, seed); download_files=True by default
    video_path = result[0] if isinstance(result, (list, tuple)) else result
    if not video_path or not os.path.isfile(video_path):
        raise SystemExit(f"Generation returned no video file: {result!r}")

    shutil.copyfile(video_path, output)
    print(f"Saved: {output} ({os.path.getsize(output) / 1_048_576:.2f} MB)")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Input photo (jpg/png)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Motion prompt")
    parser.add_argument("--output", default="action-video.mp4", help="Output .mp4 path")
    parser.add_argument("--duration", type=float, default=5.0, help="Clip length in seconds")
    parser.add_argument("--steps", type=float, default=8.0, help="Diffusion steps")
    parser.add_argument("--seed", type=int, default=7, help="Fixed seed (reproducible)")
    args = parser.parse_args()
    generate(args.image, args.prompt, args.output, args.duration, args.steps, args.seed)


if __name__ == "__main__":
    main()
