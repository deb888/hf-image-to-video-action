# HF Image-to-Video Action Clips

Generate a short cinematic action video from a still photo, using a
Hugging Face Space image-to-video model — no local GPU needed.

## Model

- **Space:** [Upsampler/wan-2-2-14b-image-to-video](https://huggingface.co/spaces/Upsampler/wan-2-2-14b-image-to-video)
- **Model:** Wan 2.2 14B image-to-video (I2V)
- **Endpoint:** `/generate_video` via `gradio_client`
- **Inputs:** one image + a text prompt describing the motion
- **Output:** short MP4 clip (default 5 seconds)

The example clip in this repo was made from the owner's own photo with
this prompt:

> "The same man from the photo, face exactly unchanged, no morphing, in
> his black leather jacket, walks confidently forward through a rainy
> neon-lit city street at night, blue cinematic light, coat moving in the
> wind, camera slowly pushing in, ultra-realistic action-movie style."

A negative prompt blocks face morphing, distortion and low-quality output.

## Setup

```bash
pip install gradio_client
export HF_TOKEN="hf_..."   # your Hugging Face token (PRO recommended)
```

Never commit a token. The script only reads `HF_TOKEN` from the
environment and never prints or stores it.

## Run

```bash
python generate_action_video.py --image photo.jpg --prompt "walks forward through a rainy neon street" --output action-video.mp4 --duration 5
```

Options: `--duration` (seconds), `--steps` (diffusion steps, default 6),
`--seed` (default 42 for reproducible results).

## Notes

- Generation runs on the Space's hardware, so it can take a few minutes
  in the queue. The script waits for the result.
- Only use photos of yourself or photos you have the right to animate.
  Keep prompts safe: no violence, weapons, injury or gore.
