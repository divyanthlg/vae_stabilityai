"""
Pretrained VAE (AutoencoderKL) from Stable Diffusion / SDXL
============================================================
Encode images into latent space and decode them back.

Install:
    pip install diffusers torch torchvision accelerate pillow

Models you can use (swap in the `model_id` variable):
    - "stabilityai/sd-vae-ft-mse"          → SD 1.x VAE, fine-tuned for lower MSE
    - "stabilityai/sd-vae-ft-ema"          → SD 1.x VAE, fine-tuned with EMA
    - "stabilityai/sdxl-vae"               → SDXL VAE (best quality, larger)
    - "CompVis/stable-diffusion-v1-4"      → original SD 1.4 (subfolder="vae")
    - "stabilityai/stable-diffusion-2-1"   → SD 2.1 (subfolder="vae")

The SDXL VAE generally gives the best reconstruction quality.
"""

import torch
from diffusers import AutoencoderKL
from torchvision import transforms
from PIL import Image
import os


# ── Config ──────────────────────────────────────────────────────────────────
MODEL_ID = "stabilityai/sd-vae-ft-mse"  # Change to any model above
SUBFOLDER = None  # Set to "vae" if loading from a full SD pipeline model
IMAGE_PATH = "/home/divyanthlg/projects/orchard_navigation/vae_UCD/data/orchard_images/024076.png"  # Path to your input image
OUTPUT_PATH = "reconstructed.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# ── Load the pretrained VAE ─────────────────────────────────────────────────
print(f"Loading VAE from '{MODEL_ID}' ...")
vae = AutoencoderKL.from_pretrained(
    MODEL_ID,
    subfolder=SUBFOLDER,
    torch_dtype=DTYPE,
).to(DEVICE)
vae.eval()
print(f"VAE loaded on {DEVICE} ({DTYPE})\n")


# ── Preprocessing ───────────────────────────────────────────────────────────
# The VAE expects images as tensors in [-1, 1], sized as multiples of 8.
def load_image(path: str, size: int = 256) -> torch.Tensor:
    """Load an image and return a (1, 3, H, W) tensor in [-1, 1]."""
    img = Image.open(path).convert("RGB").resize((size, size))
    tensor = transforms.ToTensor()(img)          # [0, 1]
    tensor = tensor * 2.0 - 1.0                  # [-1, 1]
    return tensor.unsqueeze(0).to(DEVICE, dtype=DTYPE)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Convert a (1, 3, H, W) tensor in [-1, 1] back to a PIL Image."""
    tensor = tensor.squeeze(0).float().clamp(-1, 1)
    tensor = (tensor + 1.0) / 2.0               # [0, 1]
    return transforms.ToPILImage()(tensor.cpu())


# ── Encode ──────────────────────────────────────────────────────────────────
def encode(image_tensor: torch.Tensor) -> torch.Tensor:
    """Encode an image into the latent space. Returns latent (1, 4, H/8, W/8)."""
    with torch.no_grad():
        posterior = vae.encode(image_tensor).latent_dist
        # .sample() draws from the distribution; .mode() returns the mean
        latent = posterior.sample()
    # Scale by the VAE's scaling factor (important for compatibility)
    latent = latent * vae.config.scaling_factor
    return latent


# ── Decode ──────────────────────────────────────────────────────────────────
def decode(latent: torch.Tensor) -> torch.Tensor:
    """Decode a latent back into pixel space. Returns (1, 3, H, W) in [-1, 1]."""
    # Undo the scaling
    latent = latent / vae.config.scaling_factor
    with torch.no_grad():
        decoded = vae.decode(latent).sample
    return decoded


# ── Run ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.exists(IMAGE_PATH):
        # Create a dummy test image if none provided
        print(f"No image found at '{IMAGE_PATH}', creating a test pattern...")
        import numpy as np
        arr = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        Image.fromarray(arr).save(IMAGE_PATH)

    # Load
    image_tensor = load_image(IMAGE_PATH)
    print(f"Input shape:   {image_tensor.shape}")

    # Encode
    latent = encode(image_tensor)
    print(f"Latent shape:  {latent.shape}")
    print(f"Latent stats:  mean={latent.mean():.4f}, std={latent.std():.4f}")

    # Decode
    reconstructed = decode(latent)
    print(f"Output shape:  {reconstructed.shape}")

    # Save
    output_image = tensor_to_image(reconstructed)
    output_image.save(OUTPUT_PATH)
    print(f"\nReconstructed image saved to '{OUTPUT_PATH}'")

    # ── Bonus: inspect the latent space ─────────────────────────────────
    print("\n── Latent Space Info ──")
    print(f"  Compression ratio: {image_tensor.shape[-1]}x{image_tensor.shape[-1]} → "
          f"{latent.shape[-1]}x{latent.shape[-1]} (8x spatial downsampling)")
    print(f"  Channels: 3 (RGB) → {latent.shape[1]} (latent)")
    pixels = image_tensor.shape[-1] * image_tensor.shape[-2] * 3
    latents = latent.shape[-1] * latent.shape[-2] * latent.shape[1]
    print(f"  Data reduction: {pixels} values → {latents} values "
          f"({pixels / latents:.1f}x compression)")
