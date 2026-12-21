# AI Professional Photo Studio · استوديو الصور الاحترافي

Upload one photo, press one button: real analysis, exposure and white-balance correction,
perspective and composition repair, detail recovery, optional AI super-resolution
(Real-ESRGAN), face restoration (GFPGAN), subject matting and AI object removal (MI-GAN / LaMa).

**Studio session mode (سيشن استوديو):** 13 looks — softbox, Rembrandt, butterfly, split,
high-key white, low-key, warm golden, corporate, editorial and more. Every preview is the
user's own photo rendered by the same engine. Each look builds a real backdrop (subject matte
+ optical disc-kernel defocus + background-only plate so no halo), modelled directional light
(azimuth/elevation ramp plus shape-from-shading modulation of the subject's own forms), and a
photographic retouch pass (skin, blemishes, shine, eyes, catchlight, hair rim).

Arabic + English UI with RTL support. Everything runs on CPU with open models:
no paid API, no card, no cloud credits.

Models used: YuNet (faces), U²-Net-p / MODNet (matting), Real-ESRGAN (upscaling),
MI-GAN + LaMa (object removal), plus classical colour science and OpenCV geometry written
from scratch.

**Honest limits on the free CPU tier** (all of these are also shown inside the app, in Arabic,
at the moment they happen):

- 0.1 CPU / 512 MB. The service sleeps after 15 minutes idle; the first request after that
  waits for a cold start.
- Upscaling starts from at most 1.5 MP (2×) or 0.7 MP (4×); larger inputs are pre-downscaled.
- Studio session work is capped at 3 MP, then scaled back to the original size.
- Face restoration (GFPGAN, ~1 GB peak) is not loaded on this tier; detail recovery falls back
  to Real-ESRGAN.
- Generative relighting, AI colourisation and true outpainting are not available: they need a
  GPU model. Lighting and defocus here are modelled on the photo, not generated.

تم إنشاء السيستم بواسطة أحمد محمد · System created by Ahmed Mohamed
