---
title: AI Photo Studio
emoji: 📷
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Professional AI photo enhancement on CPU
---

# AI Professional Photo Studio · استوديو الصور الاحترافي

Upload one photo, press one button: real analysis, exposure and white-balance correction,
perspective and composition repair, detail recovery, optional AI super-resolution
(Real-ESRGAN), face restoration (GFPGAN), subject matting and AI object removal (LaMa).

Arabic + English UI with RTL support. Everything runs on CPU with open models:
no paid API, no card, no cloud credits.

Models used: YuNet (faces), U²-Net-p / MODNet (matting), Real-ESRGAN (upscaling),
GFPGAN v1.4 (face restoration), LaMa (inpainting), plus classical colour science and
OpenCV geometry written from scratch.

**Limits on the free CPU tier:** upscaling starts from at most 1.5 MP (2×) or 0.7 MP (4×);
generative relighting, AI colourisation and true outpainting are not available (they need a GPU model).

تم إنشاء السيستم بواسطة أحمد محمد · System created by Ahmed Mohamed
