# AGENTS.md — `toy_nrc`

## 1. Collaboration Rules (IMPORTANT)
- **Strict Read-Only Mode**: After initial project setup (Step 1), **DO NOT create, modify, or delete any files** unless the user explicitly asks you to edit them. The user wants to implement everything themselves.
- **How to Help**: Provide explanations, architectural guidance, debugging tips, paper pointers, and code snippets **directly in the chat response**.
- **Scope**: Focus on deep learning, neural representations, Monte Carlo integration, and image/signal processing. Do **not** assume CUDA, Tensor Cores, OptiX, or `tiny-cuda-nn`.
- **Modern & Industry-Aligned Practices**: Prefer modern Python (3.12+) / PyTorch syntax, idioms, and engineering patterns aligned with real-world industry usage rather than legacy workarounds.
- **Comment Punctuation**: Write code comments in Chinese (technical terms may stay in English), using half-width ASCII punctuation with a space only after the punctuation (e.g., `说明, 细节: 示例.`).

## 2. Environment & Platform
- Platform: macOS on Apple Silicon (`arm64`).
- Compute backend: PyTorch (`mps` / `cpu`) and NumPy. Prioritize clean, readable tensorized implementations over low-level GPU kernel optimization.

## 3. Target Directory Layout (Knowledge-Based Modules)
```text
toy_nrc/
├── AGENTS.md
├── .gitignore
├── pyproject.toml              # (planned) dependencies & package config
├── assets/scenes/
│   ├── CornellBox-Original.obj # Public Domain McGuire/Williams College OBJ
│   └── CornellBox-Original.mtl
├── src/toy_nrc/
│   ├── __init__.py
│   ├── types.py                # Frozen dataclasses / contracts (Ray, Hit, PathSample, etc.)
│   ├── scene.py                # OBJ/MTL parsing, triangulation, AABB/BVH, light & camera
│   ├── bsdf.py                 # Lambertian & GGX/glossy BRDF, sampling, PDF, split-sum LUT
│   ├── integrator.py           # GT path tracing, NEE/MIS, training suffix sampling, NRC & Two-Level MC
│   ├── encodings.py            # Identity, Frequency, One-Blob, Multi-Resolution Hash Grid (PyTorch)
│   ├── cache.py                # NRC / NIRC MLP, reflectance factorization, EMA, relative L2 loss
│   ├── metrics.py              # Tone mapping, HDR I/O, PSNR/SSIM/FLIP-like, 2D FFT, bias/variance
│   └── pipeline.py             # Orchestration: GT generation, online train+render loop, ablations
├── scripts/
│   ├── render_gt.py
│   ├── train_nrc.py
│   └── compare.py
├── configs/                    # (planned) experiment presets
├── outputs/                    # (gitignored) rendered images, plots, logs
└── checkpoints/                # (gitignored) saved weights & cached GT buffers
```

## 4. Primary Scene Asset: `CornellBox-Original`
- Source: Williams College / McGuire Computer Graphics Archive (Guedis Cardenas & Morgan McGuire, 2011; Public Domain), based on Cornell University measured data.
- Geometry notes (important when writing `scene.py`):
  - Faces are **quads** (`f v1 v2 v3 v4`) that must be triangulated.
  - Uses **negative (relative) vertex indices** (including `f -12 -11 -10 -9` on `shortBox` bottom and `f -8 -7 -6 -5` on `tallBox` bottom).
  - Approximate bounds: `x ∈ [-1.02, 1.00]`, `y ∈ [0.00, 1.99]`, `z ∈ [-1.04, 0.99]`. Front opening faces `+Z`.
  - Inward-facing CCW winding (area light `light` at `y = 1.98` faces `-Y`).
  - Materials (`CornellBox-Original.mtl`): pure diffuse (`Ks = 0`) with measured albedos (red `leftWall`, green `rightWall`, white walls/boxes) and ceiling emitter `Ke = (17, 12, 4)`.
  - Suggested camera: position around `(0.0, 1.0, 3.2~3.8)` looking at `(0.0, 1.0, 0.0)`, up `(0, 1, 0)`.

## 5. NRC Implementation Roadmap (2021 → Frontier)
1. **Stage 0 — Reference Path Tracer**: Pure diffuse Cornell Box with NEE/MIS, producing low-spp noisy baselines and high-spp Ground Truth (`GT`).
2. **Stage 1 — Classic NRC (Müller et al., SIGGRAPH 2021)**:
   - Frequency / One-Blob encoding + small MLP.
   - Online self-training (recursive tail bootstrapping).
   - Relative L2 luminance loss + EMA weights.
   - Reflectance factorization (predict unmodulated/scattered radiance, multiply albedo at query).
3. **Stage 2 — Modern Spatial Encoding (Instant-NGP, Müller et al., SIGGRAPH 2022)**:
   - Pure-PyTorch Multi-Resolution Hash Grid encoding.
   - Ablation vs. Frequency / One-Blob on convergence speed, sharpness, and memory.
4. **Stage 3 — Frontier Extensions (2024–2025+)**:
   - **Neural Incident Radiance Cache (NIRC) & Two-Level Monte Carlo** (Dereviannykh et al., arXiv:2412.04634): split shading integral into cached integral + unbiased residual integral to reduce bias.
   - **Prefiltered Specular / Glossy Caching**: reflection-direction parameterization + roughness input + split-sum BRDF integration (test by enabling glossy/rough materials in `bsdf.py`).
   - **Dynamic Adaptation & Complex Lighting**: step-change light position/intensity recovery curves; optional photon-driven low-variance training targets.
   - **Image-Processing Evaluation**: HDR tone-mapped visual comparisons, PSNR/SSIM, perceptual error (FLIP-like), log-luminance error maps, and 2D FFT spectral error (bias vs. noise).
