# Attribution

The four malamute panels in the introduction reproduce Figure 1 of *Classifier-Free Diffusion Guidance* by Jonathan Ho and Tim Salimans (2022). The class is the same in all four panels and guidance increases from left to right. [Original figure, page 1](https://arxiv.org/pdf/2207.12598#page=1)

The two-class branching geometry and the EDM noise schedule follow NVIDIA's EDM2 toy example from *Guiding a Diffusion Model with a Bad Version of Itself* by Tero Karras, Miika Aittala, Tuomas Kynkäänniemi, Jaakko Lehtinen, Timo Aila, and Samuli Laine (NeurIPS 2024).

Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved. Upstream commit: `4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc`. [Source](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/toy_example.py) · [Upstream license](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/LICENSE.txt) · [Paper](https://arxiv.org/abs/2406.02507)

`python/dataset.py` adapts `gt()` to NumPy, preserves its seeded means, full covariance matrices, and relative within-class weights, and exports Float64 parameters. The unconditional mixture uses equal class priors. `python/engine.py` uses the upstream power-law schedule and terminal Euler convention with analytical score queries and exact categorical Gaussian-mixture draws. The adaptation and derived datasets are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The complete license text is in [LICENSE](LICENSE).

Vendored dependencies retain their own licenses.

| Dependency | Version | License |
| --- | --- | --- |
| D3.js | 7.9.0 | [ISC](vendor/d3.LICENSE) |
| KaTeX | 0.16.22 | [MIT](vendor/katex/LICENSE) |
| Fraunces | Fontsource 5.2.8 | [SIL OFL 1.1](vendor/fraunces.LICENSE) |
| DM Sans | Fontsource 5.2.8 | [SIL OFL 1.1](vendor/dm-sans.LICENSE) |
