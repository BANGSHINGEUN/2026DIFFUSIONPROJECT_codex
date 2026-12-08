# Classifier-Free Guidance

**Why strong guidance can reduce diversity.** A static interactive article based on the full two-class, 2,032-component Autoguidance Gaussian mixture. The sampler uses exact analytical scores and a CPU Heun integrator. Canvas draws the particles, score vectors and heatmaps. D3 draws the density contours, axes and temporal charts. KaTeX renders the equations.

## Run or deploy

Run this from the checkout:

```sh
python3 -m http.server 3000
```

Open [http://localhost:3000/](http://localhost:3000/) in a current Chromium, Firefox, or Safari release with ES modules and `DecompressionStream` support. All data, scripts and fonts are included. Use an HTTP server so the browser can fetch modules and compressed assets.

For GitHub Pages, commit the project files, including `data/`, `vendor/` and `.nojekyll`, and push them to `main`. In **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, **main**, and **/ (root)**. After the Pages deployment succeeds, open the URL shown there. For this repository, the default project path would be `https://bangshingeun.github.io/2026DIFFUSIONPROJECT_codex/`. All asset paths are relative to support this prefix.

## Explore in five minutes

1. **Diversity.** Compare `w = 1` and `w = 8`. Select a branch to see where its reference particles landed with stronger guidance. **Trace a redirected particle** selects the same initial draw in the sampler as you change `w`. The strength chart shows the broader spread at moderate guidance and the subsequent concentration.
2. **Sampling.** The single plot switches between unconditional (`w = 0`), conditional (`w = 1`), and CFG flow. Reset to see the unit Gaussian with a 1σ circle and a centered viewport from −1.5 to +1.5 on each axis. **Sampling time** scrubs the trajectory and its noisy density contours. **Target noise** sets the smoothing that remains at the endpoint. The contours and density region use the same rasters at the effective noise, interpolated between stored levels and using the chosen target raster at the endpoint. **Full grid** draws the selected score fields at one CSS pixel per score unit. **Density region** samples inside the selected class’s orange 95% highest-density outline and refines the lattice as noise falls. Its length cutoff uses the coarser grid spacing so refinement preserves the display cutoff. The point probe still reports raw magnitudes, including hidden arrows. All arrows start at the grid point. At the probe, a pale dashed segment links the unconditional and CFG tips to show the added guidance when those three fields are visible. Drag a box to zoom, or use **Fit view** to restore the overview.
3. **Distributions.** At `w = 1`, compare JS divergence with the independent direct-GMM control range. Switch to `w = 4` and scrub from high noise to clean. The signed map shows where the actual sampling marginal over- or under-represents the implied tilt.
4. **Consistency.** Compare `w = 0`, `w = 1` and `w = 4`. Click either heatmap to read the exact score-derived value at that point. Switch between the normalized lecture residual and the density-weighted residual. The chart reports the tilted expectation of the absolute residual.

The guidance sliders select any integer from 0 to 8 and synchronize across the experiments. Each setting has its own precomputed trajectories and diagnostics. The sampler has 65 saved states and the distribution and consistency comparisons use a 33-state subset. At intermediate sampler frames those comparisons display the nearest saved frame and its own σ.

## Mathematics

With variance-time t = σ², component covariance is Σᵢ + tI. The conditional score averages the component gradients with Gaussian-mixture responsibilities. The unconditional density is the balanced mixture of classes A and B. The class-posterior gradient is G = sᶜ − sᵤ. CFG uses sᵤ + wG, the exact score of the normalized tilt p(x|c)^w p(x)^(1−w). In noise-standard-deviation time the reverse integration uses dx/dσ = −σ sCFG.

In Sampling, the target-noise preset σ<sub>target</sub> adds variance σ<sub>target</sub>² to both class mixtures. At time t, each score is evaluated using covariance Σᵢ + (σ<sub>target</sub>² + t)I. The endpoint retains the selected target smoothing as t reaches zero. The diversity and density experiments use σ<sub>target</sub> = 0. A branch trace switches the sampler to that preset so the selected path matches the reported statistics.

The sampler uses identical draws from N(0, I) at σ = 1 across weights. Each coordinate of the Gaussian prior has variance 1. The `w = 1` flow uses the exact conditional score, and recovery of the true class distribution requires a matching noisy class initialization in the continuous-time limit. The distribution experiment below uses matching initialization to study that distinction.

Above `w = 1`, the extra score is `(w − 1) ∇ log p(c | xₜ)`, and the fixed-noise tilt weights the conditional density by `p(c | xₜ)^(w − 1)`. The endpoint experiment groups the target tree into its trunk, the two first-fork stems and four subtrees. Each endpoint is assigned to the branch group or other class with the highest weighted clean density. The reported effective number of branches is `exp(−Σᵢ pᵢ log pᵢ)`, with shares normalized across target branch groups. Branch groups and sample counts affect the metric.

On the default Class A comparison, increasing `w` from 1 to 8 raises mean target-class posterior probability from **69.2% to 98.8%** at σ ≈ 0.351. The endpoint effective count falls from **5.63 to 3.08**, and **87.6%** of samples land in the two largest branch groups. All 458 baseline trunk endpoints move to other groups. At `w = 3`, the effective count instead reaches **6.87**, as moderate guidance redistributes the baseline's heavy trunk share more evenly.

The distribution experiment draws independent matched initializations from each tilt, using posterior-powered rejection above `w = 1` and direct mixture draws at 0 and 1. It then integrates the same ODE. The density panels use identically smoothed histograms and cell-averaged theoretical densities. JS uses unsmoothed masses on a 40 × 40 grid plus an overflow bin and measures divergence in nats.

In the heat setting, Lecture 6 slide 16's normalized residual is half of w(1−w) times M(x) − E[M], with M(x) = ‖G(x)‖² and the expectation taken under the tilt. `python/analysis.py` independently evaluates the lecture equation term by term using analytical variance derivatives and spatial Laplacians for both mixtures. The independent normalizer derivative is E[w ∂ₜ log p(x|c) + (1−w) ∂ₜ log p(x)]. The direct evaluator and the displayed residual share a finite quadrature domain. A nonzero instantaneous residual rules out agreement along the entire path. The actual endpoint difference is measured separately by the sampler experiment.

## Try the pretrained toy models

The NVIDIA EDM2 toy example provides a conditional Class A checkpoint and an unconditional Class AB checkpoint for the same two-dimensional coordinates. Use this pair to compare learned conditional sampling with learned CFG. This experiment can sit alongside the analytical one. The Fokker–Planck simplification above derives from conditional and unconditional densities that obey the heat equation. A learned density requires its own consistency check. [Official CFG example](https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/docs/toy-help.txt)

To generate a learned trajectory pair on CPU, prepare NVIDIA's EDM2 repository.

```sh
git clone https://github.com/NVlabs/edm2.git
cd edm2
git checkout 4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch numpy matplotlib click requests tqdm
```

Run this Python code from the EDM2 checkout. Pickle loading can execute code. Use the official NVIDIA checkpoints named below.

```python
import pickle

import numpy as np
import torch
from dnnlib.util import open_url
from toy_example import do_sample

base = "https://nvlabs-fi-cdn.nvidia.com/edm2/toy-example/"

def model(checkpoint):
    with open_url(base + checkpoint) as file:
        return pickle.load(file).cpu().eval().requires_grad_(False)

conditional = model("clsA-layers04-dim64/iter4096.pkl")
unconditional = model("clsAB-layers04-dim32/iter0512.pkl")
start = torch.randn(1200, 2, generator=torch.Generator().manual_seed(291))
for w in (1, 4):
    path = do_sample(conditional, start, guidance=w, gnet=unconditional,
                     sigma_max=1.0, num_steps=128)
    np.save(f"learned-A-{w}.npy", path.detach().numpy())
```

For a website version, export frames 0, 2, …, 128 from these `[129, 1200, 2]` arrays as Float32 assets and label them as learned trajectories. To show learned arrows too, export both models' `score(x, sigma)` at the plotted positions. NVIDIA's toy network evaluates log σ, so draw these score arrows at positive σ and keep the last integration step to σ = 0 as Euler. The site currently uses the analytical profiles.

## Reproduce the data and checks

Use Python 3.12, NumPy, SciPy and a Linux C++ compiler with OpenMP support (tested with GCC 14). The native batch kernel accelerates Float64 log-sum-exp and derivative evaluation while evaluating all mixture components. The Python/SciPy reference and JavaScript point queries use the same mathematical formulas.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python python/precompute.py --threads 4
python python/target_noise.py --threads 4
python python/validate.py --threads 4
```

For a small fixture pass e.g. `--depth 2 --steps 32 --samples 1000 --particles 256 --output .cache/fixture` to precompute. The full validation targets the shipped experiment. Each precompute writes the data profile, seeds, noise schedule, grid orientation and tolerances in `data/manifest.json`. Run `python python/diversity.py` to rebuild just the branch measurements from the saved sampling paths. Solver intermediates in `.cache/` let a repeated run reuse the expensive trajectories. Remove the relevant cache directory when modifying the model or solver. The published arrays are little-endian Float32 and store numerical states or grid values. Quadrature and metric calculations use Float64.

Run `python python/target_noise.py` after regenerating the main assets to rebuild the fixed target-noise profiles. Pass `--data PATH` to generate profiles for an alternate data directory.

The browser tests also exercise relative project paths using a static server. Install Playwright into the same virtual environment and use a Chromium executable or install Playwright's bundled Chromium.

```sh
python -m pip install playwright==1.62.0
python -m playwright install chromium
python tests/browser_smoke.py --url http://127.0.0.1:3000/
```

## Numerical profile and observed results

The shipped profile uses 1,200 display particles and 10,000 matched particles per class/strength, 128 scheduled steps with a final Euler update, and a 120 × 120 display raster. Integration grids refine near clean data. The residual mask and color clipping affect display only. The point inspector evaluates the raw signed residual with the precomputed global expectation. Section 2's 40 × 40 JS statistic depends on sample count and physical bin width. Each noise level has its own spatial extent, so the curve is a sequence of binned comparisons with changing physical resolution. Section 3's chart is an instantaneous expectation with units of inverse variance-time.

| Check | Observed result |
| --- | --- |
| Class A, w = 4 | With the matched initialization at σ = 1, JS was **0.00413 nats**. The final JS was **0.22837 nats** at σ = 0. |
| Distribution controls | The largest control deviation outside its six-seed direct-sampling range was **0.000752 nats**. The analytical upper bound on omitted tilted mass was **8.9e-12**. |
| Slide 16 check | Across **594** class/strength/frame combinations, the largest difference between the direct and simplified residual in the declared density region was **0.0817** per unit variance-time. The largest ratio of this error to the mean absolute residual was **0.0718%**. The maximum independently evaluated error at w = 0 or 1 was **3.16e-09**. |
| Solver refinement | Across five profiles, 128 versus 512 steps gave a worst-case endpoint RMS position difference of **0.000258** coordinate units. At 256 versus 512 steps this dropped to **0.0000803**. |
| Browser | Chromium passed desktop/mobile controls, guidance-slider synchronization, visible final-frame trajectories and JavaScript/Python score agreement. |

The direct check uses the region with density above 10⁻⁵ of its peak and an error budget of 10⁻⁵ plus 0.5% of the instantaneous mean absolute residual. The status identifies a nonzero residual when this mean exceeds both 10⁻⁵ and five times the measured weighted direct error. The independent direct check incorporates finite-domain quadrature error, which is largest near the clean endpoint. Exact w = 0 and 1 are theoretical controls.

On four CPU threads (AMD EPYC 7763, Linux), generating the original unit-variance profile took **692 s** and **744 MiB** peak RSS. The eighteen solver runs accounted for about **410 s**, including time shared with verification. The dataset including the target-noise presets occupies about **80 MiB**. The default sampler fetches **5.0 MiB** first, then loads about **3.6 MiB** for the default comparison near the viewport.

See [NOTICE.md](NOTICE.md) for data provenance and licenses. The mathematical background follows [Ho & Salimans](https://arxiv.org/abs/2207.12598), the [Autoguidance paper](https://arxiv.org/abs/2406.02507) and the course's Lecture 6 (slides 14–17).
