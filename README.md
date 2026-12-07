# Classifier-Free Guidance

**From score fields to sampling distributions.** A static interactive article based on the full two-class, 2,032-component Autoguidance Gaussian mixture. The sampler uses exact analytical scores and a CPU Heun integrator. Canvas draws the particles, score vectors and heatmaps. D3 draws the density contours, axes and temporal charts. KaTeX renders the equations.

## Run or deploy

Run this from the checkout:

```sh
python3 -m http.server 3000
```

Open [http://localhost:3000/](http://localhost:3000/) in a current Chromium, Firefox, or Safari release with ES modules and `DecompressionStream` support. All data, scripts and fonts are included. Use an HTTP server so the browser can fetch modules and compressed assets.

For GitHub Pages, commit the project files, including `data/`, `vendor/` and `.nojekyll`, and push them to `main`. In **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, **main**, and **/ (root)**. After the Pages deployment succeeds, open the URL shown there. For this repository, the default project path would be `https://bangshingeun.github.io/2026DIFFUSIONPROJECT_codex/`. All asset paths are relative to support this prefix.

## Explore in five minutes

1. **Sampling.** Reset and play the explorer, then jump to the final frame. Compare the exact conditional reference at `w = 1` against the flow at `w = 4`. The contours show the true class densities at each noise level. Auto zoom fits the central 98% of the particle coordinates along each axis from both runs, so the noise cloud and the tree fill comparable portions of the view. Both panels use the same physical axes at each frame. Turn on individual arrow layers and click or keyboard-select a particle to inspect the raw vectors. The 31 px display cap applies to the longest arrows, and trails connect saved states.
2. **Distributions.** At `w = 1`, compare JS divergence with the independent direct-GMM control range. Switch to `w = 4` and scrub from high noise to clean. The signed map shows where the actual sampling marginal over- or under-represents the implied tilt.
3. **Consistency.** Compare `w = 0`, `w = 1` and `w = 4`. Click either heatmap to read the exact score-derived value at that point. Switch between the normalized lecture residual and the density-weighted residual. The chart reports the tilted expectation of the absolute residual.

The class and strength controls are shared. The sampler has 65 saved states and the comparisons use a 33-state subset. At intermediate sampler frames the latter display the nearest saved comparison frame and its own σ.

## Mathematics

With variance-time t = σ², component covariance is Σᵢ + tI. The conditional score averages the component gradients with Gaussian-mixture responsibilities. The unconditional density is the balanced mixture of classes A and B. The class-posterior gradient is G = sᶜ − sᵤ. CFG uses sᵤ + wG, the exact score of the normalized tilt p(x|c)^w p(x)^(1−w). In noise-standard-deviation time the reverse integration uses dx/dσ = −σ sCFG.

The sampler comparison uses the same conditional draws at σ = 5 on both sides. With these draws and the exact conditional score, the continuous-time flow at `w = 1` follows the true conditional distribution. This makes it a reference for measuring the redistribution caused by changing the score. In trained image generators, CFG often strengthens prompt adherence while using learned scores.

The distribution experiment draws independent matched initializations from each tilt, using posterior-powered rejection above `w = 1` and direct mixture draws at 0 and 1. It then integrates the same ODE. The density panels use identically smoothed histograms and cell-averaged theoretical densities. JS uses unsmoothed masses on a 40 × 40 grid plus an overflow bin and measures divergence in nats.

In the heat setting, Lecture 6 slide 16's normalized residual is half of w(1−w) times M(x) − E[M], with M(x) = ‖G(x)‖² and the expectation taken under the tilt. `python/analysis.py` independently evaluates the lecture equation term by term using analytical variance derivatives and spatial Laplacians for both mixtures. The independent normalizer derivative is E[w ∂ₜ log p(x|c) + (1−w) ∂ₜ log p(x)]. The direct evaluator and the displayed residual share a finite quadrature domain. A nonzero instantaneous residual rules out agreement along the entire path. The actual endpoint difference is measured separately by the sampler experiment.

## Reproduce the data and checks

Use Python 3.12, NumPy, SciPy and a Linux C++ compiler with OpenMP support (tested with GCC 14). The native batch kernel accelerates Float64 log-sum-exp and derivative evaluation while evaluating all mixture components. The Python/SciPy reference and JavaScript point queries use the same mathematical formulas.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python python/precompute.py --threads 4
python python/validate.py --threads 4
```

For a small fixture pass e.g. `--depth 2 --steps 32 --samples 1000 --particles 256 --output .cache/fixture` to precompute. The full validation targets the shipped experiment. Each precompute writes the data profile, seeds, noise schedule, grid orientation and tolerances in `data/manifest.json`. Solver intermediates in `.cache/` let a repeated run reuse the expensive trajectories. Remove the relevant cache directory when modifying the model or solver. The published arrays are little-endian Float32 and store numerical states or grid values. Quadrature and metric calculations use Float64.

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
| Class A, w = 4 | JS rose from **0.00560** at matched initialization to **0.29034 nats** at σ = 0. The same endpoint with 20,000 independent matched samples gave **0.28609 nats** on the 40 × 40 grid. |
| Independent sample/bin refinement | At σ = 0, 30, 40 and 60 bins per axis yielded **0.28168**, **0.28609** and **0.28967 nats** with 20,000 samples. The largest control discrepancy outside the six-seed direct-sampling range was **0.000869 nats** across both classes and all saved comparison frames. |
| Slide 16 check | Across 396 class/strength/frame combinations, the largest pointwise difference within the declared density region was **0.0817** per unit variance-time, at the highest tested strength. The largest ratio of pointwise error to mean absolute residual was **0.072%**. At w = 0 and 1 the maximum independently evaluated pointwise error was **3.16 × 10⁻⁹**. |
| Domain and grid refinement | With w = 4 at four tested noise levels, the largest changes in mean absolute residual were **0.024%** from domain expansion and **0.050%** from grid refinement. The analytical bound on omitted tilted mass was at most **2.80 × 10⁻⁹**. |
| Solver refinement | Across five profiles, 128 versus 512 steps gave a worst-case endpoint RMS position difference of **0.0104** coordinate units. At 256 versus 512 steps this dropped to **0.000263**. |
| Browser | Chromium 156 loaded the site under a project subpath and passed desktop/mobile smoke tests, synchronized sliders, particle/point inspection, zero controls, lazy loading and JavaScript/Python score agreement. |

The direct check uses the region with density above 10⁻⁵ of its peak and an error budget of 10⁻⁵ plus 0.5% of the instantaneous mean absolute residual. The status identifies a nonzero residual when this mean exceeds both 10⁻⁵ and five times the measured weighted direct error. The independent direct check incorporates finite-domain quadrature error, which is largest near the clean endpoint. Exact w = 0 and 1 are theoretical controls.

Benchmark on four CPU threads (AMD EPYC 7763, Linux). The 12 matched and display solver runs together took about **207 s**. Generating the refined distribution and Fokker–Planck grids and original assets from cached solver output took **216 s** and **630 MiB** peak RSS. The dataset, including the noise-level contour grids, occupies **44.5 MiB**. The default sampler fetches **4.4 MiB** first, then loads another **4.4 MiB** for the default comparison as it approaches the viewport. Each subsequent class/strength selection loads only its corresponding assets.


See [NOTICE.md](NOTICE.md) for data provenance and licenses. The mathematical background follows [Ho & Salimans](https://arxiv.org/abs/2207.12598), the [Autoguidance paper](https://arxiv.org/abs/2406.02507) and the course's Lecture 6 (slides 14–17).
