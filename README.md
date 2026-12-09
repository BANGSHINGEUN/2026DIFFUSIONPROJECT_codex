# Classifier-Free Guidance

**Why strong guidance can reduce diversity.** A static interactive article based on the full two-class, 2,032-component Autoguidance Gaussian mixture. The sampler integrates the Gaussian-mixture scores with Heun’s method. Centerline and edge conditions use numerical quadrature across the clean segments of both trees before noise is added. Canvas draws the particles, score vectors and heatmaps. D3 draws the density contours, axes and temporal charts. KaTeX renders the equations.

## Run or deploy

Run this from the checkout:

```sh
python3 -m http.server 3000
```

Open [http://localhost:3000/](http://localhost:3000/) in a current Chromium, Firefox, or Safari release with ES modules and `DecompressionStream` support. Sampling opens with all four A + B subtree colors visible. All data, scripts and fonts are included. Use an HTTP server so the browser can fetch modules and compressed assets.

For GitHub Pages, commit the project files, including `data/`, `vendor/` and `.nojekyll`, and push them to `main`. In **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, **main**, and **/ (root)**. After the Pages deployment succeeds, open the URL shown there. For this repository, the default project path would be `https://bangshingeun.github.io/2026DIFFUSIONPROJECT_codex/`. All asset paths are relative to support this prefix.

## Explore in five minutes

1. **Diversity.** Click a tree or branch diagram to select one of eight conditions. The same selection appears in Sampling. Both trees together provide the unconditional control. Tree A, a rooted subtree and a single path show progressively narrower coverage. Thick roots, slender stems, branch centerlines and branch edges each apply across A + B. Orange highlights the selected geometry. The Sampling picker shows its original mixture mass. The comparison table evaluates all 1,200 particles against the same 14 regions and reports their RMS distance from their center. The branch table below follows particles from their destinations at w = 1 to their destinations at the selected strength. **Trace a redirected particle** shows the paired paths from the same initial draw.
2. **Sampling.** The single plot switches between unconditional (`w = 0`), conditional (`w = 1`), and CFG flow. Reset to see the unit Gaussian in a centered viewport with a vertical range of −1.5 to +1.5 and equal units on both axes. Above the sampling plot, **Play time** advances the trajectory and its noisy density contours at the selected guidance strength. **Play w** sweeps guidance strength at the selected sampling time. Each row also has a slider. **Target noise** sets the smoothing that remains at the endpoint. The density contours use the effective noise at the displayed step and the chosen target raster at the endpoint. Scroll up or down over the plot to zoom in or out around the pointer (0.5×–12×). The optional **Auto zoom** eases from 1× at the Gaussian start to 12× at the endpoint, following the selected particle or probe. **Full grid** places each arrow tip at `p + 0.004 × score(p)` in plot coordinates. Zoom magnifies the arrow and the distribution together. Grid points stay anchored in data coordinates as the view expands. At 1.5×, 3×, 6× and 12× zoom, each visible grid interval splits in half. The model evaluates the scores at the new points directly. **Density region** places its grid inside the target class’s 95% highest-density region three saved frames earlier, using the first frame near the start. The arrows use the displayed step’s scores. The overview spacing follows the noise level and eases into the Full grid spacing between 1× and 2×. New midpoint arrows fade in as zoom approaches 3×, 6× and 12×. Zooming out reverses the transition. Below sampling time `t = 0.00124`, zooming past 4× gradually concentrates the field toward the branch interior. At the endpoint at 12×, arrows lie inside the current 80% mass contour. The overview uses a raw length cutoff of 2.4 times the reference grid spacing. The late close-up also limits drawn lengths to four noise-dependent grid intervals. Grid arrows use one linear scale for every visible point and weight at the current noise and zoom. The caption gives CSS pixels per score unit. The plot omits arrows and tip connectors that meet the outer target-density contour. The late close-up progressively protects the inner contours and thins locally parallel scores. The close-up favors readable vectors in high-density regions. In either field view, click to pin all three score vectors at the exact plot coordinate, including outside the density region. The pin stays in place during playback and after its legend closes. In both views, a pinned arrow ends at `p + 0.004 × score(p)`. The inset has its own scale bar and refits the three tips. Each flow uses its own length, contour and spacing checks. Enabling other flows preserves its arrows. The point probe still reports raw magnitudes, including hidden arrows. The score arrows at a given location share an origin. When all three scores are on, dashed segments join the unconditional and conditional tips and continue to the CFG tip for `w > 1`. The connectors are darker at the probe. Drag to pan at the current magnification, or use **Fit view** to restore the overview.

   **Final → Play w** holds the endpoint time fixed and moves continuously from the selected strength toward 16, interpolating between adjacent independently solved strengths. Each particle keeps its color from the first fork of Tree A or Tree B in the whole-tree reference run (target σ = 0.01). A particle ending on a shared trunk takes the color of the nearest Gaussian start among particles reaching a branch on the same tree. The endpoint effective branch count updates during playback. Choose an earlier sampling time to see where the trajectories start to separate. **All trajectories** draws all 1,200 particles’ saved paths at the active strength up to the current step. **Fit view** centers the plot at the origin and restores the vertical range to −1.5 through +1.5 at the current sampling time, including when all trajectories are visible. In Diversity, choose **Trace a redirected particle** to compare that particle across guidance strengths. Each strength has a fixed color and the active path has the thickest line. With the plot focused, press Enter to inspect the current point, use the arrow keys to follow another particle, and press Escape to close the diagram.

3. **Distributions.** At `w = 1`, compare JS divergence with the independent direct-GMM control range. Switch to `w = 4` and scrub from high noise to clean. The signed map shows where the actual sampling marginal over- or under-represents the implied tilt.
4. **Consistency.** Compare `w = 0`, `w = 1` and `w = 4`. Click either heatmap to read the exact score-derived value at that point. Switch between the normalized lecture residual and the density-weighted residual. The chart reports the tilted expectation of the absolute residual.

The linked guidance sliders span 0–16 in increments of 0.001. The Tree A sweep stores 129 Heun solves at intervals of 0.125. The six detailed conditions use 41 strengths, in steps of 0.125 up to 2, 0.25 to 4, 0.5 to 8 and 1 to 16. Sampling interpolates the same particle’s coordinates between neighboring solves. The whole-tree condition reuses the exact same sampled path at every strength. At a branch boundary, an interpolated position can lie between two branches. **Play w** updates the positions on each animation frame. Diversity reports branch counts at the nearest solved strength. The Distributions and Consistency experiments use the full Tree A condition. They display the closest independently measured profile from `0, 0.5, 1, 2, 4, 8, 16` and label its strength. Sampling time interpolates between 65 saved states over 5.12 seconds from start to finish. The distribution and consistency comparisons use a 33-state subset. At intermediate sampler frames those comparisons display the nearest saved frame and its own σ.

## Mathematics

With variance-time t = σ², component covariance is Σᵢ + tI. The conditional score averages the component gradients with Gaussian-mixture responsibilities. The unconditional density is the balanced mixture of classes A and B. The class-posterior gradient is G = sᶜ − sᵤ. CFG uses sᵤ + wG, the exact score of the normalized tilt p(x|c)^w p(x)^(1−w). In noise-standard-deviation time the reverse integration uses dx/dσ = −σ sCFG.

A branch selection is a latent event selecting a subset of mixture components. For a subset with prior mass π, its conditional density is the selected joint density divided by π. The unconditional density always includes both trees with their original weights. The reported posterior is the selected joint density divided by the full mixture density. The full event has posterior one and its guided trajectories coincide for all strengths.

The rooted subtree includes the shared root stem of A and all descendants of its first left fork (64 segments, 32 terminal tips). The single path follows seven connected segments from the root to its most distant terminal tip by straight-line distance, LRLRLL. Both conditions retain original component weights.

For segment normal **n** and clean covariance Σ, intrinsic width is √(**n**ᵀΣ**n**). Across A + B, 14 segments have width ≥ 0.010 and the other 240 are slender. The centerline condition selects clean transverse displacements within 0.67449 standard deviations of each generating segment. The edge condition selects the two tails. Each has prior probability 0.5. Four-point quadrature integrates the central mass before adding diffusion noise. Subtracting this joint density from the full mixture gives the edge density. The offset chart averages across all endpoints using the nearest segment on either tree.

The conditional density view uses Tree A’s three translucent peach fills and thin contour outlines for every condition. From light to dark, the outlines enclose 95%, 80% and 50% of the current conditional density.

For thick roots and slender stems, the lightest fill also includes each selected segment’s clean 95% density region. Each local contour uses the eight original Gaussian components and their transverse covariance.

Each tree-condition card shows the density layers from the final sampling frame (t = 0) at the selected target noise. It uses the same peach and gray fills as the plot and keeps its scale fixed across σ. The centerline and edge cards follow the plot’s shading setting. A small branch cross-section on each of these two cards marks the selected part of a clean branch in orange. The two Field coverage illustrations use the same example density to show which grid points receive arrows.

For the rooted subtree and root-to-tip path, the sampling plot draws the conditional density at effective noise `σ_eff = √(t + σ_target²)`.

Branch centerlines and edges default to **Branch regions at current noise**. At each frame the lightest fill spans the union of both noisy 95% density regions. The inner two contour levels follow the 80% and 50% regions of the corresponding density. To show the current branch cross-section, the map draws a center band of half-width `0.67449 × √(width² + t + σ_target²)` around each segment and joins the bands at forks. Edges occupy the rest of the displayed area. Peach marks the selected side and gray marks its complement. The dashed line traces the selected density’s 95% contour. The underlying sampling condition uses the original clean split. **Conditional density** shows all three noisy contours without the geometric partition.

In Sampling, the target-noise preset σ<sub>target</sub> adds variance σ<sub>target</sub>² to both class mixtures. At time t, each score is evaluated using covariance Σᵢ + (σ<sub>target</sub>² + t)I. The endpoint retains the selected target smoothing as t reaches zero. Sampling and Diversity share σ<sub>target</sub> ∈ {0.01, 0.02, 0.04, 0.08, 0.16, 0.32}. Branch attribution evaluates each group at that target noise. The Distributions and Consistency diagnostics use σ<sub>target</sub> = 0.

The sampler uses identical draws from N(0, I) at σ = 1 across weights. Each coordinate of the Gaussian prior has variance 1. The `w = 1` flow uses the conditional score, and recovery of the true class distribution requires a matching noisy class initialization in the continuous-time limit. The distribution experiment below uses matching initialization to study that distinction.

Above `w = 1`, the extra score is `(w − 1) ∇ log p(c | xₜ)`, and the fixed-noise tilt weights the conditional density by `p(c | xₜ)^(w − 1)`. The endpoint experiment groups the target tree into its trunk, the two first-fork stems and four subtrees. Each endpoint is assigned to the branch group or other class with the highest weighted density at the selected endpoint noise. The reported effective number of branches is `exp(−Σᵢ pᵢ log pᵢ)`, with shares normalized across target branch groups. Branch groups and sample counts affect the metric.

For Class A at target σ = 0.01, increasing `w` from 1 to 8 raises mean target-class posterior probability from **69.2% to 98.8%** at σ ≈ 0.351. The endpoint effective count falls from **5.64 to 3.08**, and **87.4%** of samples land in the two largest branch groups. All 454 baseline trunk endpoints move to other groups. At `w = 16`, the effective count reaches **2.19**. Across the 129 solved strengths, the effective count peaks at **6.94** at `w = 2.625`, as moderate guidance redistributes the baseline's heavy trunk share more evenly.

The distribution experiment draws independent matched initializations from each tilt, using direct mixture draws at 0 and 1. At 0.5 it accepts unconditional proposals with probability `p(c | x)^0.5`. Above 1 it accepts conditional proposals with probability `p(c | x)^(w − 1)`. It then integrates the same ODE. The density panels use identically smoothed histograms and cell-averaged theoretical densities. JS uses unsmoothed masses on a 40 × 40 grid plus an overflow bin and measures divergence in nats.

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
python python/conditions.py --threads 4
python python/spatial_conditions.py --threads 4
node scripts/condition-previews.cjs
python python/validate.py --threads 4
```

For a small fixture pass e.g. `--depth 2 --steps 32 --samples 1000 --particles 256 --output .cache/fixture` to precompute. The full validation targets the shipped experiment. Each precompute writes the data profile, seeds, noise schedule, grid orientation and tolerances in `data/manifest.json`. Run `python python/diversity.py` to rebuild just the branch measurements from the saved sampling paths. Solver intermediates in `.cache/` let a repeated run reuse the expensive trajectories. Remove the relevant cache directory when modifying the model or solver. The published arrays are little-endian Float32 and store numerical states or grid values. Quadrature and metric calculations use Float64.

Run `python python/target_noise.py` after regenerating the main assets to build all 1,548 display runs and their branch statistics. Each compressed sweep stores signed 16-bit coordinates with a per-file scale, differenced over time and strength. Then run `python python/conditions.py` to build the whole-tree control and the Tree A comparison. Run `python python/spatial_conditions.py` for the six branch and shape experiments. It publishes the condition families in the catalog after writing their models and sweeps. Their signed 16-bit files use a common coordinate scale and, where needed, an integer offset per axis. The browser loads trajectory sweeps by condition and target noise. Pass `--data PATH` to generate profiles for an alternate data directory.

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
| Distribution controls | The largest control deviation outside its six-seed direct-sampling range was **0.000752 nats**. The analytical upper bound on omitted tilted mass was **3.25e-11**. |
| Slide 16 check | Across **462** class/strength/frame combinations, the largest difference between the direct and simplified residual in the declared density region was **0.1027** per unit variance-time. The largest ratio of this error to the mean absolute residual was **0.0781%**. The maximum independently evaluated error at w = 0 or 1 was **3.11e-09**. |
| Solver refinement | Across five profiles, 128 versus 512 steps gave a worst-case endpoint RMS position difference of **0.000258** coordinate units. At 256 versus 512 steps this dropped to **0.0000803**. |
| Browser | Chromium passed desktop/mobile controls, synchronized guidance sliders, drag-to-pan, pointer-centered wheel zoom, a fixed-time sweep of all 1,200 trajectories and JavaScript/Python score agreement. |

The direct check uses the region with density above 10⁻⁵ of its peak and an error budget of 10⁻⁵ plus 0.5% of the instantaneous mean absolute residual. The status identifies a nonzero residual when this mean exceeds both 10⁻⁵ and five times the measured weighted direct error. The independent direct check incorporates finite-domain quadrature error, which is largest near the clean endpoint. Exact w = 0 and 1 are theoretical controls.


The default sampler opens on Tree A. Each condition’s trajectories and target-noise sweep load on demand.

See [NOTICE.md](NOTICE.md) for data provenance and licenses. The mathematical background follows [Ho & Salimans](https://arxiv.org/abs/2207.12598), the [Autoguidance paper](https://arxiv.org/abs/2406.02507) and the course's Lecture 6 (slides 14–17).
