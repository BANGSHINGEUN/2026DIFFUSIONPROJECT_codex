# How CFG steers samples

[Open the interactive visualization](https://bangshingeun.github.io/2026DIFFUSIONPROJECT_codex/)

Why can stronger classifier-free guidance (CFG) make a generated dog easier to recognize while making a batch of dogs look more alike? This project follows the same 1,200 samples through a two-dimensional diffusion model. A sample matches the request when it reaches one of the selected branches. Even when all the samples reach those branches, their final positions can cluster in just a few places.

## Try the simulation

1. Start with **Tree A**. Turn on all three **Score fields**, then select **Reset → Play time**. The red arrows use both trees, the blue arrows use the selected condition and the green arrows show the guided score. Click a point to compare all three at the same location.
2. Choose **Subtree** and **Target noise 0.01**. Select **Final → w = 0 → Play w**. Time stays fixed. Watch which branches gain dots and which empty out as guidance increases. Set the slider to 1 and 8 to reproduce the comparison below.
3. Switch to **Both trees** and repeat. Every sample already satisfies this condition, so the arrows coincide and the final dots stay in place as the strength changes.

## Mathematical background

A score is the gradient of log density at noise level $t$. Let $s_u=\nabla_x\log p_t(x)$ be the unconditional score and $s_c=\nabla_x\log p_t(x\mid c)$ the score for the selected condition $c$. Bayes’ rule gives two ways to read the same guided score.

$$
s_{\mathrm{CFG}}=s_u+w(s_c-s_u)=s_c+(w-1)\nabla_x\log p_t(c\mid x).
$$

At $w=0$ the sampler follows the unconditional score. At $w=1$ it follows the conditional score. Above 1, the extra term steers samples toward positions that more clearly identify the requested branches. The sampler integrates $dx/dt=-s_{\mathrm{CFG}}/2$ as variance-time $t$ decreases to zero.

## What the samples show

The final figure uses the same starting dots and target noise in every column.

| Subtree at the final step | $w=0$ | $w=1$ | $w=8$ |
| --- | ---: | ---: | ---: |
| Samples assigned to the subtree, out of 1,200 | 387 | 1,154 | 1,200 |
| Fidelity (on-target fraction) | 32.3% | 96.2% | 100% |
| Diversity (effective area in square plot units) | 1.415 | 0.306 | 0.226 |

**Fidelity** counts a hit when the most probable branch group at the endpoint belongs to the subtree. **Diversity** uses every endpoint. A Gaussian kernel density estimate with bandwidth 0.04 gives the cloud’s effective area, the area of a uniform distribution with the same entropy.

Raising $w$ from 1 to 8 puts 46 more samples on target while shrinking their effective area by 26%. The shared root also belongs to the requested subtree, but it gives little evidence for that condition because other branches meet there. Under stronger guidance, dots cluster farther along the selected fork. [Compare the endpoint figures](https://bangshingeun.github.io/2026DIFFUSIONPROJECT_codex/#conclusion)

## Implementation

- **Model.** Two fractal trees contain 2,032 Gaussian components. Their known means, covariances and weights give the unconditional and branch-subset scores directly. Centerlines use numerical quadrature for the inner half of each branch’s transverse probability mass. Edges use its complement. Target noise adds the chosen residual variance to each component. [Model geometry](python/dataset.py) · [Condition scores](python/spatial_conditions.py)
- **Sampling.** Python and a C++ kernel integrate the trajectories from shared standard Gaussian draws with 128 steps of the Heun sampler and a final Euler update. The browser loads compressed trajectories on demand and interpolates between saved times and solved guidance strengths for playback. [Solver](python/engine.py) · [Playback](js/sweep.js)
- **Visualization.** JavaScript, Canvas and D3 draw the particles, score arrows and density contours. The conclusion figure uses the same saved simulation endpoints as the interactive plot. [Interactive controls](js/app.js) · [Endpoint figure and metrics](scripts/subtree-endpoints.mjs)

## Reproduce the data and checks

To run the shipped site locally, launch `python3 -m http.server 3000` from the repository root and open [localhost:3000](http://localhost:3000/). All runtime data, fonts and libraries are included. For regeneration commands, numerical validation and the desktop/mobile browser test, see the [technical notes](docs/technical-notes.md#reproduce-the-data-and-checks).

## References

- Ho and Salimans (2022). *Classifier-Free Diffusion Guidance*. Figure 1 supplies the opening malamute comparison. [Paper](https://arxiv.org/abs/2207.12598)
- Karras et al. (2024). *Guiding a Diffusion Model with a Bad Version of Itself*. The two-class tree distribution and sampling schedule follow the authors’ toy example. [Paper](https://arxiv.org/abs/2406.02507) · [Code and attribution](NOTICE.md)
