// Batched Float64 log-sum-exp and GMM moments. No component pruning.
#include <algorithm>
#include <cmath>
#include <vector>

template <bool derivatives>
static void evaluate(const double* xy, int count, int components,
                     const double* parameters, double* output, int threads) {
    const double* mx = parameters;
    const double* my = mx + components;
    const double* xx = my + components;
    const double* xyInv = xx + components;
    const double* yy = xyInv + components;
    const double* logWeight = yy + components;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<double> exponents(components), vx(components), vy(components);
        #pragma omp for schedule(static)
        for (int p = 0; p < count; ++p) {
            const double x = xy[2 * p], y = xy[2 * p + 1];
            double maximum = -1e300;
            #pragma omp simd reduction(max:maximum)
            for (int k = 0; k < components; ++k) {
                const double dx = mx[k] - x, dy = my[k] - y;
                vx[k] = xx[k] * dx + xyInv[k] * dy;
                vy[k] = xyInv[k] * dx + yy[k] * dy;
                exponents[k] = logWeight[k] - 0.5 * (dx * vx[k] + dy * vy[k]);
                maximum = std::max(maximum, exponents[k]);
            }
            double sum = 0, sx = 0, sy = 0, laplacian = 0;
            #pragma omp simd reduction(+:sum,sx,sy,laplacian)
            for (int k = 0; k < components; ++k) {
                const double mass = std::exp(exponents[k] - maximum);
                sum += mass;
                sx += mass * vx[k];
                sy += mass * vy[k];
                if (derivatives) {
                    laplacian += mass * (vx[k] * vx[k] + vy[k] * vy[k] - xx[k] - yy[k]);
                }
            }
            constexpr int width = derivatives ? 4 : 3;
            output[width * p] = maximum + std::log(sum);
            output[width * p + 1] = sx / sum;
            output[width * p + 2] = sy / sum;
            if (derivatives) {
                output[width * p + 3] = laplacian / sum;
            }
        }
    }
}

extern "C" void gmm(const double* xy, int count, int components, const double* parameters,
                    double* output, int derivatives, int threads) {
    if (derivatives) {
        evaluate<true>(xy, count, components, parameters, output, threads);
    } else {
        evaluate<false>(xy, count, components, parameters, output, threads);
    }
}
