// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): the photon tracing that SPPM (sppm.h) and the CK20 hybrid
// (hybrid.h) share on the wavefront path, after SPPMIntegrator::Render's, and the passes
// pbrt's kernels are instantiated for.

#ifndef PBRT_WAVEFRONT_PHOTONS_H
#define PBRT_WAVEFRONT_PHOTONS_H

#include <pbrt/pbrt.h>

#include <pbrt/bsdf.h>
#include <pbrt/film.h>
#include <pbrt/options.h>
#include <pbrt/paramdict.h>
#include <pbrt/util/hash.h>
#include <pbrt/util/lowdiscrepancy.h>
#include <pbrt/wavefront/hybrid.h>
#include <pbrt/wavefront/sppm.h>

#include <algorithm>
#include <functional>

namespace pbrt {

class WavefrontPathIntegrator;

// The pass a kernel is instantiated for
enum class CausticsPass { None, SPPMCamera, Photons, HybridCamera };
// The suffix that keeps a pass's kernels apart from pbrt's own in the profile
inline const char *CausticsPassName(CausticsPass pass) {
    return pass == CausticsPass::None           ? ""
           : pass == CausticsPass::SPPMCamera   ? ", SPPM camera"
           : pass == CausticsPass::HybridCamera ? ", hybrid camera"
                                                : ", photons";
}

// A photon path's samples: its scrambled Halton point, a dimension a number, the
// emission's first and then each vertex's (SPPMIntegrator::Render). Numbers past the
// last prime run from dimension 2 again, as in HaltonSampler::Get1D, by the number alone,
// since a vertex's sampler starts mid-path.
struct PhotonSampler {
    PBRT_CPU_GPU
    Float Get1D() {
        int d = dim < PrimeTableSize ? dim : 2 + (dim - 2) % (PrimeTableSize - 2);
        Float u = ScrambledRadicalInverse(d, haltonIndex, (*digitPermutations)[d]);
        ++dim;
        return u;
    }
    PBRT_CPU_GPU
    Point2f Get2D() {
        Float u = Get1D();
        return {u, Get1D()};
    }

    const pstd::vector<DigitPermutation> *digitPermutations;
    uint64_t haltonIndex;
    int dim;
};

struct WavefrontPhotons {
    // "photonsperiteration" (the film's pixels by default) and "seed"; the hybrid rotates
    // the passes' wavelengths by its seed (Cranley-Patterson), so that seeds are
    // independent
    WavefrontPhotons(const ParameterDictionary &parameters, int nPixels,
                     bool rotateWavelengths, Allocator alloc) {
        perIteration = parameters.GetOneInt("photonsperiteration", -1);
        if (perIteration <= 0)
            perIteration = nPixels;
        int seed = parameters.GetOneInt("seed", Options->seed);
        digitPermutations = ComputeRadicalInversePermutations(seed, alloc);
        if (rotateWavelengths)
            lambdaShift = HashFloat(seed);
#ifdef PBRT_BUILD_GPU_RENDERER  // photons are traced only with --gpu
        // In device memory: a kernel writes it, and a managed page that the host also
        // touches would migrate
        CUDA_CHECK(cudaMalloc(&base, sizeof(uint64_t)));
#endif
    }

    // The iteration's wavelengths, which its camera paths and its photons share
    PBRT_CPU_GPU
    SampledWavelengths Lambda(Film film, int iter) const {
        Float u = RadicalInverse(1, iter) + lambdaShift;
        if (u >= 1)
            u -= 1;
        return film.SampleWavelengths(GetOptions().disableWavelengthJitter ? Float(0.5)
                                                                           : u);
    }
    PBRT_CPU_GPU
    PhotonSampler Sampler(int i, int dim) const {
        return {digitPermutations, *base + i, dim};
    }

    // Defined in photons.cpp alone: a PBRT_CPU_GPU_LAMBDA in a template that two files
    // instantiate alike can call a null pointer, as nvcc keeps its host copier in
    // per-file statics and the linker keeps one file's copy of the Do that calls it.

    // The batch from photon _batch_ of iteration _iter_: sets its Halton indices, and
    // returns ray queue 0 emptied for its emission
    RayQueue *StartBatch(WavefrontPathIntegrator &w, int iter, int64_t batch);

    // Follows the photons emitted into ray queue 0 to maxDepth; _afterDepth(depth)_
    // follows each depth's material kernels and returns false to stop
    void Follow(WavefrontPathIntegrator &w, const std::function<bool(int)> &afterDepth);

    // A photon at a surface: stored by the hybrid at its receiver, where it ends, or by
    // SPPM past its first vertex; then it scatters (SPPMIntegrator::Render, "Follow
    // photon path through scene")
    template <typename ConcreteBxDF, typename WorkItem>
    PBRT_CPU_GPU void AtSurface(pstd::optional<WavefrontHybrid> &hybrid,
                                pstd::optional<WavefrontSPPM> &sppm, bool haveMedia,
                                const WorkItem &w, const BSDF &bsdf, Normal3f ns,
                                const SampledWavelengths &lambda, int wavefrontDepth,
                                RayQueue *nextRayQueue) const {
        Point3f p(w.pi);
        if (hybrid) {
            if (hybrid->PhotonAtSurface(w, p, bsdf.Flags(), wavefrontDepth))
                return;
        } else
            sppm->StorePhoton(w.pixelIndex, w.depth, p, w.wo, w.beta, w.r_u.Average(),
                              uint16_t(w.lambda.SecondaryTerminated()));
        PhotonSampler photonSampler = Sampler(w.pixelIndex, 5 + 4 * w.depth);
        // The CPU integrator leaves the order of these two to the compiler; this is
        // GCC's, so that the photons are that binary's.
        Point2f u = photonSampler.Get2D();
        Float uc = photonSampler.Get1D();
        pstd::optional<BSDFSample> bs =
            bsdf.Sample_f<ConcreteBxDF>(w.wo, uc, u, TransportMode::Importance);
        if (!bs)
            return;
        if (hybrid && w.depth == 0)
            hybrid->AtFirstCaster(w.pixelIndex, LightSampleContext(w.pi, w.n, ns), w.wo,
                                  bsdf.PDF<ConcreteBxDF>(bs->wi, w.wo), bs->IsSpecular());
        SampledSpectrum bnew = w.beta * bs->f * AbsDot(bs->wi, ns) / bs->pdf;
        // Possibly terminate photon path with Russian roulette
        Float betaRatio = bnew.MaxComponentValue() / w.beta.MaxComponentValue();
        Float q = std::max<Float>(0, 1 - betaRatio);
        if (photonSampler.Get1D() < q)
            return;
        Ray ray = SpawnRay(w.pi, w.n, w.time, bs->wi);
        if (haveMedia)
            ray.medium = Dot(ray.d, w.n) > 0 ? w.mediumInterface.outside
                                             : w.mediumInterface.inside;
        nextRayQueue->PushIndirectRay(ray, w.depth + 1, LightSampleContext(),
                                      bnew / (1 - q), w.r_u, SampledSpectrum(1.f), lambda,
                                      w.etaScale, false, false, w.pixelIndex);
    }

    // A photon scatters in a medium by the phase function and pbrt SPPM's roulette, a
    // surface vertex's samples, and samples no light
    template <typename WorkItem>
    PBRT_CPU_GPU void AtScatter(const WorkItem &w, RayQueue *nextRayQueue) const {
        PhotonSampler photonSampler = Sampler(w.pixelIndex, 5 + 4 * w.depth);
        pstd::optional<PhaseFunctionSample> ps =
            w.phase->Sample_p(w.wo, photonSampler.Get2D());
        if (!ps || ps->pdf == 0)
            return;
        SampledSpectrum bnew = w.beta * ps->p / ps->pdf;
        Float betaRatio = bnew.MaxComponentValue() / w.beta.MaxComponentValue();
        Float q = std::max<Float>(0, 1 - betaRatio);
        if (photonSampler.Get1D() < q)
            return;
        nextRayQueue->PushIndirectRay(Ray(w.p, ps->wi, w.time, w.medium), w.depth + 1,
                                      LightSampleContext(), bnew / (1 - q), w.r_u,
                                      SampledSpectrum(1.f), w.lambda, w.etaScale, false,
                                      false, w.pixelIndex);
    }

    int perIteration = 0;
    pstd::vector<DigitPermutation> *digitPermutations = nullptr;
    Float lambdaShift = 0;
    uint64_t *base = nullptr;  // the Halton index of the batch's photon 0
};

}  // namespace pbrt

#endif  // PBRT_WAVEFRONT_PHOTONS_H
