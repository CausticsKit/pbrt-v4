// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): SPPM on --gpu, after SPPMIntegrator::Render
// (cpu/integrators.cpp). Its passes are in sppm.cpp; pbrt's kernels call the rest.

#ifndef PBRT_WAVEFRONT_SPPM_H
#define PBRT_WAVEFRONT_SPPM_H

#include <pbrt/pbrt.h>

#include <pbrt/bsdf.h>
#include <pbrt/film.h>
#include <pbrt/util/image.h>
#include <pbrt/wavefront/workitems.h>

#include <causticskit/cull.h>
#include <causticskit/gpu.h>

#include <algorithm>
#include <new>

namespace pbrt {

class BasicScene;
class WavefrontPathIntegrator;

// The size of the largest of a TypePack's types
template <typename... Ts>
constexpr size_t MaxSize(TypePack<Ts...>) {
    return std::max({sizeof(Ts)...});
}

// SPPM's state on the device, and what pbrt's kernels call
struct WavefrontSPPM {
    // pbrt's SPPMPixel (cpu/integrators.cpp) for kernels
    struct Pixel {
        Float radius = 0;
        RGB Ld;
        struct VisiblePoint {
            // A material kernel's BxDF lives on its stack, so the visible point keeps a
            // copy for the photons' credits, and _bsdf_ points to it.
            template <typename ConcreteBxDF>
            PBRT_CPU_GPU void Set(Point3f p, Vector3f wo, Normal3f ns, Vector3f dpdus,
                                  const ConcreteBxDF &bxdf, SampledSpectrum beta,
                                  bool secondaryLambdaTerminated) {
                static_assert(alignof(ConcreteBxDF) <= 8);
                this->p = p;
                this->wo = wo;
                bsdf = BSDF(ns, dpdus, new (bxdfStorage) ConcreteBxDF(bxdf));
                this->beta = beta;
                this->secondaryLambdaTerminated = secondaryLambdaTerminated;
            }
            // A visible point in a medium, whose phase function stands in for the BSDF
            PBRT_CPU_GPU
            void Set(Point3f p, Vector3f wo, PhaseFunction phase, SampledSpectrum beta,
                     bool secondaryLambdaTerminated) {
                this->p = p;
                this->wo = wo;
                this->phase = phase;
                this->beta = beta;
                this->secondaryLambdaTerminated = secondaryLambdaTerminated;
            }

            // A photon's flux through the visible point, as output RGB
            // (SPPMIntegrator::Render, "Update _pixel_ Phi and m for nearby photon")
            PBRT_CPU_GPU
            RGB PhotonFlux(Film film, Vector3f wi, SampledSpectrum photonBeta, Float r_u,
                           SampledWavelengths photonLambda, bool volume) const;

            Point3f p;
            Vector3f wo;
            BSDF bsdf;
            SampledSpectrum beta;
            bool secondaryLambdaTerminated;
            alignas(8) unsigned char bxdfStorage[MaxSize(BxDF::Types())];
            // Last, which leaves the surface kernels' fields where they were
            PhaseFunction phase;
        } vp;

        // Safe from any number of GPU threads
        PBRT_CPU_GPU
        void AddPhotons(RGB Phi, int count) {
            for (int c = 0; c < 3; ++c)
                Phi_i[c].Add(Phi[c]);
            if (!count)
                return;
#ifdef PBRT_IS_GPU_CODE
            atomicAdd(&m, count);
#else
            m += count;
#endif
        }

        AtomicFloat Phi_i[3];
        int m = 0;
        RGB tau;
        Float n = 0;
        // The pixel's estimate after the last finished iteration
        RGB L;
    };

    // A stored photon's record, the CPU integrator's
    struct Photon {
        Vector3f wi;
        SampledSpectrum beta;
        // Its path's r_u averaged: the spectral MIS divisor (Wilkie et al. 2014)
        Float r_u;
    };

    PBRT_CPU_GPU
    int PixelIndex(Point2i pPixel) const {
        Vector2i d = pPixel - pixelBounds.pMin;
        return d.y * (pixelBounds.pMax.x - pixelBounds.pMin.x) + d.x;
    }

    // A camera path ends at the vertex after its visible point, its emitted light added
    // by then (SPPMIntegrator::Render). The vertex's material is not evaluated: a
    // dispersive one would terminate the wavelengths that the radiance gathered before
    // it is converted with.
    PBRT_CPU_GPU
    bool PathEnded(Point2i pPixel) const {
        const Pixel::VisiblePoint &vp = pixels[PixelIndex(pPixel)].vp;
        return vp.bsdf || (haveMedia && vp.phase);
    }

    // The camera path's visible point is its first diffuse vertex, or a glossy one at
    // the last depth (SPPMIntegrator::Render)
    template <typename WorkItem, typename ConcreteBxDF>
    PBRT_CPU_GPU void AtSurface(const WorkItem &w, BxDFFlags flags,
                                const ConcreteBxDF &bxdf, const MaterialEvalContext &ctx,
                                const SampledWavelengths &lambda, Point2i pPixel,
                                SampledSpectrum cameraRayWeight) {
        if (!IsDiffuse(flags) && !(IsGlossy(flags) && w.depth + 1 == maxDepth))
            return;
        int index = PixelIndex(pPixel);
        Pixel &pixel = pixels[index];
        pixel.vp.Set(Point3f(w.pi), w.wo, ctx.ns, ctx.dpdus, bxdf,
                     w.beta * cameraRayWeight, lambda.SecondaryTerminated());
        if (pixel.vp.beta)
            Store(index, pixel.vp.p, pixel.radius);
    }

    // The camera path's first real scatter is its visible point, stored with the
    // iteration's volume radius; a scatter after one ended the path
    // (SampleMediumInteraction)
    template <typename WorkItem>
    PBRT_CPU_GPU void AtScatter(const WorkItem &w, Point2i pPixel,
                                SampledSpectrum cameraRayWeight) {
        int index = PixelIndex(pPixel);
        Pixel &pixel = pixels[index];
        pixel.vp.Set(w.p, w.wo, PhaseFunction(w.phase), w.beta * cameraRayWeight,
                     w.lambda.SecondaryTerminated());
        if (pixel.vp.beta)
            Store(index, w.p, *volumeRadius);
    }

    // Stores a visible point and marks its ball in the cull mask
    PBRT_CPU_GPU
    void Store(int index, Point3f p, Float r) {
        csk::Vec3f x(p.x, p.y, p.z);
        photonCull.mark(x, float(r));
        visiblePointSlots.store(index, {x, float(r)}, uint32_t(index));
    }

    // A photon path's vertex past the first is stored if a visible point's ball may
    // hold it (SPPMIntegrator::Render, "Follow photon path through scene"). Its bits:
    // its secondary wavelengths terminated (1), in a medium (2).
    PBRT_CPU_GPU
    void StorePhoton(int slot, int depth, Point3f p, Vector3f wi, SampledSpectrum beta,
                     Float r_u, uint16_t bits) {
        csk::Vec3f x(p.x, p.y, p.z);
        if (depth > 0 && photonCull.keeps(x))
            photonSlots.store(slot, {x, 0, bits}, {wi, beta, r_u});
    }

    // sppm.cpp
    void Init(WavefrontPathIntegrator &w, const BasicScene &scene,
              pstd::span<const Light> lights, Allocator alloc);
    // An iteration's photon pass, after its camera pass
    void PhotonPass(WavefrontPathIntegrator &w, int iter);
    void TracePhotons(WavefrontPathIntegrator &w, int iter, int64_t first, int64_t last);
    void CreditPairs(WavefrontPathIntegrator &w, int iter);
    void UpdatePixels(WavefrontPathIntegrator &w, int iter);
    void WriteImage(const WavefrontPathIntegrator &w, ImageMetadata metadata);

    int maxDepth = 0;
    bool haveMedia = false;
    // One record a film pixel
    pstd::span<Pixel> pixels;
    Bounds2i pixelBounds;
    const RGBColorSpace *colorSpace = nullptr;
    LightSampler shootLightSampler;
    // The "lookup" parameter: "photons", the photon-storing style, or "visiblepoints",
    // the visible-points one
    bool photonStoring = false;
    // Where the camera pass leaves the visible points, a slot a pixel, and the photon
    // pass a batch's photons, slot i for item i, a depth at a time; and the mask of the
    // cells the visible points' balls overlap
    csk::PhotonSlots<uint32_t> visiblePointSlots;
    csk::PhotonSlots<Photon> photonSlots;
    csk::CullMaskView photonCull;
    // The iteration's radius of the visible points in media, in device memory
    Float *volumeRadius = nullptr;
    // The library's objects, which only the host touches (sppm.cpp)
    struct Host;
    Host *host = nullptr;
};

}  // namespace pbrt

#endif  // PBRT_WAVEFRONT_SPPM_H
