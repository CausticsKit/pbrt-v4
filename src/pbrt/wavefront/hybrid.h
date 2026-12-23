// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): Conty and Kulla 2020's hybrid of path tracing and guided
// caustic photons on --gpu. Its passes are in hybrid.cpp; pbrt's kernels call the rest.

#ifndef PBRT_WAVEFRONT_HYBRID_H
#define PBRT_WAVEFRONT_HYBRID_H

#include <pbrt/pbrt.h>

#include <pbrt/cameras.h>
#include <pbrt/lights.h>
#include <pbrt/lightsamplers.h>
#include <pbrt/media.h>
#include <pbrt/wavefront/sppm.h>
#include <pbrt/wavefront/workitems.h>

#include <causticskit/beam.h>
#include <causticskit/gpu.h>
#include <causticskit/guide.h>
#include <causticskit/mis.h>

#include <map>
#include <string>
#include <vector>

namespace pbrt {

// A caustic photon's record: wi, beta and r_u, its pl [CK20 eqs. 8-9] and guide cell
struct HybridPhoton {
    Vector3f wi;
    SampledSpectrum beta, r_u;
    Float pl;
    uint32_t guide;
};
// A caustic photon's beam through a homogeneous medium [CK20 6.2]: beta and r_u at its
// start, its pl, guide cell and medium's address
struct HybridBeam {
    SampledSpectrum beta, r_u;
    Float pl;
    uint32_t guide;
    const void *medium;
};
// With "media" "points": a caustic photon's collision in a homogeneous medium, its record
// as HybridPhoton's, with its medium's address
struct HybridPoint {
    Vector3f wi;
    SampledSpectrum beta, r_u;
    Float pl;
    uint32_t guide;
    const void *medium;
};
// A photon's walk, by its slot: its light and cell, its footprint [CK20 eq. 5],
// radius + spread x distance travelled, and pl from its first caster
struct HybridPhotonPath {
    Light light;
    uint32_t guide;
    Float radius, spread, distance;
    Point3f last;
    Float pl;
};
// A camera path's MIS state, by its pixel slot [CK20 7.2]: the chain, and its last
// vertex's BSDF pdf for a light it hits next
struct HybridChain {
    csk::mis::Chain chain;
    Float lastPdf;
};
// A camera path's footprint, by its pixel slot: a ray cone from its last vertex o, r wide
// there and widening s a unit distance [Christensen et al. 2018, 6.6]
struct HybridCone {
    PBRT_CPU_GPU
    Float Radius(Point3f x) const { return r + s * Distance(o, x); }
    // Moved to x and scattered by a sample of solid-angle pdf _pdf_: a non-specular one
    // adds the half angle of a 1/pdf sr cap [RTXPT, PathTracerHelpers.hlsli, without its 0.3]
    PBRT_CPU_GPU
    HybridCone Scattered(Point3f x, Float pdf, bool specular) const {
        Float cap = std::acos(std::max<Float>(-1, 1 - 1 / (2 * Pi * pdf)));
        return {x, Radius(x), specular ? s : std::min<Float>(Pi, s + cap)};
    }

    Point3f o;
    Float r, s;
};
// A receiver's pick: the library's query and outputs, and what shades the photon it
// picks: the vertex's BSDF, beta and r_u, its pixel slot and wavefront depth. Its credit
// weight is 1, CK20's: the photon's throughput alone [CK20 eq. 6].
struct HybridReceiver {
    WavefrontSPPM::Pixel::VisiblePoint vp;
    Float r, u, credit;
    uint32_t index;
    Float scale;
    SampledSpectrum r_u;
    int pixelIndex, depth;
};
// A pixel slot's camera segment through a scattering medium: its beam window [CK20 6.2]
// or, with "media" "points", its ray for the beam radiance estimate [Jarosz et al. 2008],
// then beta and r_u at its start, its medium and cull rate, wavefront depth, and whether
// its secondary wavelengths ended
struct HybridBeamQuery {
    union {  // one or the other, so that points add nothing to the beams' stride
        csk::beam::Query window;
        csk::RayQuery ray;
    };
    static_assert(sizeof(csk::beam::Query) == sizeof(csk::RayQuery));
    SampledSpectrum beta, r_u;
    Medium medium;
    Float sigmaCull;
    int depth;
    bool terminated;
};

// The hybrid's state on the device, and what pbrt's kernels call
struct WavefrontHybrid {
    // A joint path's divisor, the balance heuristic over the pass's heroes [Wilkie et al.
    // 2014]: the mean of the two sides' r_u products; the hero's own, 1, where either
    // side's secondaries ended
    PBRT_CPU_GPU
    static Float SpectralDivisor(bool heroOnly, const SampledSpectrum &r_u) {
        return heroOnly ? 1 : r_u.Average();
    }
    // CK20's first pass, sample 0, only credits unless none follows, and the second's,
    // samples 1-3, count for both [CK20 5]; all count alike with the guide off
    Float PassScale(int iter, int samplesPerPixel) const {
        if (!learn)
            return 1;
        int second = std::min(3, samplesPerPixel - 1);
        return iter == 0   ? (second == 0 ? 1 : 0)
               : iter <= 3 ? Float(1 + second) / second
                           : 1;
    }
    // pl [CK20 eqs. 8-9] at a caster _ctx_ for _light_ along _wi_, by the same formula on
    // both sides: NEE's pdf from the vertex itself (not its offset point), or the BSDF's;
    // 0 for a light the guide never emits, so that W_l is 1 [Veach 1997, 9.2.1]
    PBRT_CPU_GPU
    Float Pl(Light light, const LightSampleContext &ctx, Vector3f wi, Float bsdfPdf,
             bool bsdfDelta) const {
        Float lightPDF = power.PMF(light) == 0 ? 0
                         : IsDeltaLight(light.Type())
                             ? Infinity
                             : nee.PMF(ctx, light) * light.PDF_Li(ctx, wi, true);
        return csk::mis::pl(lightPDF, bsdfPdf, bsdfDelta);
    }
    // W_l [CK20 eq. 8] for a light that pixel slot _pixelIndex_'s path hits along _wi_
    // from _ctx_ past casters whose caustic the photons hold too; else 1
    PBRT_CPU_GPU
    Float LightWeight(int pixelIndex, Light light, const LightSampleContext &ctx,
                      Vector3f wi, bool specularBounce) const {
        if (!csk::mis::lit(chains[pixelIndex].chain, maxDepth))
            return 1;
        const HybridChain &c = chains[pixelIndex];
        return csk::mis::light_weight(c.chain.pb,
                                      Pl(light, ctx, wi, c.lastPdf, specularBounce));
    }

    // A camera path starts with no caster chain, photons, query or beams
    PBRT_CPU_GPU
    void StartPath(int pixelIndex) {
        chains[pixelIndex] = HybridChain{};
        cones[pixelIndex] = start;
        heroL[pixelIndex] = 0;
        if (beamQueries) {
            if (points)
                beamQueries[pixelIndex].ray.t1 = -Infinity;  // none, whatever t0
            else
                beamQueries[pixelIndex].window.t_far = -1;
            for (int c = 0; c < NSpectrumSamples; ++c)
                beamL[pixelIndex * NSpectrumSamples + c] = 0;
        }
    }

    // A camera vertex: a receiver (a vertex with a diffuse lobe) queues its photon pick
    // [CK20 6.1] if a photon of one caster or more is within maxDepth from here; a caster
    // extends the path's chain [CK20 7.2]. Returns whether it is a receiver.
    template <typename WorkItem, typename ConcreteBxDF>
    PBRT_CPU_GPU bool AtSurface(const WorkItem &w, BxDFFlags flags,
                                const ConcreteBxDF &bxdf, const MaterialEvalContext &ctx,
                                Camera camera, const Transform &movingFromCamera,
                                const SampledWavelengths &lambda, int wavefrontDepth,
                                csk::mis::Chain *pathChain) {
        bool receiver = IsDiffuse(flags);
        if (receiver && wavefrontDepth + 2 <= maxDepth)
            QueuePick(w, bxdf, ctx, camera, movingFromCamera, lambda, wavefrontDepth);
        else if (!receiver)
            *pathChain = csk::mis::through(chains[w.pixelIndex].chain);
        return receiver;
    }
    // The BSDF sample at _p_: a receiver starts the chain with it
    PBRT_CPU_GPU
    void AtSample(int pixelIndex, Point3f p, bool receiver, csk::mis::Chain *pathChain,
                  Float pdf, BxDFFlags flags, bool specular) {
        if (receiver)
            *pathChain = csk::mis::receiver(pdf, IsNonSpecular(flags), specular);
        chains[pixelIndex] = {*pathChain, pdf};
        cones[pixelIndex] = cones[pixelIndex].Scattered(p, pdf, specular);
    }
    // A scatter in a medium at _p_ starts the path's chain, its phase pdf the chain's pb
    PBRT_CPU_GPU
    void AtScatter(int pixelIndex, Point3f p, Float pdf) {
        chains[pixelIndex] = {csk::mis::scatter(pdf), pdf};
        cones[pixelIndex] = cones[pixelIndex].Scattered(p, pdf, false);
    }
    // Whether NEE from a vertex with _pathChain_ is weighed: past a caster whose
    // caustic the photons hold too
    PBRT_CPU_GPU
    bool Lit(csk::mis::Chain pathChain) const {
        return csk::mis::lit(pathChain, maxDepth);
    }
    // W_l [CK20 eq. 8] for NEE that Lit weighs
    PBRT_CPU_GPU
    Float NEEWeight(csk::mis::Chain pathChain, Light light, const LightSampleContext &ctx,
                    Vector3f wi, Float bsdfPdf) const {
        return csk::mis::light_weight(pathChain.pb, Pl(light, ctx, wi, bsdfPdf, false));
    }

    // Queues a receiver's pick, with what shades the photon it picks
    template <typename WorkItem, typename ConcreteBxDF>
    PBRT_CPU_GPU void QueuePick(const WorkItem &w, const ConcreteBxDF &bxdf,
                                const MaterialEvalContext &ctx, Camera camera,
                                const Transform &movingFromCamera,
                                const SampledWavelengths &lambda, int wavefrontDepth) {
#ifdef PBRT_IS_GPU_CODE
        HybridReceiver &q = receivers[atomicAdd(receiverCount, 1u)];
#else
        HybridReceiver &q = receivers[(*receiverCount)++];
#endif
        q.vp.Set(Point3f(w.pi), w.wo, ctx.ns, ctx.dpdus, bxdf, w.beta,
                 lambda.SecondaryTerminated());
        q.r_u = w.r_u;
        // The pick's radius: the pixel's width there [CK20 6.1, 6.2.1], by pbrt's camera
        // differentials at one sample a pixel, or the path's cone where wider
        Vector3f dpdx, dpdy;
        camera.Approximate_dp_dxy(movingFromCamera.ApplyInverse(Point3f(w.pi)),
                                  movingFromCamera.ApplyInverse(w.n), w.time, 1, &dpdx,
                                  &dpdy);
        q.r = std::max((Length(dpdx) + Length(dpdy)) / 2,
                       cones[w.pixelIndex].Radius(Point3f(w.pi)));
        q.u = u[w.pixelIndex];
        q.credit = 1;
        q.pixelIndex = w.pixelIndex;
        q.depth = wavefrontDepth;
    }

    // A camera segment that scatters is a beam query, if a photon can count from this
    // depth (ShadeBeams, ShadePoints). It culls past an exponential distance at half the
    // least extinction [CK20 6.2.2].
    template <typename WorkItem>
    PBRT_CPU_GPU void QueueBeams(const WorkItem &w, const Ray &ray, Float tMax,
                                 const SampledWavelengths &lambda, RNG &rng,
                                 int wavefrontDepth) {
        if (!beamQueries || wavefrontDepth + 2 > maxDepth)
            return;
        MediumProperties mp = ray.medium.SamplePoint(ray.o, lambda);
        if (!mp.sigma_s)
            return;
        HybridBeamQuery &q = beamQueries[w.pixelIndex];
        Float length = Length(ray.d), uWidth = rng.Uniform<Float>();
        Float sigmaCull = (mp.sigma_a + mp.sigma_s).MinComponentValue() / 2;
        Float tFar = tMax * length;
        if (sigmaCull > 0)
            tFar =
                std::min(tFar, csk::beam::cull_distance(sigmaCull, rng.Uniform<Float>()));
        Vector3f d = ray.d / length;
        if (points)  // the photons' own radii [Jarosz et al. 2008, 4]: r0 = dr = 0
            q.ray = {{ray.o.x, ray.o.y, ray.o.z}, {d.x, d.y, d.z}, 0, tFar};
        else
            q.window = {{ray.o.x, ray.o.y, ray.o.z}, {d.x, d.y, d.z}, 0, tFar, uWidth};
        q.beta = w.beta;
        q.r_u = w.r_u;
        q.medium = ray.medium;
        q.sigmaCull = sigmaCull;
        q.depth = wavefrontDepth;
        q.terminated = lambda.SecondaryTerminated();
    }

    // The film's radiance: the path's own with its beams', then its photons that ended
    // at the hero wavelength, which the film takes alone if the path's own did, else as
    // one of NSpectrumSamples
    PBRT_CPU_GPU
    SampledSpectrum Radiance(const SOA<PixelSampleState> &state, int pixelIndex) const {
        SampledSpectrum L = state.L[pixelIndex];
        if (beamL)
            for (int c = 0; c < NSpectrumSamples; ++c)
                L[c] += beamL[pixelIndex * NSpectrumSamples + c];
        SampledSpectrum cameraRayWeight = state.cameraRayWeight[pixelIndex];
        SampledSpectrum Lw = L * cameraRayWeight;
        Lw[0] += heroL[pixelIndex] * cameraRayWeight[0] *
                 (state.lambda[pixelIndex].SecondaryTerminated() ? 1 : NSpectrumSamples);
        return Lw;
    }

    // A caustic photon passes casters and ends at its first receiver, where it is stored
    // if it has passed any: its host bits hold its wavefront depth, and whether its
    // secondary wavelengths ended. Returns whether it ended.
    template <typename WorkItem>
    PBRT_CPU_GPU bool PhotonAtSurface(const WorkItem &w, Point3f p, BxDFFlags flags,
                                      int wavefrontDepth) {
        HybridPhotonPath &path = paths[w.pixelIndex];
        path.distance += Distance(path.last, p);
        path.last = p;
        if (!IsDiffuse(flags))
            return false;
        if (w.depth > 0) {
            // nvcc 12.1 rejects braced-list arguments in this template
            csk::Deposit d{
                csk::Vec3f(p.x, p.y, p.z), path.radius + path.spread * path.distance,
                uint16_t(wavefrontDepth << 1 | w.lambda.SecondaryTerminated())};
            HybridPhoton r{w.wo, w.beta, w.r_u, path.pl, path.guide};
            photonSlots.store(w.pixelIndex, d, r);
        }
        return true;
    }
    // A photon's pl at its first caster, as the camera path sees it coming from the
    // receiver's side
    PBRT_CPU_GPU
    void AtFirstCaster(int slot, const LightSampleContext &ctx, Vector3f wo,
                       Float bsdfPdf, bool specular) {
        HybridPhotonPath &path = paths[slot];
        path.pl = Pl(path.light, ctx, wo, bsdfPdf, specular);
    }
    // A photon past a caster stores a beam along a segment that scatters, whatever the
    // tracking drew [CK20 6.2]: to the surface, its transmittance analytic, or where it
    // escapes, to the hero's _collision_
    template <typename WorkItem>
    PBRT_CPU_GPU void AppendBeam(const WorkItem &w, const Ray &ray, Float tMax,
                                 pstd::optional<Point3f> collision,
                                 const SampledWavelengths &lambda, uint64_t photon,
                                 int wavefrontDepth) {
        if (!beams || w.depth <= 0 || !(tMax < Infinity || collision) ||
            !ray.medium.SamplePoint(ray.o, lambda).sigma_s)
            return;
#ifdef PBRT_IS_GPU_CODE  // the hybrid runs on the GPU alone
        const HybridPhotonPath &path = paths[w.pixelIndex];
        bool isShort = tMax == Infinity;
        Point3f p1 = isShort ? *collision : ray(tMax);
        Float radius =
            path.radius + path.spread * (path.distance + Distance(path.last, ray.o));
        uint16_t bits = wavefrontDepth << 2 | isShort << 1 | lambda.SecondaryTerminated();
        csk::Vec3f start(ray.o.x, ray.o.y, ray.o.z), end(p1.x, p1.y, p1.z);
        beamSlots.append(photon * maxDepth + wavefrontDepth,
                         {start, end, radius, 0, bits, path.spread},
                         {w.beta, w.r_u, path.pl, path.guide, ray.medium.ptr()});
#endif
    }

    // With "media" "points", a photon past a caster is stored at its first collision in a
    // scattering medium, its flux over the hero's collision density T_maj[0] sigma_maj[0]
    // (the library's docs/reference/conventions.md, Volume photons: c = sigma_t), each
    // wavelength's T_maj in it; r_u takes each wavelength's collision pdf over the hero's
    template <typename WorkItem>
    PBRT_CPU_GPU void StorePoint(const WorkItem &w, Point3f p, Vector3f d,
                                 const SampledSpectrum &beta, const SampledSpectrum &r_u,
                                 const SampledSpectrum &T_maj,
                                 const SampledSpectrum &sigma_maj, bool scattering,
                                 const SampledWavelengths &lambda, Medium medium,
                                 int wavefrontDepth) {
        if (!points || w.depth <= 0 || !scattering)
            return;
        Float pr = T_maj[0] * sigma_maj[0];
        const HybridPhotonPath &path = paths[w.pixelIndex];
        pointSlots.store(w.pixelIndex,
                         {csk::Vec3f(p.x, p.y, p.z), 0,
                          uint16_t(wavefrontDepth << 1 | lambda.SecondaryTerminated())},
                         {-Normalize(d), beta * T_maj / pr, r_u * T_maj * sigma_maj / pr,
                          path.pl, path.guide, medium.ptr()});
    }

    // hybrid.cpp
    void Init(WavefrontPathIntegrator &w, const BasicScene &scene,
              pstd::span<const Light> lights, const std::vector<Material> &materials,
              const std::map<std::string, Material> &namedMaterials,
              const std::map<std::string, Medium> &media, Allocator alloc);
    // Pass _iter_'s photons and map, before its camera paths
    void PhotonPass(WavefrontPathIntegrator &w, int iter);
    // After depth _wavefrontDepth_'s material kernels: its picks and media queries
    void Shade(WavefrontPathIntegrator &w, int iter, int wavefrontDepth);
    // Picks a photon at each receiver the material kernels queued, and adds it
    void ShadePicks(WavefrontPathIntegrator &w, int iter);
    // Adds each beam the media kernel's queries meet [CK20 6.2]
    void ShadeBeams(WavefrontPathIntegrator &w, int iter);
    // With "media" "points": adds each photon whose disc a query's ray crosses, the beam
    // radiance estimate [Jarosz et al. 2008, eq. 21]
    void ShadePoints(WavefrontPathIntegrator &w, int iter);
    template <typename Photons>
    void ShadePointPairs(WavefrontPathIntegrator &w, int iter, Photons photons);

    int maxDepth = 0;
    LightSampler nee;  // pbrt's, whose pdfs W_l weighs
    HybridChain *chains = nullptr;
    HybridCone *cones = nullptr;
    HybridCone start;  // each camera path's cone at the eye
    Float *u = nullptr;  // each pixel slot's pick uniform at the current depth
    HybridReceiver *receivers = nullptr;
    uint32_t *receiverCount = nullptr;
    HybridPhotonPath *paths = nullptr;
    // Each pixel slot's photons that ended at the hero wavelength, summed there; the film
    // weighs them by the path's own wavelengths' end
    AtomicFloat *heroL = nullptr;
    // With media: each pixel slot's query a depth, and its beams' or points' radiance,
    // NSpectrumSamples a slot, which the film adds
    HybridBeamQuery *beamQueries = nullptr;
    AtomicFloat *beamL = nullptr;
    csk::BeamSlots<HybridBeam> beamSlots;
    // With media, "string media": "points" (the default), photon points and the beam
    // radiance estimate [Jarosz et al. 2008], or "beams", CK20's
    bool beams = false, points = false;
    csk::PhotonSlots<HybridPoint> pointSlots;
    csk::PhotonSlots<HybridPhoton> photonSlots;
    csk::guide::GuideView guide;
    pstd::vector<Light> *guideLights = nullptr;  // the guide's lights, by id
    LightSampler power;                          // the guide's prior
    // "string guidecredit": "picked" (the default) credits the picked photon's cell with
    // the pick's sum, in expectation each cell's credits within the pick's radius; "seen"
    // has the pick credit every photon within its own radius (CK20 6.1)
    bool seenCredit = false;
    // "string guide": "off" (the default, emission by light power, no credits) or "learn"
    bool learn = false;
    // The library's objects, which only the host touches (hybrid.cpp)
    struct Host;
    Host *host = nullptr;
};

}  // namespace pbrt

#endif  // PBRT_WAVEFRONT_HYBRID_H
