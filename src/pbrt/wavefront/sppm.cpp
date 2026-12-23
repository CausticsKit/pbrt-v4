// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): SPPM's passes on --gpu (sppm.h).

#include <pbrt/pbrt.h>

#include <pbrt/bxdfs.h>
#include <pbrt/cameras.h>
#include <pbrt/film.h>
#include <pbrt/lights.h>
#include <pbrt/lightsamplers.h>
#include <pbrt/media.h>
#include <pbrt/scene.h>
#include <pbrt/util/cskprofile.h>
#include <pbrt/util/image.h>
#include <pbrt/util/lowdiscrepancy.h>
#include <pbrt/util/stats.h>
#include <pbrt/wavefront/causticskit.h>
#include <pbrt/wavefront/sppm.h>

#include <causticskit/radius.h>

#include <algorithm>

namespace pbrt {

// The CPU integrator's counters that a host thread can keep
STAT_COUNTER("Stochastic Progressive Photon Mapping/Photon paths followed", photonPaths);
STAT_MEMORY_COUNTER("Memory/SPPM Pixels", pixelMemoryBytes);
STAT_COUNTER("Stochastic Progressive Photon Mapping/Visible points indexed",
             visiblePointsIndexed);
STAT_COUNTER("Stochastic Progressive Photon Mapping/Photons stored", photonsStored);

// The library's objects on pbrt's CUDA device: the stores the kernels deposit into, the
// map, the cull mask and the pairs.
struct WavefrontSPPM::Host : CausticsKitDevice {
    Host(WavefrontPathIntegrator &w, const ParameterDictionary &parameters, Float radius,
         Float volumeRadius)
        : CausticsKitDevice(w, parameters), volumeRadius(volumeRadius) {
        cull = csk::CullMask(gpu, radius);
        pairs = csk::GpuPairs(gpu);
        Check(cull && pairs);
    }

    // _n_ slots for the kernels to deposit into, with a store that holds up to _waves_
    // times as many, halved while the device refuses it, as run_passes halves a pass: a
    // smaller store only builds and credits more often
    template <typename R>
    csk::PhotonSlots<R> AllocateSlots(csk::PhotonDeposits<R> &deposits, int n,
                                      int waves) const {
        csk::DepositsDesc desc;
        desc.slots = uint32_t(n);
        for (;; waves /= 2) {
            desc.capacity = int64_t(n) * waves;
            deposits = csk::PhotonDeposits<R>(gpu, desc);
            if (deposits || waves == 1)
                break;
            (void)gpu.error();  // the refusal, which a smaller store answers
        }
        Check(bool(deposits));
        return deposits.slots();
    }

    csk::PhotonDeposits<uint32_t> visiblePoints;  // each with its pixel's index
    csk::PhotonDeposits<Photon> photons;
    csk::CullMask cull;
    csk::GpuPairs pairs;
    // The radius of the visible points in media at an iteration: r0 shrunk in 3D by
    // alpha = 4 / (d + 4) = 4/7, from Knaus and Zwicker 2011's rates
    Float VolumeRadius(int iter) const {
        return csk::radius::global(volumeRadius, Float(4) / Float(7), uint32_t(iter), 3);
    }
    const Float volumeRadius;
};

void WavefrontSPPM::Init(WavefrontPathIntegrator &w, const BasicScene &scene,
                         pstd::span<const Light> lights, Allocator alloc) {
    const ParameterDictionary &parameters = scene.integrator.parameters;
    if (w.haveSubsurface)
        ErrorExit(&scene.integrator.loc,
                  "\"sppm\" on the wavefront integrator does not support subsurface "
                  "scattering.");
    if (Options->interactive)
        ErrorExit("\"sppm\" on the wavefront integrator does not support --interactive.");

    // The CPU integrator's "grid" is the visible-points style on pbrt's own grid.
    std::string lookup = parameters.GetOneString("lookup", "photons");
    if (lookup == "grid") {
        Warning(&scene.integrator.loc,
                "The wavefront integrator has no \"grid\" lookup; using "
                "\"visiblepoints\", the same estimate where there are no media.");
        lookup = "visiblepoints";
    }
    if (lookup != "visiblepoints" && lookup != "photons")
        ErrorExit(&scene.integrator.loc,
                  "%s: SPPM lookup unknown; use \"visiblepoints\" or \"photons\".",
                  lookup);
    photonStoring = lookup == "photons";
    maxDepth = w.maxDepth;
    haveMedia = w.haveMedia;

    pixelBounds = w.film.PixelBounds();
    int nPixels = pixelBounds.Area();
    colorSpace = scene.filmColorSpace;

    pixels = pstd::span<Pixel>(alloc.allocate_object<Pixel>(nPixels), nPixels);
    Float radius = parameters.GetOneFloat("radius", 1.f);
    for (Pixel &pixel : pixels) {
        alloc.construct(&pixel);
        pixel.radius = radius;
    }
    pixelMemoryBytes += nPixels * sizeof(Pixel);

    shootLightSampler = LightSampler::Create("power", lights, alloc);

    host =
        new Host(w, parameters, radius, parameters.GetOneFloat("volumeradius", radius));
#ifdef PBRT_BUILD_GPU_RENDERER  // SPPM runs with --gpu only
    // In device memory, as WavefrontPhotons::base
    Float r0 = host->VolumeRadius(0);
    CUDA_CHECK(cudaMalloc(&volumeRadius, sizeof(Float)));
    CUDA_CHECK(cudaMemcpy(volumeRadius, &r0, sizeof(Float), cudaMemcpyHostToDevice));
#endif
    visiblePointSlots = host->AllocateSlots(host->visiblePoints, nPixels, 1);
    // A batch stores a photon a path and depth past the first at most; visiblepoints
    // finds its pairs a depth at a time
    photonSlots = host->AllocateSlots(host->photons,
                                      std::min(w.maxQueueSize, w.photons->perIteration),
                                      photonStoring ? std::max(1, w.maxDepth - 1) : 1);
    photonCull = host->cull.view();
}

void WavefrontSPPM::PhotonPass(WavefrontPathIntegrator &w, int iter) {
    int perIteration = w.photons->perIteration;
    host->Check(host->visiblePoints.compact(pixels.size()));
    // The next camera pass's volume radius
    Float r = host->VolumeRadius(iter + 1);
    w.Do("Set SPPM volume radius", PBRT_CPU_GPU_LAMBDA() { *volumeRadius = r; });
    if (!photonStoring) {
        // visiblepoints: the map holds the visible points, each with its pixel's
        // radius, and each depth's photons find their pairs
        host->Check(PBRT_PROFILED(
            "CausticsKit: SPPM map build",
            host->map.build(host->visiblePoints, csk::Radius::deposited())));
        visiblePointsIndexed += host->map.size();
        TracePhotons(w, iter, 0, perIteration);
    } else {
        // photons: the map holds the photons of a range, which run_passes halves where
        // the store or the device's memory runs out, and the visible points find their
        // pairs
        host->Check(host->map.run_passes(
                        host->photons, perIteration, csk::Radius::per_query(),
                        [&](uint64_t first, uint64_t last) {
                            TracePhotons(w, iter, first, last);
                        },
                        [&](uint64_t, uint64_t) {
                            photonsStored += host->map.size();
                            CreditPairs(w, iter);
                        }) &&
                    host->visiblePoints.clear());
    }
    host->Check(host->cull.clear());
    photonPaths += perIteration;
    UpdatePixels(w, iter);
}

void WavefrontSPPM::TracePhotons(WavefrontPathIntegrator &w, int iter, int64_t first,
                                 int64_t last) {
    Camera camera = w.camera;
    Film film = w.film;
    WavefrontPhotons photons = *w.photons;
    for (int64_t batch = first; batch < last; batch += w.maxQueueSize) {
        // Emit the batch's photons (SPPMIntegrator::Render, "Follow photon path")
        int nPhotons = std::min<int64_t>(w.maxQueueSize, last - batch);
        RayQueue *rayQueue = w.photons->StartBatch(w, iter, batch);
        w.ParallelFor(
            "Emit SPPM photons", nPhotons, PBRT_CPU_GPU_LAMBDA(int i) {
                PhotonSampler photonSampler = photons.Sampler(i, 0);
                // Choose light to shoot photon from
                Float ul = photonSampler.Get1D();
                pstd::optional<SampledLight> sampledLight = shootLightSampler.Sample(ul);
                if (!sampledLight)
                    return;
                Light light = sampledLight->light;
                Float p_l = sampledLight->p;

                // Compute sample values for photon ray leaving light source
                Point2f uLight0 = photonSampler.Get2D();
                Point2f uLight1 = photonSampler.Get2D();
                Float uLightTime = camera.SampleTime(RadicalInverse(2, iter));

                // Generate _photonRay_ from light source and initialize _beta_
                SampledWavelengths lambda = photons.Lambda(film, iter);
                pstd::optional<LightLeSample> les =
                    light.SampleLe(uLight0, uLight1, lambda, uLightTime);
                if (!les || les->pdfPos == 0 || les->pdfDir == 0 || !les->L)
                    return;
                SampledSpectrum beta = (les->AbsCosTheta(les->ray.d) * les->L) /
                                       (p_l * les->pdfPos * les->pdfDir);
                if (!beta)
                    return;
                rayQueue->PushIndirectRay(les->ray, 0, LightSampleContext(), beta,
                                          SampledSpectrum(1.f), SampledSpectrum(1.f),
                                          lambda, 1, false, false, i);
            });

        // Depth 0 stores none. visiblepoints credits each depth's pairs; for photons a
        // store that overflows ends the trace, which run_passes repeats over half the
        // range.
        bool traced = true;
        w.photons->Follow(w, [&](int depth) {
            if (depth == 0)
                return true;
            if (!photonStoring) {
                host->Check(host->photons.compact(nPhotons));
                CreditPairs(w, iter);
                host->Check(host->photons.clear());
                return true;
            }
            return traced = host->photons.compact(nPhotons);
        });
        if (!traced)
            return;
    }
}

// Credits each pair of a photon and a visible point whose ball holds it, as the CPU
// integrator's gather does. The photons are the find's queries and the visible points
// the map's (visiblepoints), or the reverse (photons).
void WavefrontSPPM::CreditPairs(WavefrontPathIntegrator &w, int iter) {
    Film film = w.film;
    WavefrontPhotons photons = *w.photons;
    csk::PhotonArrays<Photon> stored = host->photons.arrays();
    csk::PhotonArrays<uint32_t> visible = host->visiblePoints.arrays();
    csk::Records<Photon> records =
        photonStoring ? host->map.records<Photon>() : csk::records(stored);
    csk::Records<uint32_t> pixelOf =
        photonStoring ? csk::records(visible) : host->map.records<uint32_t>();
    auto credit = [&](uint64_t, uint64_t) {
        csk::PairsView pairs = host->pairs.view();
        ForAllPairs(
            w, "Credit SPPM pairs", pairs, PBRT_CPU_GPU_LAMBDA(uint32_t pair) {
                uint32_t i = photonStoring ? pairs.deposit(pair) : pairs.query(pair);
                uint32_t j = photonStoring ? pairs.query(pair) : pairs.deposit(pair);
                // A photon's bits: its secondary wavelengths terminated (1), and in a
                // medium (2), which only a visible point there takes
                uint16_t bits = records.host_bits(i);
                Pixel &pixel = pixels[pixelOf[j]];
                bool volume = bits & 2;
                if (haveMedia && volume != bool(pixel.vp.phase))
                    return;
                SampledWavelengths lambda = photons.Lambda(film, iter);
                if (bits & 1)
                    lambda.TerminateSecondary();
                pixel.AddPhotons(
                    pixel.vp.PhotonFlux(film, records[i].wi, records[i].beta,
                                        records[i].r_u, lambda, volume),
                    volume ? 0 : 1);
            });
    };
    host->Check(
        PBRT_PROFILED("CausticsKit: SPPM pairs",
                      host->map.find_pairs(photonStoring ? csk::GpuQueries(visible)
                                                         : csk::GpuQueries(stored),
                                           host->pairs, credit)));
}

void WavefrontSPPM::UpdatePixels(WavefrontPathIntegrator &w, int iter) {
    int photonsPerIteration = w.photons->perIteration;
    // The volume estimate's kernel: a ball of the iteration's radius (Jensen and
    // Christensen 1998), its photons the iteration's
    Float volumeKernel =
        1 / (photonsPerIteration * Float(4) / 3 * Pi * Pow<3>(host->VolumeRadius(iter)));
    w.ParallelFor(
        "Update SPPM pixels", pixels.size(), PBRT_CPU_GPU_LAMBDA(int i) {
            // Update pixel values from this pass's photons
            Pixel &p = pixels[i];
            if (p.vp.phase) {
                // In a medium: the iteration's volume estimate joins the camera passes'
                // radiance, which is averaged over the iterations as it is
                p.Ld += RGB(p.Phi_i[0], p.Phi_i[1], p.Phi_i[2]) * volumeKernel;
                for (int c = 0; c < 3; ++c)
                    p.Phi_i[c] = (Float)0;
                p.vp.phase = nullptr;
            } else if (int m = p.m; m > 0) {
                csk::radius::sppm_update(p.radius, p.n, p.tau, uint32_t(m),
                                         RGB(p.Phi_i[0], p.Phi_i[1], p.Phi_i[2]),
                                         Float(2) / Float(3));
                p.m = 0;
                for (int c = 0; c < 3; ++c)
                    p.Phi_i[c] = (Float)0;
            }
            // Reset _VisiblePoint_ in pixel
            p.vp.beta = SampledSpectrum(0.);
            p.vp.bsdf = BSDF();

            // Compute radiance _L_ for SPPM pixel
            uint64_t np = (uint64_t)(iter + 1) * (uint64_t)photonsPerIteration;
            p.L = p.Ld / (iter + 1) + p.tau / (np * Pi * Sqr(p.radius));
        });
}

PBRT_CPU_GPU
RGB WavefrontSPPM::Pixel::VisiblePoint::PhotonFlux(Film film, Vector3f wi,
                                                   SampledSpectrum photonBeta, Float r_u,
                                                   SampledWavelengths photonLambda,
                                                   bool volume) const {
    if (secondaryLambdaTerminated)
        photonLambda.TerminateSecondary();
    // A credit at the hero alone takes the photon's hero weight, without its MIS
    if (!photonLambda.SecondaryTerminated())
        photonBeta /= r_u;
    SampledSpectrum f = volume ? SampledSpectrum(phase.p(wo, wi)) : bsdf.f(wo, wi);
    return film.ToOutputRGB(beta * (photonBeta * f), photonLambda);
}

void WavefrontSPPM::WriteImage(const WavefrontPathIntegrator &w, ImageMetadata metadata) {
    Image rgbImage(PixelFormat::Float, Point2i(pixelBounds.Diagonal()), {"R", "G", "B"});

    pbrt::ParallelFor2D(pixelBounds, [&](Point2i pPixel) {
        RGB L = pixels[PixelIndex(pPixel)].L;
        rgbImage.SetChannels(Point2i(pPixel - pixelBounds.pMin), {L.r, L.g, L.b});
    });

    metadata.pixelBounds = pixelBounds;
    metadata.fullResolution = w.film.FullResolution();
    metadata.colorSpace = colorSpace;
    rgbImage.Write(w.film.GetFilename(), metadata);
}

}  // namespace pbrt
