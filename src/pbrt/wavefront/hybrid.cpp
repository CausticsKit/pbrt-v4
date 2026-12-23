// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): the CK20 hybrid's passes on --gpu (hybrid.h).

#include <pbrt/pbrt.h>

#include <pbrt/cameras.h>
#include <pbrt/lights.h>
#include <pbrt/lightsamplers.h>
#include <pbrt/materials.h>
#include <pbrt/media.h>
#include <pbrt/scene.h>
#include <pbrt/util/cskprofile.h>
#include <pbrt/util/lowdiscrepancy.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/wavefront/causticskit.h>
#include <pbrt/wavefront/hybrid.h>

#include <causticskit/radius.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace pbrt {

// The library's objects: the guide, built and learning on the device; the photons'
// store; with media, the beams and their map or the points and theirs, and the pairs a
// find finds
struct WavefrontHybrid::Host : CausticsKitDevice {
    Host(WavefrontPathIntegrator &w, const ParameterDictionary &parameters, bool beams)
        : CausticsKitDevice(w, parameters, beams), guide(gpu) {
        Check(bool(guide));
    }

    csk::Guide guide;
    csk::PhotonDeposits<HybridPhoton> photons;
    csk::BeamDeposits<HybridBeam> beams;
    csk::BeamMap beamMap;
    csk::PhotonDeposits<HybridPoint> points;
    csk::PhotonMap pointMap;
    csk::GpuPairs pairs;
    // An iteration's photon time and pick weights, computed before the render: on Windows
    // the host may not read managed memory (the camera, the film, Spectra::Y()) while a
    // kernel runs
    std::vector<Float> photonTime;
    std::vector<SampledSpectrum> pickY;
};

void WavefrontHybrid::Init(WavefrontPathIntegrator &w, const BasicScene &scene,
                           pstd::span<const Light> lights,
                           const std::vector<Material> &materials,
                           const std::map<std::string, Material> &namedMaterials,
                           const std::map<std::string, Medium> &media, Allocator alloc) {
    const ParameterDictionary &parameters = scene.integrator.parameters;
    if (w.haveSubsurface || Options->interactive)
        ErrorExit(&scene.integrator.loc,
                  "\"caustics_solver\" does not yet support subsurface scattering or "
                  "--interactive.");
    // A mix resolves at random by (p, wo), so a photon and a camera path would classify
    // the same point apart
    auto refuseMix = [&](Material m) {
        if (m.Is<MixMaterial>())
            ErrorExit(&scene.integrator.loc,
                      "\"caustics_solver\" does not support \"mix\" materials.");
    };
    for (Material m : materials)
        refuseMix(m);
    for (const auto &m : namedMaterials)
        refuseMix(m.second);
    // Both estimates need the camera segment's transmittance, beams the photon's too:
    // analytic only in homogeneous media
    for (const auto &[name, medium] : media)
        if (!medium.Is<HomogeneousMedium>())
            ErrorExit(&scene.integrator.loc,
                      "\"caustics_solver\" supports \"homogeneous\" media only; medium "
                      "\"%s\" is not.",
                      name);
    int photonsPerIteration = w.photons->perIteration;
    maxDepth = w.maxDepth;
    nee = w.lightSampler;

    // The guide without casters: a pair a light, over the light's whole emission, its
    // prior PowerLightSampler's, as pbrt's SPPM emits (Kern et al. 2026, 4.1). The guide
    // leaves out a pair of prior 0.
    guideLights = alloc.new_object<pstd::vector<Light>>(alloc);
    power = LightSampler::Create("power", lights, alloc);
    std::vector<CSKEmitter> emitters;
    std::vector<float> priors;
    for (Light light : lights) {
        emitters.push_back({uint32_t(guideLights->size()),
                            uint32_t(light.Type() == LightType::Infinite)});
        priors.push_back(power.PMF(light));
        guideLights->push_back(light);
    }

    // A pass's photons in batches of a ray queue
    int maxQueueSize = w.maxQueueSize;
    int slots = std::min(maxQueueSize, photonsPerIteration);
    paths = alloc.allocate_object<HybridPhotonPath>(slots);
    chains = alloc.allocate_object<HybridChain>(maxQueueSize);
    cones = alloc.allocate_object<HybridCone>(maxQueueSize);
    u = alloc.allocate_object<Float>(maxQueueSize);
    heroL = alloc.allocate_object<AtomicFloat>(maxQueueSize);
    receivers = alloc.allocate_object<HybridReceiver>(maxQueueSize);
    receiverCount = alloc.new_object<uint32_t>(0);
    if (!media.empty()) {
        beamQueries = alloc.allocate_object<HybridBeamQuery>(maxQueueSize);
        beamL =
            alloc.allocate_object<AtomicFloat>(size_t(maxQueueSize) * NSpectrumSamples);
    }
    const Camera &camera = w.camera;
    Float time = camera.SampleTime(0.5f);
    const CameraTransform &transform = camera.GetCameraTransform();
    Point3f eye = transform.RenderFromCamera(Point3f(0, 0, 0), time);
    Vector3f axis = Normalize(transform.RenderFromCamera(Vector3f(0, 0, 1), time));
    // The pixel's width along the axis, affine in the distance (orthographic: constant)
    auto width = [&](Float t) {
        Vector3f dpdx, dpdy;
        camera.Approximate_dp_dxy(eye + t * axis, Normal3f(-axis), time, 1, &dpdx, &dpdy);
        return (Length(dpdx) + Length(dpdy)) / 2;
    };
    Float w1 = width(1), w2 = width(2);
    start = {eye, std::max<Float>(0, 2 * w1 - w2), std::max<Float>(0, w2 - w1)};

    std::vector<Float> photonTime;
    std::vector<SampledSpectrum> pickY;
    for (int iter = 0; iter < w.samplesPerPixel; ++iter) {
        photonTime.push_back(camera.SampleTime(RadicalInverse(2, iter)));
        // The pick weighs a photon by its luminance at the pass's wavelengths
        SampledWavelengths lambda = w.photons->Lambda(w.film, iter);
        pickY.push_back(Spectra::Y().Sample(lambda) / lambda.PDF() /
                        (NSpectrumSamples * CIE_Y_integral));
    }

    std::string credit = parameters.GetOneString("guidecredit", "picked");
    if (credit != "picked" && credit != "seen")
        ErrorExit(&scene.integrator.loc, "\"guidecredit\": \"%s\" is not picked or seen.",
                  credit);
    seenCredit = credit == "seen";
    std::string mode = parameters.GetOneString("guide", "off");
    if (mode != "learn" && mode != "off")
        ErrorExit(&scene.integrator.loc, "\"guide\": \"%s\" is not learn or off.", mode);
    learn = mode == "learn";
    // "integer guideres": a tile's side at most; 0 lifts the bound (CK20 4.3's size)
    int guideRes = parameters.GetOneInt("guideres", 16);
    if (guideRes < 0)
        ErrorExit(&scene.integrator.loc, "\"guideres\": %d is negative.", guideRes);
    if (!learn && guideRes != 16)
        Warning(&scene.integrator.loc,
                "\"guideres\" has no effect with \"guide\" \"off\".");
    // "string media": "points" (the default) or "beams", CK20's
    std::string mediaEstimate = parameters.GetOneString("media", "points");
    if (mediaEstimate != "beams" && mediaEstimate != "points")
        ErrorExit(&scene.integrator.loc, "\"media\": \"%s\" is not beams or points.",
                  mediaEstimate);
    points = !media.empty() && mediaEstimate == "points";
    beams = !media.empty() && !points;

    host = new Host(w, parameters, beams);
    host->photonTime = std::move(photonTime);
    host->pickY = std::move(pickY);
    CSKCaster everywhere{0xFFFFFFFFu, {0, 0, 0}, Infinity};
    csk::GuideDesc guideDesc =
        learn ? csk::GuideDesc::pairs(emitters.data(), uint32_t(emitters.size()),
                                      &everywhere, 1, priors.data(),
                                      guideRes ? uint32_t(guideRes) : 0xFFFFFFFFu)
              : csk::GuideDesc::power(emitters.data(), uint32_t(emitters.size()),
                                      priors.data());
    // guideRes^2 cells a light (0: no bound), or CK20 4.3's N / 4 over the lights of
    // nonzero prior where fewer
    guideDesc.n_photons = photonsPerIteration;
    host->Check(host->guide.build(guideDesc));
    guide = host->guide.view();
    // Each photon stored once at most
    csk::DepositsDesc photonDesc;
    photonDesc.capacity = photonsPerIteration;
    photonDesc.slots = uint32_t(slots);
    host->photons = csk::PhotonDeposits<HybridPhoton>(host->gpu, photonDesc);
    host->Check(bool(host->photons));
    photonSlots = host->photons.slots();
    if (media.empty())
        return;
    if (points) {
        // Each photon stored once at most, at its collision or its receiver; the points'
        // map is a tree or, with "rtcores", a GAS, as the photons'
        host->points = csk::PhotonDeposits<HybridPoint>(host->gpu, photonDesc);
        host->pairs = csk::GpuPairs(host->gpu);
        host->Check(host->points && host->pairs);
        pointSlots = host->points.slots();
        csk::PhotonMapDesc pointDesc;
        pointDesc.gpu.accel = host->rtcores ? CSK_GPU_ACCEL_GAS : CSK_GPU_ACCEL_NONE;
        host->pointMap = csk::PhotonMap(host->gpu, pointDesc);
        host->Check(bool(host->pointMap));
        return;
    }

    // A photon appends a beam a depth at most, so the batch's slots never overflow. The
    // map, the library's default IAS, floors a beam's width at the pixel's footprint, the
    // eye's angle a pixel times the distance [CK20 6.2.1], here at unit distance on the
    // camera's axis.
    csk::DepositsDesc beamDesc;
    beamDesc.slots = uint32_t(slots);
    host->beams = csk::BeamDeposits<HybridBeam>(host->gpu, beamDesc);
    host->pairs = csk::GpuPairs(host->gpu);
    host->Check(host->beams && host->pairs);
    beamSlots = host->beams.slots();
    csk::BeamMapDesc mapDesc;
    mapDesc.pixel_footprint = {{eye.x, eye.y, eye.z}, w1};
    host->beamMap = csk::BeamMap(host->gpu, mapDesc);
    host->Check(bool(host->beamMap));
}

void WavefrontHybrid::PhotonPass(WavefrontPathIntegrator &w, int iter) {
    if (iter < 0 || iter >= int(host->photonTime.size()))
        ErrorExit("\"caustics_solver\": --debugstart reaches sample %d of %d.", iter,
                  w.samplesPerPixel);
    // A pass's beams that do not fit the device refuse the render
    auto checkBeams = [&](bool ok) {
        if (ok)
            return;
        std::string message;
        host->gpu.error(&message);
        ErrorExit("CausticsKit: %s. A lower \"photonsperiteration\" stores fewer beams.",
                  message);
    };
    // A photon map a sample, as CK20's photons a pixel sample; the guide learns from a
    // pass's credits after CK20's pass n, at n^2 samples [CK20 eqs. 6-7, 5]
    int n = int(std::lround(std::sqrt(Float(iter))));
    if (learn && iter > 0 && n * n == iter) {
        host->Check(PBRT_PROFILED("CausticsKit: guide update", host->guide.update(n)));
        guide = host->guide.view();
    }

    WavefrontPhotons photons = *w.photons;
    int photonsPerIteration = photons.perIteration;
    Float time = host->photonTime[iter];
    for (int batch = 0; batch < photonsPerIteration; batch += photonSlots.n) {
        int nPhotons = std::min<int>(photonSlots.n, photonsPerIteration - batch);
        RayQueue *rayQueue = w.photons->StartBatch(w, iter, batch);
        Film film = w.film;
        w.ParallelFor(
            "Emit hybrid photons", nPhotons, PBRT_CPU_GPU_LAMBDA(int i) {
                // SPPM's dimensions but the first, the light, which the guide picks
                PhotonSampler photonSampler = photons.Sampler(i, 1);
                Point2f u0 = photonSampler.Get2D(), u1 = photonSampler.Get2D();
                csk::guide::Sample l =
                    csk::guide::sample(guide, {u0.x, u0.y}, {u1.x, u1.y});
                if (!l)
                    return;
                Light light = (*guideLights)[l.light];
                // The guided sample is the one that sends the photon somewhere: a point
                // or area light's direction, a distant or infinite light's disk point
                bool delta = IsDeltaLight(light.Type());
                Point2f uPoint(l.u_point.x, l.u_point.y), uDir(l.u_dir.x, l.u_dir.y);
                SampledWavelengths lambda = photons.Lambda(film, iter);
                pstd::optional<LightLeSample> les = light.SampleLe(
                    delta ? uDir : uPoint, delta ? uPoint : uDir, lambda, time);
                if (!les || les->pdfPos == 0 || les->pdfDir == 0 || !les->L)
                    return;
                SampledSpectrum beta =
                    les->AbsCosTheta(les->ray.d) * les->L /
                    (les->pdfPos * les->pdfDir * l.density * photonsPerIteration);
                if (!beta)
                    return;
                // Its footprint [CK20 eq. 5]: a cone from a light at a point, a disk
                // from a distant or infinite one
                bool fromDisk = light.Type() == LightType::DeltaDirection ||
                                light.Type() == LightType::Infinite;
                Float pdf = l.density * photonsPerIteration *
                            (fromDisk ? les->pdfPos : les->pdfDir);
                Float width = 1 / std::sqrt(Pi * pdf);
                paths[i] = {
                    light,      l.id, fromDisk ? width : 0, fromDisk ? 0 : width, 0,
                    les->ray.o, 0};
                rayQueue->PushIndirectRay(les->ray, 0, LightSampleContext(), beta,
                                          SampledSpectrum(1.f), SampledSpectrum(1.f),
                                          lambda, 1, false, false, i);
            });
        PBRT_PROFILED("CausticsKit: photon trace", w.photons->Follow(w, [&](int) {
            if (beams)
                checkBeams(host->beams.compact());
            return true;
        }));
        host->Check(PBRT_PROFILED("CausticsKit: photon compact",
                                  host->photons.compact(nPhotons)));
        if (points)
            host->Check(PBRT_PROFILED("CausticsKit: point compact",
                                      host->points.compact(nPhotons)));
    }
    host->Check(PBRT_PROFILED("CausticsKit: photon map build",
                              host->map.build(host->photons, csk::Radius::deposited())));
    // A point's radius from its 16 nearest, the library's Knn [Jarosz et al. 2008, 4]
    if (points)
        host->Check(
            PBRT_PROFILED("CausticsKit: point map build",
                          host->pointMap.build(host->points, csk::Radius::knn())));
    else if (beams)
        checkBeams(PBRT_PROFILED("CausticsKit: beam map build",
                                 host->beamMap.build(host->beams)));
}

void WavefrontHybrid::Shade(WavefrontPathIntegrator &w, int iter, int wavefrontDepth) {
    // None is queued past maxDepth - 2
    if (wavefrontDepth + 2 > maxDepth)
        return;
    ShadePicks(w, iter);
    if (points)
        ShadePoints(w, iter);
    else if (beams)
        ShadeBeams(w, iter);
}

void WavefrontHybrid::ShadePicks(WavefrontPathIntegrator &w, int iter) {
    constexpr uint32_t stride = sizeof(HybridReceiver);
    csk::GpuQueries queries;
    queries.x = &receivers->vp.p.x;
    queries.r = &receivers->r;
    queries.x_stride = queries.r_stride = stride;
    queries.count = w.maxQueueSize;

    csk::GpuPickDesc desc;
    const SampledSpectrum &Y = host->pickY[iter];
    desc.energy.offset = offsetof(HybridPhoton, beta);
    desc.energy.channels = NSpectrumSamples;
    for (int c = 0; c < NSpectrumSamples; ++c)
        desc.energy.coeffs[c] = Y[c];
    desc.u = &receivers->u;
    desc.index = &receivers->index;
    desc.scale = &receivers->scale;
    desc.credit = &receivers->credit;
    desc.u_stride = desc.index_stride = desc.scale_stride = desc.credit_stride = stride;
    desc.guide_offset = offsetof(HybridPhoton, guide);
    desc.count = receiverCount;
    host->Check(PBRT_PROFILED(
        "CausticsKit: pick",
        host->map.pick(queries, desc, learn && seenCredit ? &host->guide : nullptr)));

    Float passScale = PassScale(iter, w.samplesPerPixel);
    csk::Records<HybridPhoton> records = host->map.records<HybridPhoton>();
    SOA<SampledSpectrum> pixelL = w.pixelSampleState.L;
    bool picked = learn && !seenCredit;
    csk::guide::FeedbackView feedback = host->guide.feedback();
    if (passScale != 0 || picked)
        w.ParallelFor(
            "Shade hybrid picks", w.maxQueueSize, PBRT_CPU_GPU_LAMBDA(int k) {
                const HybridReceiver &q = receivers[k];
                if (uint32_t(k) >= *receiverCount || q.index == 0xFFFFFFFFu)
                    return;
                const HybridPhoton &photon = records[q.index];
                // The guide's credit: the pick's sum, scale x the picked photon's
                // weight, to its cell
                if (picked) {
                    Float energy = 0;
                    for (int c = 0; c < NSpectrumSamples; ++c)
                        energy += Y[c] * photon.beta[c];
                    csk::guide::credit(feedback, csk::guide::Channel::Surface,
                                       photon.guide, q.scale * energy);
                }
                if (passScale == 0)
                    return;
                // None where the camera path would reach the light past maxDepth
                uint16_t bits = records.host_bits(q.index);
                if (q.depth + (bits >> 1) + 1 > maxDepth)
                    return;
                SampledSpectrum f = q.vp.bsdf.f(q.vp.wo, photon.wi);
                if (!f)
                    return;
                Float weight =
                    csk::mis::photon_weight(q.vp.bsdf.PDF(q.vp.wo, photon.wi), photon.pl);
                bool hero = q.vp.secondaryLambdaTerminated || (bits & 1);
                SampledSpectrum L = q.vp.beta * f * photon.beta *
                                    (q.scale * weight * passScale /
                                     SpectralDivisor(hero, q.r_u * photon.r_u));
                // A photon at the hero wavelength alone counts there (pbrt's dispersion)
                if (bits & 1)
                    heroL[q.pixelIndex].Add(L[0]);
                else {
                    SOA<SampledSpectrum> sum = pixelL;  // as a captured copy is const
                    sum[q.pixelIndex] = L + sum[q.pixelIndex];
                }
            });
    w.Do("Reset hybrid picks", PBRT_CPU_GPU_LAMBDA() { *receiverCount = 0; });
}

void WavefrontHybrid::ShadeBeams(WavefrontPathIntegrator &w, int iter) {
    if (host->beamMap.size() == 0)
        return;
    HybridBeamQuery *queries = beamQueries;
    csk::GpuBeamQueries find;
    find.queries = reinterpret_cast<const CSKBeamQuery *>(&queries->window);
    find.stride = sizeof(HybridBeamQuery);
    find.count = w.maxQueueSize;
    csk::BeamMapView<HybridBeam> beams = host->beamMap.view<HybridBeam>();
    csk::guide::FeedbackView feedback = host->guide.feedback();
    Float passScale = PassScale(iter, w.samplesPerPixel);
    WavefrontPhotons photons = *w.photons;
    Film film = w.film;
    // Beam x Beam 1D [JNSJ11 eq. 38; CK20 6.2] for each beam a camera segment meets
    auto shade = [&](uint64_t, uint64_t) {
        csk::PairsView pairs = host->pairs.view();
        ForAllPairs(
            w, "Shade hybrid beams", pairs, PBRT_CPU_GPU_LAMBDA(uint32_t pair) {
                uint32_t slot = pairs.query(pair);
                const HybridBeamQuery &q = queries[slot];
                uint32_t b = pairs.deposit(pair);
                const HybridBeam &beam = beams[b];
                csk::beam::Hit h;
                // A kernel straddling two media takes its own medium's beams alone
                if (beam.medium != q.medium.ptr() || beams.visit(b, q.window, h) <= 0)
                    return;
                const csk::beam::Header &header = beams.headers[b];
                csk::Vec3f x = header.p0 + h.dir * h.s;
                // The paths' wavelengths to the bit: the host's atanh is not the device's
                SampledWavelengths lambda = photons.Lambda(film, iter);
                MediumProperties mp =
                    q.medium.SamplePoint(Point3f(x.x, x.y, x.z), lambda);
                SampledSpectrum sigma_t = mp.sigma_a + mp.sigma_s;
                // A short beam reaches s with the hero's survival, which it divides out,
                // and r_u takes [Novak et al. 2018, 5.2.2]
                bool isShort = header.host_bits & 2;
                SampledSpectrum sigma_b =
                    isShort ? sigma_t - SampledSpectrum(sigma_t[0]) : sigma_t;
                SampledSpectrum Tb = Exp(-sigma_b * h.s);
                SampledSpectrum flux = beam.beta * Tb, r_u = beam.r_u;
                if (isShort)
                    r_u *= Tb;
                // The guide's credit: the photon's throughput at the hit [CK20 eq. 6],
                // its own spectral MIS estimate, spread by the 1D kernel
                Float kernel = h.k / h.sin_theta;
                bool hero = header.host_bits & 1;
                Float credit = flux.y(lambda) * kernel / SpectralDivisor(hero, r_u);
                if (learn)
                    csk::guide::credit(feedback, csk::guide::Channel::Beam, beam.guide,
                                       credit);
                if (passScale == 0 || q.depth + (header.host_bits >> 2) + 1 > maxDepth)
                    return;
                Vector3f wo(-q.window.dir.x, -q.window.dir.y, -q.window.dir.z);
                Vector3f wi(-h.dir.x, -h.dir.y, -h.dir.z);
                Float weight = csk::mis::photon_weight(mp.phase.PDF(wo, wi), beam.pl);
                // The camera's cull survival divided out [CK20 6.2.2]
                SampledSpectrum Tc =
                    Exp(-(sigma_t - SampledSpectrum(q.sigmaCull)) * h.d_cam);
                SampledSpectrum L = q.beta * mp.sigma_s * Tc * flux *
                                    (mp.phase.p(wo, wi) * kernel * weight * passScale /
                                     SpectralDivisor(q.terminated || hero, q.r_u * r_u));
                if (hero)
                    heroL[slot].Add(L[0]);
                else
                    for (int c = 0; c < NSpectrumSamples; ++c)
                        beamL[slot * NSpectrumSamples + c].Add(L[c]);
            });
    };
    host->Check(PBRT_PROFILED("CausticsKit: beam pairs",
                              host->beamMap.find_pairs(find, host->pairs, shade)));
    w.ParallelFor(
        "Reset hybrid beam queries", w.maxQueueSize,
        PBRT_CPU_GPU_LAMBDA(int i) { queries[i].window.t_far = -1; });
}

void WavefrontHybrid::ShadePoints(WavefrontPathIntegrator &w, int iter) {
    if (host->pointMap.size() == 0)
        return;
    // A pair's photon from the tree walk's view, or the GAS's
    if (host->pointMap.handle())
        ShadePointPairs(w, iter, host->pointMap.photons<HybridPoint>());
    else
        ShadePointPairs(w, iter, host->pointMap.view<HybridPoint>());
    HybridBeamQuery *queries = beamQueries;
    w.ParallelFor(
        "Reset hybrid point queries", w.maxQueueSize,
        PBRT_CPU_GPU_LAMBDA(int i) { queries[i].ray.t1 = -Infinity; });
}

// The beam radiance estimate [Jarosz et al. 2008, eq. 21] over the map's _photons_,
// weighed as ShadeBeams weighs a beam
template <typename Photons>
void WavefrontHybrid::ShadePointPairs(WavefrontPathIntegrator &w, int iter,
                                      Photons photons) {
    HybridBeamQuery *queries = beamQueries;
    csk::GpuRayQueries find;
    find.queries = reinterpret_cast<const CSKRayQuery *>(&queries->ray);
    find.stride = sizeof(HybridBeamQuery);
    find.count = w.maxQueueSize;
    csk::Records<HybridPoint> records = host->pointMap.records<HybridPoint>();
    csk::guide::FeedbackView feedback = host->guide.feedback();
    Float passScale = PassScale(iter, w.samplesPerPixel);
    WavefrontPhotons lambdas = *w.photons;
    Film film = w.film;
    auto shade = [&](uint64_t, uint64_t) {
        csk::PairsView pairs = host->pairs.view();
        ForAllPairs(
            w, "Shade hybrid points", pairs, PBRT_CPU_GPU_LAMBDA(uint32_t pair) {
                uint32_t slot = pairs.query(pair);
                const HybridBeamQuery &q = queries[slot];
                uint32_t i = pairs.deposit(pair);
                const HybridPoint &point = records[i];
                // A kernel straddling two media takes its own medium's photons alone
                if (point.medium != q.medium.ptr())
                    return;
                // A 2D box kernel, the ray find's, at the photon's distance from the ray
                // within its own radius
                csk::RayVisit h = csk::ray_visit(photons, i, q.ray, csk::Kernel::Uniform);
                if (h.w <= 0)
                    return;
                SampledWavelengths lambda = lambdas.Lambda(film, iter);
                Point3f x(q.ray.o.x + q.ray.d.x * h.t, q.ray.o.y + q.ray.d.y * h.t,
                          q.ray.o.z + q.ray.d.z * h.t);
                MediumProperties mp = q.medium.SamplePoint(x, lambda);
                SampledSpectrum sigma_t = mp.sigma_a + mp.sigma_s;
                uint16_t bits = records.host_bits(i);
                bool hero = bits & 1;
                // The guide's credit: the photon's throughput spread by the kernel, its
                // own spectral MIS estimate [CK20 eq. 6], on the Surface channel, as the
                // library credits volume points (its docs/guides/volumes.md)
                Float credit =
                    point.beta.y(lambda) * h.w / SpectralDivisor(hero, point.r_u);
                if (learn)
                    csk::guide::credit(feedback, csk::guide::Channel::Surface,
                                       point.guide, credit);
                if (passScale == 0 || q.depth + (bits >> 1) + 1 > maxDepth)
                    return;
                Vector3f wo(-q.ray.d.x, -q.ray.d.y, -q.ray.d.z);
                Float weight =
                    csk::mis::photon_weight(mp.phase.PDF(wo, point.wi), point.pl);
                // The camera's cull survival divided out [CK20 6.2.2]
                SampledSpectrum Tc = Exp(-(sigma_t - SampledSpectrum(q.sigmaCull)) * h.t);
                SampledSpectrum L =
                    q.beta * mp.sigma_s * Tc * point.beta *
                    (mp.phase.p(wo, point.wi) * h.w * weight * passScale /
                     SpectralDivisor(q.terminated || hero, q.r_u * point.r_u));
                if (hero)
                    heroL[slot].Add(L[0]);
                else
                    for (int c = 0; c < NSpectrumSamples; ++c)
                        beamL[slot * NSpectrumSamples + c].Add(L[c]);
            });
    };
    host->Check(PBRT_PROFILED("CausticsKit: point pairs",
                              host->pointMap.find_pairs(find, host->pairs, shade)));
}

}  // namespace pbrt
