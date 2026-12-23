// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): the photon batches that SPPM and the CK20 hybrid share
// (photons.h).

#include <pbrt/pbrt.h>

#include <pbrt/wavefront/integrator.h>
#include <pbrt/wavefront/photons.h>

namespace pbrt {

RayQueue *WavefrontPhotons::StartBatch(WavefrontPathIntegrator &w, int iter,
                                       int64_t batch) {
    uint64_t first = uint64_t(iter) * uint64_t(perIteration) + batch;
    uint64_t *base = this->base;
    RayQueue *rayQueue = w.CurrentRayQueue(0);
    w.Do(
        "Start photon batch", PBRT_CPU_GPU_LAMBDA() {
            rayQueue->Reset();
            *base = first;
        });
    return rayQueue;
}

void WavefrontPhotons::Follow(WavefrontPathIntegrator &w,
                              const std::function<bool(int)> &afterDepth) {
    // Follow photon paths through scene and record intersections
    for (int depth = 0; depth < w.maxDepth; ++depth) {
        RayQueue *nextQueue = w.NextRayQueue(depth);
        auto *mediumSampleQueue = w.mediumSampleQueue;
        auto *mediumScatterQueue = w.mediumScatterQueue;
        auto *escapedRayQueue = w.escapedRayQueue;
        auto *hitAreaLightQueue = w.hitAreaLightQueue;
        auto *basicEvalMaterialQueue = w.basicEvalMaterialQueue;
        auto *universalEvalMaterialQueue = w.universalEvalMaterialQueue;
        w.Do(
            "Reset queues before tracing photons", PBRT_CPU_GPU_LAMBDA() {
                nextQueue->Reset();
                // The camera pass's last depth leaves medium work queued
                if (mediumSampleQueue)
                    mediumSampleQueue->Reset();
                if (mediumScatterQueue)
                    mediumScatterQueue->Reset();
                if (escapedRayQueue)
                    escapedRayQueue->Reset();
                hitAreaLightQueue->Reset();
                basicEvalMaterialQueue->Reset();
                universalEvalMaterialQueue->Reset();
            });
        w.aggregate->IntersectClosest(
            w.maxQueueSize, w.CurrentRayQueue(depth), w.escapedRayQueue,
            w.hitAreaLightQueue, w.basicEvalMaterialQueue, w.universalEvalMaterialQueue,
            w.mediumSampleQueue, nextQueue);
        w.SampleMediumInteraction<CausticsPass::Photons>(depth);
        w.EvaluateMaterialsAndBSDFs<CausticsPass::Photons>(depth, Transform());
        if (!afterDepth(depth))
            return;
    }
}

}  // namespace pbrt
