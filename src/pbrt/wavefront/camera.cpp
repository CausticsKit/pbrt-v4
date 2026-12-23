// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Modified by CausticsKit (2026): an SPPM iteration's or a hybrid pass's camera rays
// share wavelengths and time.

#include <pbrt/pbrt.h>

#include <pbrt/cameras.h>
#include <pbrt/options.h>
#include <pbrt/samplers.h>
#include <pbrt/util/bluenoise.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/vecmath.h>
#include <pbrt/wavefront/integrator.h>

namespace pbrt {

// WavefrontPathIntegrator Camera Ray Methods
void WavefrontPathIntegrator::GenerateCameraRays(int y0, Transform movingFromCamera,
                                                 int sampleIndex) {
    // Define _generateRays_ lambda function
    auto generateRays = [=](auto sampler) {
        using ConcreteSampler = std::remove_reference_t<decltype(*sampler)>;
        if constexpr (!std::is_same_v<ConcreteSampler, MLTSampler> &&
                      !std::is_same_v<ConcreteSampler, DebugMLTSampler>) {
            // CausticsKit: SPPM's and the hybrid's camera passes have their own kernels
            if (sppm)
                GenerateCameraRays<ConcreteSampler, CausticsPass::SPPMCamera>(
                    y0, movingFromCamera, sampleIndex);
            else if (hybrid)
                GenerateCameraRays<ConcreteSampler, CausticsPass::HybridCamera>(
                    y0, movingFromCamera, sampleIndex);
            else
                GenerateCameraRays<ConcreteSampler, CausticsPass::None>(
                    y0, movingFromCamera, sampleIndex);
        }
    };

    sampler.DispatchCPU(generateRays);
}

template <typename ConcreteSampler, CausticsPass pass>
void WavefrontPathIntegrator::GenerateCameraRays(int y0, Transform movingFromCamera,
                                                 int sampleIndex) {
    RayQueue *rayQueue = CurrentRayQueue(0);
    std::string desc = std::string("Generate camera rays") + CausticsPassName(pass);
    ParallelFor(
        desc.c_str(), maxQueueSize, PBRT_CPU_GPU_LAMBDA(int pixelIndex) {
            if (pass == CausticsPass::HybridCamera)  // CausticsKit
                hybrid->StartPath(pixelIndex);
            // Enqueue camera ray and set pixel state for sample
            // Compute pixel coordinates for _pixelIndex_
            Bounds2i pixelBounds = film.PixelBounds();
            int xResolution = pixelBounds.pMax.x - pixelBounds.pMin.x;
            Point2i pPixel(pixelBounds.pMin.x + pixelIndex % xResolution,
                           y0 + pixelIndex / xResolution);
            pixelSampleState.pPixel[pixelIndex] = pPixel;

            // Test pixel coordinates against pixel bounds
            if (!InsideExclusive(pPixel, pixelBounds))
                return;

            // Initialize _Sampler_ for current pixel and sample
            ConcreteSampler pixelSampler = *sampler.Cast<ConcreteSampler>();
            pixelSampler.StartPixelSample(pPixel, sampleIndex, 0);

            // Sample wavelengths for ray path
            Float lu = pixelSampler.Get1D();
            if (GetOptions().disableWavelengthJitter)
                lu = 0.5f;
            SampledWavelengths lambda = film.SampleWavelengths(lu);

            // Generate _CameraSample_ and corresponding ray
            CameraSample cameraSample = GetCameraSample(pixelSampler, pPixel, filter);
            // CausticsKit, SPPM: an iteration's paths share their wavelengths and their
            // time (SPPMIntegrator::Render), as a hybrid pass's share its photons'
            if (pass != CausticsPass::None) {
                lambda = photons->Lambda(film, sampleIndex);
                cameraSample.time = RadicalInverse(2, sampleIndex);
            }
            pstd::optional<CameraRay> cameraRay =
                camera.GenerateRay(cameraSample, lambda);
            if (cameraRay)
                cameraRay->ray = movingFromCamera(cameraRay->ray);

            // Initialize remainder of _PixelSampleState_ for ray
            pixelSampleState.L[pixelIndex] = SampledSpectrum(0.f);
            pixelSampleState.lambda[pixelIndex] = lambda;
            pixelSampleState.filterWeight[pixelIndex] = cameraSample.filterWeight;
            if (initializeVisibleSurface)
                pixelSampleState.visibleSurface[pixelIndex] = VisibleSurface();

            // Enqueue camera ray for intersection tests
            if (cameraRay) {
                rayQueue->PushCameraRay(cameraRay->ray, lambda, pixelIndex);
                pixelSampleState.cameraRayWeight[pixelIndex] = cameraRay->weight;
            } else
                pixelSampleState.cameraRayWeight[pixelIndex] = SampledSpectrum(0);
        });
}

}  // namespace pbrt
