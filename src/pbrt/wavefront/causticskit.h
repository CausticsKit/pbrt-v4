// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): the library's device and photon map on pbrt's, and a loop
// over a find's pairs, for sppm.cpp and hybrid.cpp.

#ifndef PBRT_WAVEFRONT_CAUSTICSKIT_H
#define PBRT_WAVEFRONT_CAUSTICSKIT_H

#include <pbrt/pbrt.h>

#include <pbrt/options.h>
#include <pbrt/paramdict.h>
#include <pbrt/util/error.h>
#include <pbrt/wavefront/integrator.h>
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/optix/aggregate.h>
// Before the library's, whose GpuDeviceDesc then takes OptiX's function table; nvcc's
// <optix.h> has the device API only
#include <optix_function_table.h>
#endif

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <string>

namespace pbrt {

// The library's device on pbrt's CUDA device, and a photon map there. With "rtcores" the
// map is a GAS on pbrt's OptiX context, searched on RT cores; else its tree. Beam maps
// are OptiX's alone, so _beams_ takes the context too.
struct CausticsKitDevice {
    CausticsKitDevice(WavefrontPathIntegrator &w, const ParameterDictionary &parameters,
                      bool beams = false) {
        rtcores = parameters.GetOneBool("rtcores", false);
#ifdef PBRT_BUILD_GPU_RENDERER
        if (rtcores || beams)
            optixContext = static_cast<OptiXAggregate *>(w.aggregate)->Context();
        // Resident first, as the device's AUTO budget reads what is free
        w.PrefetchGPUAllocations();
#endif
        csk::GpuDeviceDesc gpuDesc;
        gpuDesc.cuda_device = Options->gpuDevice.value_or(0);
        gpuDesc.optix_context = optixContext;
        gpu = csk::Device(gpuDesc);
        Check(bool(gpu));
        csk::PhotonMapDesc mapDesc;
        mapDesc.gpu.accel = rtcores ? CSK_GPU_ACCEL_GAS : CSK_GPU_ACCEL_NONE;
        map = csk::PhotonMap(gpu, mapDesc);
        Check(bool(map));
    }
    void Check(bool ok) const {
        if (ok)
            return;
        // A device that was not made reports the error that kept it from being made
        std::string message;
        gpu.error(&message);
        ErrorExit("CausticsKit: %s", message);
    }

    bool rtcores = false;
    void *optixContext = nullptr;
    csk::Device gpu;
    csk::PhotonMap map;
};

// Runs _func_ over a find's pairs, in launches of an int's count of items
template <typename F>
void ForAllPairs(WavefrontPathIntegrator &w, const char *description,
                 csk::PairsView pairs, F func) {
    constexpr uint32_t kLaunch = 1u << 30;
    for (uint64_t k0 = 0; k0 < pairs.count; k0 += kLaunch)
        w.ParallelFor(
            description, int(std::min<uint64_t>(kLaunch, pairs.count - k0)),
            // As Do's: PBRT_CPU_GPU_LAMBDA's *this is ill-formed in a free function;
            // mutable, as func may be
            [=] PBRT_CPU_GPU(int k) mutable { func(uint32_t(k0 + k)); });
}

}  // namespace pbrt

#endif  // PBRT_WAVEFRONT_CAUSTICSKIT_H
