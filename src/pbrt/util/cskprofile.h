// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): phase timers for profiling the fork's SPPM and CK20
// hybrid, and SPPM's dump for the library's bench, in the build with the CMake option
// PBRT_CSK_PROFILE (csk/prof/run.py). Without it both macros leave only the host's own
// code, so the default build is unchanged.

#ifndef PBRT_UTIL_CSKPROFILE_H
#define PBRT_UTIL_CSKPROFILE_H

#ifdef PBRT_CSK_PROFILE

#include <pbrt/pbrt.h>

#include <pbrt/util/error.h>
#include <pbrt/util/file.h>
#include <pbrt/util/float.h>
#include <pbrt/util/parallel.h>
#include <pbrt/util/print.h>
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/util.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

// Code in the profiling build only
#define PBRT_PROFILING(...) __VA_ARGS__
// An expression timed as a kernel of pbrt's GPU profile (--stats), "description"'s row
#define PBRT_PROFILED(description, ...) \
    pbrt::ProfiledCall(description, [&] { return __VA_ARGS__; })

namespace pbrt {

// One SPPM iteration's wall-clock seconds by phase, on the thread that starts them, and
// its counts. When it goes out of scope it prints them as one JSON line, "sppm-prof
// {...}", which csk/prof/run.py reads.
class PhaseTimes {
  public:
    explicit PhaseTimes(int iteration) : iteration(iteration) {}
    PhaseTimes(const PhaseTimes &) = delete;
    PhaseTimes &operator=(const PhaseTimes &) = delete;

    ~PhaseTimes() {
        Begin(nullptr);
        std::string json;
        for (const auto &s : seconds)
            json += StringPrintf("%s\"%s\": %.9f", json.empty() ? "" : ", ", s.first,
                                 s.second);
        json = StringPrintf("\"iter\": %d, \"seconds\": {%s}", iteration, json);
        for (const auto &c : counts)
            json += StringPrintf(", \"%s\": %.17g", c.first, c.second);
        fprintf(stderr, "sppm-prof {%s}\n", json.c_str());
    }

    // Ends the running phase and starts _name_, or none
    void Begin(const char *name) {
        Clock::time_point now = Clock::now();
        if (phase)
            seconds[phase] += std::chrono::duration<double>(now - start).count();
        phase = name;
        start = now;
    }
    void Add(const char *name, double value) { counts[name] += value; }

    // The pixels' visible points (P), photon pairs (the sum of m) and radii
    template <typename Pixels>
    void CountPixels(const Pixels &pixels) {
        double P = 0, pairs = 0, rMin = Infinity, rMax = 0;
        for (const auto &p : pixels) {
            P += bool(p.vp.beta);
            pairs += p.m;
            rMin = std::min<double>(rMin, p.radius);
            rMax = std::max<double>(rMax, p.radius);
        }
        counts["P"] = P;
        counts["pairs"] = pairs;
        counts["rMin"] = rMin;
        counts["rMax"] = rMax;
    }

  private:
    using Clock = std::chrono::steady_clock;
    int iteration;
    const char *phase = nullptr;
    Clock::time_point start;
    std::map<std::string, double> seconds, counts;
};

// SPPM_DUMP=dir, under a library lookup: iterations 1, 32 and 64 for the library's bench
// (its bench/README.md), as float32: <film>-it<k>.vp, (x, y, z, r) per visible point, and
// .ph, (x, y, z) per deposit, the visible-points style's queries; under photons also
// -kept.ph, the deposits the cull stores, beside a copy of the .vp, -kept.vp
class SPPMDump {
  public:
    SPPMDump(int iteration, const std::string &film, bool photons) : photons(photons) {
        const char *dir = getenv("SPPM_DUMP");
        if (dir && (iteration == 1 || iteration == 32 || iteration == 64)) {
            std::string stem = RemoveExtension(film);
            name = StringPrintf("%s/%s-it%d", dir,
                                stem.substr(stem.find_last_of('/') + 1), iteration);
        }
    }

    // A deposit at x (csk::Vec3f), and whether _cull_ (a csk::CullMaskView) stores it
    template <typename Vec3, typename Cull>
    void Deposit(const Vec3 &x, const Cull &cull) {
        if (name.empty())
            return;
        std::vector<float> &h = hits.Get();
        h.insert(h.end(), {x.x, x.y, x.z});
        if (photons && cull.keeps(x)) {
            std::vector<float> &k = kept.Get();
            k.insert(k.end(), {x.x, x.y, x.z});
        }
    }

    // The visible points, with the radius of their kind's search
    template <typename Pixels>
    void Write(const Pixels &pixels, Float volumeRadius) {
        if (name.empty())
            return;
        std::vector<float> vps;
        for (const auto &p : pixels)
            if (p.vp.beta)
                vps.insert(vps.end(), {float(p.vp.p.x), float(p.vp.p.y), float(p.vp.p.z),
                                       float(p.vp.phase ? volumeRadius : p.radius)});
        WriteFloats(name + ".vp", vps);
        WriteFloats(name + ".ph", Merge(hits));
        if (photons) {
            WriteFloats(name + "-kept.vp", vps);
            WriteFloats(name + "-kept.ph", Merge(kept));
        }
    }

  private:
    static std::vector<float> Merge(ThreadLocal<std::vector<float>> &perThread) {
        std::vector<float> all;
        perThread.ForAll(
            [&](std::vector<float> &v) { all.insert(all.end(), v.begin(), v.end()); });
        return all;
    }
    static void WriteFloats(const std::string &path, const std::vector<float> &v) {
        if (!std::ofstream(path, std::ios::binary)
                 .write((const char *)v.data(), v.size() * sizeof(float)))
            Warning("SPPM_DUMP: cannot write \"%s\"", path);
    }

    bool photons;
    std::string name;
    ThreadLocal<std::vector<float>> hits, kept;
};

// The library's counters for a whole render, "sppm-prof-total {...}"
template <typename Device>
void PrintDeviceStats(const Device &device) {
    std::string json;
    for (const char *name :
         {"device.dispatches", "photon_map.deposits", "photon_map.build_seconds",
          "photon_map.take_seconds", "photon_map.copy_seconds", "photon_map.top_seconds",
          "photon_map.bottom_seconds", "photon_map.payload_seconds",
          "photon_map.radius_seconds", "photon_map.reach_seconds"})
        json += StringPrintf("%s\"%s\": %.17g", json.empty() ? "" : ", ", name,
                             device.stat(name));
    fprintf(stderr, "sppm-prof-total {%s}\n", json.c_str());
}

// Runs _call_, work on the default stream, between two events of pbrt's GPU profile, as
// GPUParallelFor times a kernel; the stop event is recorded when _call_ returns
template <typename F>
auto ProfiledCall(const char *description, F &&call) {
#ifdef PBRT_BUILD_GPU_RENDERER
    struct Stop {
        cudaEvent_t event;
        ~Stop() { cudaEventRecord(event); }
    };
    std::pair<cudaEvent_t, cudaEvent_t> events = GetProfilerEvents(description);
    cudaEventRecord(events.first);
    Stop stop{events.second};
#endif
    return call();
}

}  // namespace pbrt

#else

#define PBRT_PROFILING(...)
#define PBRT_PROFILED(description, ...) (__VA_ARGS__)

#endif  // PBRT_CSK_PROFILE

#endif  // PBRT_UTIL_CSKPROFILE_H
