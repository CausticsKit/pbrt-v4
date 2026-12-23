// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0
// Added by CausticsKit (2026): upstream's duplicate credits put back into SPPM's library
// lookups (CAUSTICSKIT.md, "Differences from upstream pbrt"), in the build with the CMake
// option PBRT_CSK_ORACLE_DUPS, for csk/c4/c4.py's c4 and dups gates. Evidence, not a fix.
// Without the option both macros leave only the host's own code.

#ifndef PBRT_CPU_ORACLEDUPS_H
#define PBRT_CPU_ORACLEDUPS_H

#ifdef PBRT_CSK_ORACLE_DUPS

#include <pbrt/pbrt.h>

#include <pbrt/cpu/integrators.h>
#include <pbrt/util/containers.h>
#include <pbrt/util/hash.h>
#include <pbrt/util/math.h>
#include <pbrt/util/vecmath.h>

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Code in the dups build only
#define PBRT_ORACLE_DUPS(...) __VA_ARGS__
// A lookup's visitor _visit_, called as often as upstream's grid credits each pair
#define PBRT_ORACLE_DUPS_VISITOR(wrap, visit, ...) wrap(visit, __VA_ARGS__)

namespace pbrt {

// Upstream's grid for one iteration's visible points (master 20e41fd, integrators.cpp
// 2997-3019), which tells how often upstream credits a pair: as often as its photon's
// bucket lists the visible point, after upstream's tests (in the grid's bounds, d^2 <=
// r^2), so 0 where they fail. SPPM_DUPS=once credits a pair those tests take once. The
// lookups must find every such pair, so they search 1.001 times wider. Surface pairs
// only: upstream's grid holds no media.
template <typename Pixel>
class OracleDups {
  public:
    // Under SPPM_DUPS, a library lookup prints its iteration's credits when this goes
    // out of scope
    OracleDups(const Array2D<Pixel> &pixels, int hashSize, int iteration,
               SPPMLookup lookup)
        : pixels(pixels), hashSize(hashSize), iteration(iteration) {
        tag = lookup == SPPMLookup::VisiblePoints ? "dups-vp"
              : lookup == SPPMLookup::Photons     ? "dups-ph"
                                                  : nullptr;
        const char *mode = getenv("SPPM_DUPS");
        once = mode && !strcmp(mode, "once");
        Float maxRadius = 0;
        for (const Pixel &pixel : pixels) {
            if (!pixel.vp.beta)
                continue;
            Bounds3f vpBound = Expand(Bounds3f(pixel.vp.p), pixel.radius);
            gridBounds = Union(gridBounds, vpBound);
            maxRadius = std::max(maxRadius, pixel.radius);
        }
        Vector3f diag = gridBounds.Diagonal();
        Float maxDiag = MaxComponentValue(diag);
        int baseGridRes = int(maxDiag / maxRadius);
        for (int i = 0; i < 3; ++i)
            gridRes[i] = std::max<int>(baseGridRes * diag[i] / maxDiag, 1);
    }
    OracleDups(const OracleDups &) = delete;
    OracleDups &operator=(const OracleDups &) = delete;

    ~OracleDups() {
        if (tag && getenv("SPPM_DUPS"))
            fprintf(stderr, "%s iter %d credits once %lld upstream %lld boundary %lld\n",
                    tag, iteration, (long long)creditsOnce, (long long)creditsUpstream,
                    (long long)creditsBoundary);
    }

    // The visible-points style's visitor, over the visible points near the photon at _p_
    template <typename F>
    auto VisiblePoints(F visit, const csk::PhotonMapView<Pixel *> &vpView, Point3f p) {
        return [this, visit, vpView, p](uint32_t k, float w) {
            const Pixel &pixel = *vpView[k];
            csk::Vec3f d = vpView.balls[k].pos - csk::Vec3f(p.x, p.y, p.z);
            for (int n = pixel.vp.phase ? 1 : Credits(pixel, p, d); n > 0; --n)
                visit(k, w);
        };
    }
    // The photon-storing style's visitor, over the photons near _pixel_'s visible point
    template <typename F, typename Photon>
    auto Photons(F visit, const csk::PhotonMapView<Photon> &photonView,
                 const Pixel &pixel) {
        return [this, visit, photonView, &pixel](uint32_t i, float w) {
            csk::Vec3f x = photonView.balls[i].pos;
            csk::Vec3f d = x - csk::Vec3f(pixel.vp.p.x, pixel.vp.p.y, pixel.vp.p.z);
            for (int n = pixel.vp.phase ? 1 : Credits(pixel, Point3f(x.x, x.y, x.z), d);
                 n > 0; --n)
                visit(i, w);
        };
    }

  private:
    // How often to credit the photon at _x_ to _pixel_. _d_ is the lookup's own offset
    // (node - query): a boundary pair is one whose d^2 < r^2 in float disagrees with
    // upstream's tests (d^2 = r^2, or outside its bounds); it prints its pixel.
    int Credits(const Pixel &pixel, Point3f x, csk::Vec3f d) {
        int n = UpstreamCredits(pixel, x);
        float r = float(pixel.radius);
        if ((csk::length_squared(d) < r * r) != (n > 0)) {
            ++creditsBoundary;
            int i = &pixel - pixels.begin();
            fprintf(stderr, "dups-boundary %d %d\n", i % pixels.XSize(),
                    i / pixels.XSize());
        }
        if (n == 0)
            return 0;
        ++creditsOnce;
        creditsUpstream += n;
        return once ? 1 : n;
    }

    // The visible point's entries in the photon's bucket, as upstream inserts it
    int UpstreamCredits(const Pixel &pixel, Point3f x) const {
        Float r = pixel.radius;
        Point3i pc, pMin, pMax;
        if (!ToGrid(x, &pc) || DistanceSquared(pixel.vp.p, x) > Sqr(r))
            return 0;
        ToGrid(pixel.vp.p - Vector3f(r, r, r), &pMin);
        ToGrid(pixel.vp.p + Vector3f(r, r, r), &pMax);
        int h = Hash(pc) % hashSize, n = 0;
        for (int z = pMin.z; z <= pMax.z; ++z)
            for (int y = pMin.y; y <= pMax.y; ++y)
                for (int xx = pMin.x; xx <= pMax.x; ++xx)
                    n += int(Hash(Point3i(xx, y, z)) % hashSize) == h;
        return n;
    }

    // Upstream's ToGrid on this grid
    bool ToGrid(Point3f p, Point3i *pi) const {
        bool inBounds = true;
        Vector3f pg = gridBounds.Offset(p);
        for (int i = 0; i < 3; ++i) {
            (*pi)[i] = (int)(gridRes[i] * pg[i]);
            inBounds &= (*pi)[i] >= 0 && (*pi)[i] < gridRes[i];
            (*pi)[i] = Clamp((*pi)[i], 0, gridRes[i] - 1);
        }
        return inBounds;
    }

    const Array2D<Pixel> &pixels;
    int hashSize, iteration;
    const char *tag;
    bool once;
    Bounds3f gridBounds;
    int gridRes[3];
    std::atomic<int64_t> creditsOnce{0}, creditsUpstream{0}, creditsBoundary{0};
};

}  // namespace pbrt

#else

#define PBRT_ORACLE_DUPS(...)
#define PBRT_ORACLE_DUPS_VISITOR(wrap, visit, ...) visit

#endif  // PBRT_CSK_ORACLE_DUPS

#endif  // PBRT_CPU_ORACLEDUPS_H
