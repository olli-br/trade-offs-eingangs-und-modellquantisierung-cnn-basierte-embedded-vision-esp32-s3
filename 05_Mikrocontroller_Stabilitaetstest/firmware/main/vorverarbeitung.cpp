// =============================================================================
// Bachelorarbeit | Embedded Vision auf dem ESP32-S3
// =============================================================================
//
// Arbeit:
//   Systematische Analyse der Trade-offs zwischen Eingangs- und
//   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
//   auf einem ESP32-S3-Mikrocontroller
//
// Teilbereich:
//   Mikrocontroller-Stabilitaetstest (Kamera-Dauertest)
//
// Projektpfad:
//   05_Mikrocontroller_Stabilitaetstest/firmware/main/vorverarbeitung.cpp
//
// Autor:    Oliver Braun
// GitHub:   https://github.com/olli-br
// Webseite: http://olli-br.de
// Jahr:     2026
//
// Copyright (c) 2026 Oliver Braun
// SPDX-License-Identifier: MIT AND MIT-CMU
// Lizenztext: LICENSE im Hauptordner des Repositorys
// =============================================================================



// Drittanbieter-Hinweis (angepasste Lanczos-Implementierung):
// Grundlage: Pillow 11.3.0, src/libImaging/Resample.c (MIT-CMU).
// Copyright (c) 1997-2011 by Secret Labs AB
// Copyright (c) 1995-2011 by Fredrik Lundh and contributors
// Copyright (c) 2010 by Jeffrey A. Clark and contributors
// Vollstaendiger Lizenztext ab Repository-Stamm:
// LICENSES/LICENSE-Pillow-11.3.0.txt
// Der obige Copyright-Vermerk gilt fuer die eigenen Anteile.

#include "vorverarbeitung.h"
#include <algorithm>

static inline uint8_t clip8(int32_t value, int precision_bits)
{
    if (value >= ((int32_t)1 << precision_bits << 8)) return 255;
    if (value <= 0) return 0;
    return (uint8_t)(value >> precision_bits);
}

static inline int erste_zeile(const LanczosPlan& p) { return p.bounds[0]; }

static inline int letzte_zeile(const LanczosPlan& p)
{
    const int last = p.dst_size - 1;
    return p.bounds[2 * last] + p.bounds[2 * last + 1];
}

size_t vv_zwischenpuffer_bytes(const LanczosPlan& plan)
{
    return (size_t)(letzte_zeile(plan) - erste_zeile(plan)) * (size_t)plan.dst_size;
}

bool vv_zuschnitt_lanczos(const uint8_t* frame, int frame_w, int frame_h,
                          const LanczosPlan& plan, uint8_t* tmp, uint8_t* out,
                          uint32_t* summe)
{
    const int side = std::min(frame_w, frame_h);
    if (side != plan.src_size) return false;
    const int x0 = (frame_w - side) / 2;
    const int y0 = (frame_h - side) / 2;
    const int first = erste_zeile(plan);
    const int rows = letzte_zeile(plan) - first;
    const int d = plan.dst_size;
    const int k = plan.ksize;
    const int32_t start = (int32_t)1 << (plan.precision_bits - 1);

    for (int r = 0; r < rows; ++r) {
        const uint8_t* src = frame + (size_t)(y0 + first + r) * (size_t)frame_w + (size_t)x0;
        uint8_t* dst = tmp + (size_t)r * (size_t)d;
        for (int xx = 0; xx < d; ++xx) {
            const int xmin = plan.bounds[2 * xx];
            const int xmax = plan.bounds[2 * xx + 1];
            const int32_t* kk = plan.coeffs + (size_t)xx * (size_t)k;
            const uint8_t* s = src + xmin;
            int32_t ss = start;
            for (int x = 0; x < xmax; ++x) ss += (int32_t)s[x] * kk[x];
            dst[xx] = clip8(ss, plan.precision_bits);
        }
    }

    for (int yy = 0; yy < d; ++yy) {
        const int ymin = plan.bounds[2 * yy] - first;
        const int ymax = plan.bounds[2 * yy + 1];
        const int32_t* kk = plan.coeffs + (size_t)yy * (size_t)k;
        for (int xx = 0; xx < d; ++xx) {
            int32_t ss = start;
            for (int y = 0; y < ymax; ++y) {
                ss += (int32_t)tmp[(size_t)(ymin + y) * (size_t)d + (size_t)xx] * kk[y];
            }
            out[(size_t)yy * (size_t)d + (size_t)xx] = clip8(ss, plan.precision_bits);
        }
    }
    if (summe) *summe = vv_bildsumme(out, d * d);
    return true;
}

uint32_t vv_bildsumme(const uint8_t* bild, int pixel)
{
    uint32_t sum = 0;
    for (int i = 0; i < pixel; ++i) sum += bild[i];
    return sum;
}