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
//   05_Mikrocontroller_Stabilitaetstest/firmware/main/vorverarbeitung.h
//
// Autor:    Oliver Braun
// GitHub:   https://github.com/olli-br
// Webseite: http://olli-br.de
// Jahr:     2026
//
// Copyright (c) 2026 Oliver Braun
// SPDX-License-Identifier: MIT
// Lizenztext: LICENSE im Hauptordner des Repositorys
// =============================================================================



#pragma once
#include <cstddef>
#include <cstdint>

struct LanczosPlan {
    int src_size;              
    int dst_size;              
    int ksize;                 
    int precision_bits;        
    const int32_t* coeffs;     
    const int16_t* bounds;     
};

size_t vv_zwischenpuffer_bytes(const LanczosPlan& plan);

bool vv_zuschnitt_lanczos(const uint8_t* frame, int frame_w, int frame_h,
                          const LanczosPlan& plan, uint8_t* tmp, uint8_t* out,
                          uint32_t* summe);

uint32_t vv_bildsumme(const uint8_t* bild, int pixel);