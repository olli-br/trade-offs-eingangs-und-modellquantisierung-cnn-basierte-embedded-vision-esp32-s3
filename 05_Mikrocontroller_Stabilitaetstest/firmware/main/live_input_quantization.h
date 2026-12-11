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
//   05_Mikrocontroller_Stabilitaetstest/firmware/main/live_input_quantization.h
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
#include <stdint.h>
#include "test_config.h"
#if TEST_INPUT_BITS == 8
  #if TEST_RECONSTRUCTION != 0
    #error "8 Bit erwartet TEST_RECONSTRUCTION=0"
  #endif
#elif TEST_INPUT_BITS == 4
  #if TEST_RECONSTRUCTION != 1 && TEST_RECONSTRUCTION != 2
    #error "4 Bit erwartet TEST_RECONSTRUCTION=1 oder 2"
  #endif
#else
  #error "Nicht unterstuetzte Eingangsbitbreite"
#endif

static inline uint8_t live_input_gray(uint8_t x)
{
#if TEST_INPUT_BITS == 8
    return x;
#elif TEST_RECONSTRUCTION == 1
    // 4-Bit-Round: q=floor((15*x+127)/255), g=17*q. Exakt M04/Training.
    return (uint8_t)(17u * ((15u * (unsigned)x + 127u) / 255u));
#else
    // 4-Bit-Cut: q=x>>4, g=16*q+8. Direkt ohne Schieben/Entpacken.
    return (uint8_t)((x & 0xF0u) | 0x08u);
#endif
}