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
//   05_Mikrocontroller_Stabilitaetstest/firmware/main/kamera.h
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
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int com8, reg04, aec, reg45, gain, ctrl1, quality;
    int wb_r, wb_g, wb_b;
} kamera_register_t;

typedef struct {
    int framesize, quality, brightness, contrast, saturation, sharpness, denoise, special_effect;
    int wb_mode, awb_gain, aec2, ae_level, aec_value, agc_gain, gainceiling, bpc, wpc, raw_gma;
    int lenc, hmirror, vflip, dcw, colorbar, gain_raw, wb_r, wb_g, wb_b;
} kamera_sollwerte_t;

bool kamera_usb_init(void);
bool kamera_usb_write_all(const void *data, size_t length);
const char *kamera_usb_last_error(void);
esp_err_t kamera_init(void);
const char *kamera_init_stage(void);
const char *kamera_sollwerte_setzen(const kamera_sollwerte_t *soll);
bool kamera_register_lesen(kamera_register_t *r);
bool kamera_manuell_fixiert(const kamera_register_t *r);
bool kamera_register_gleich(const kamera_register_t *a, const kamera_register_t *b);
int kamera_belichtung(const kamera_register_t *r);
int kamera_statuszeile(char *buf, size_t len);
bool kamera_frame_senden(const char *kind, const char *id, const uint8_t *pixels,
                         unsigned width, unsigned height);
#ifdef __cplusplus
}
#endif