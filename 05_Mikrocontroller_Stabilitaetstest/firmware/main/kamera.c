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
//   05_Mikrocontroller_Stabilitaetstest/firmware/main/kamera.c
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



#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include <stdbool.h>
#include "esp_err.h"
#include "esp_log.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "bsp/esp32_s3_eye.h"
#include "mbedtls/base64.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "freertos/FreeRTOS.h"
#include "kamera.h"
#define FIRMWARE_REV "CAMERA_STABILITY"

static const char *g_camera_init_stage = "NOT_STARTED";
const char *kamera_init_stage(void) { return g_camera_init_stage; }

bool kamera_usb_init(void)
{
    usb_serial_jtag_driver_config_t usb_cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb_cfg.tx_buffer_size = 1024;
    usb_cfg.rx_buffer_size = 512;
    const esp_err_t err = usb_serial_jtag_driver_install(&usb_cfg);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) return false;
    usb_serial_jtag_vfs_use_driver();
    setvbuf(stdout, NULL, _IONBF, 0);
    return true;
}

static const char *g_usb_last_error = "NONE";
const char *kamera_usb_last_error(void) { return g_usb_last_error; }

bool kamera_usb_write_all(const void *data, size_t length)
{
    g_usb_last_error = "NONE";
    const uint8_t *cursor = (const uint8_t *)data;
    size_t offset = 0;
    int no_progress = 0;
    while (offset < length) {
        if (!usb_serial_jtag_is_connected()) {
            g_usb_last_error = "DISCONNECTED";
            return false;
        }
        const size_t remaining = length - offset;
        const size_t chunk = remaining > 256U ? 256U : remaining;
        const int sent = usb_serial_jtag_write_bytes(cursor + offset,
            chunk, pdMS_TO_TICKS(1000));
        if (sent < 0) {
            g_usb_last_error = "WRITE_NEGATIVE";
            return false;
        }
        if (sent == 0) {
            if (++no_progress >= 20) {
                g_usb_last_error = "NO_WRITE_PROGRESS";
                return false;
            }
            continue;
        }
        no_progress = 0;
        offset += (size_t)sent;
    }
    return true;
}

static esp_err_t switch_camera_size(framesize_t size)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return ESP_FAIL;
    if (s->status.framesize == size) return ESP_OK;
    if (s->set_framesize(s, size) != 0) return ESP_FAIL;
    for (int i = 0; i < 3; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) return ESP_FAIL;
        esp_camera_fb_return(fb);
    }
    return ESP_OK;
}

bool kamera_register_lesen(kamera_register_t *r)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s || !s->get_reg) return false;
    r->com8 = s->get_reg(s, 0x113, 0xff);
    r->reg04 = s->get_reg(s, 0x104, 0xff);
    r->aec = s->get_reg(s, 0x110, 0xff);
    r->reg45 = s->get_reg(s, 0x145, 0xff);
    r->gain = s->get_reg(s, 0x100, 0xff);
    r->ctrl1 = s->get_reg(s, 0x0c3, 0xff);
    r->quality = s->get_reg(s, 0x044, 0xff);
    r->wb_r = s->get_reg(s, 0x0cc, 0xff);
    r->wb_g = s->get_reg(s, 0x0cd, 0xff);
    r->wb_b = s->get_reg(s, 0x0ce, 0xff);
    return r->wb_r >= 0 && r->wb_g >= 0 && r->wb_b >= 0 && r->com8 >= 0 && r->reg04 >= 0 && r->aec >= 0 &&
           r->reg45 >= 0 && r->gain >= 0 && r->ctrl1 >= 0 && r->quality >= 0;
}

int kamera_belichtung(const kamera_register_t *r)
{
    return ((r->reg45 & 0x3f) << 10) | ((r->aec & 0xff) << 2) | (r->reg04 & 3);
}

static int set_raw_exposure(sensor_t *s, int exposure)
{
    if (!s || !s->set_reg || exposure < 0 || exposure > 65535) return -1;
    if (s->set_reg(s, 0x104, 0x03, exposure & 3) != 0 ||
        s->set_reg(s, 0x110, 0xff, (exposure >> 2) & 0xff) != 0 ||
        s->set_reg(s, 0x145, 0x3f, (exposure >> 10) & 0x3f) != 0) return -1;
    s->status.aec_value = exposure;
    return 0;
}

static int gain_index_from_reg(int raw)
{
    static const unsigned char gain_steps[31] = {
        0x00,0x10,0x18,0x30,0x34,0x38,0x3c,0x70,0x72,0x74,
        0x76,0x78,0x7a,0x7c,0x7e,0xf0,0xf1,0xf2,0xf3,0xf4,
        0xf5,0xf6,0xf7,0xf8,0xf9,0xfa,0xfb,0xfc,0xfd,0xfe,0xff
    };
    for (int i = 30; i >= 0; --i) {
        if (raw >= gain_steps[i]) return i;
    }
    return 0;
}

bool kamera_manuell_fixiert(const kamera_register_t *r)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return false;
    return s->status.aec == 0 && s->status.agc == 0 && s->status.awb == 0 &&
           s->status.awb_gain == 1 &&
           (r->com8 & 0x05) == 0 && (r->ctrl1 & 0x0c) == 0x04 &&
           kamera_belichtung(r) == s->status.aec_value;
}

bool kamera_register_gleich(const kamera_register_t *a, const kamera_register_t *b)
{
    return a->com8 == b->com8 && a->reg04 == b->reg04 &&
           a->aec == b->aec && a->reg45 == b->reg45 &&
           a->gain == b->gain && a->ctrl1 == b->ctrl1 &&
           a->wb_r == b->wb_r && a->wb_g == b->wb_g &&
           a->wb_b == b->wb_b;
}

static const char *size_label(framesize_t size)
{
    switch (size) {
        case FRAMESIZE_QVGA: return "320x240";
        case FRAMESIZE_VGA: return "640x480";
        case FRAMESIZE_SVGA: return "800x600";
        case FRAMESIZE_UXGA: return "1600x1200";
        default: return "other";
    }
}

esp_err_t kamera_init(void)
{
    g_camera_init_stage = "BSP_I2C";
    esp_err_t err = bsp_i2c_init();
    if (err != ESP_OK) return err;
    camera_config_t cfg = BSP_CAMERA_DEFAULT_CONFIG;
    cfg.pixel_format = PIXFORMAT_GRAYSCALE;
    cfg.frame_size = FRAMESIZE_UXGA;
    cfg.jpeg_quality = 12;
    cfg.fb_count = 1;
    cfg.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    g_camera_init_stage = "ESP_CAMERA_DRIVER";
    err = esp_camera_init(&cfg);
    if (err != ESP_OK) return err;
    g_camera_init_stage = "SENSOR_HANDLE";
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return ESP_FAIL;
    g_camera_init_stage = "SENSOR_ORIENTATION";
    if (s->set_vflip(s, 1) != 0 || s->set_hmirror(s, 0) != 0) return ESP_FAIL;
    g_camera_init_stage = "SENSOR_SIZE";
    if (switch_camera_size(FRAMESIZE_UXGA) != ESP_OK) return ESP_FAIL;
    g_camera_init_stage = "SENSOR_AUTO";
    if (s->set_exposure_ctrl(s, 1) != 0 || s->set_gain_ctrl(s, 1) != 0 ||
        s->set_whitebal(s, 1) != 0 || s->set_awb_gain(s, 1) != 0) return ESP_FAIL;
    g_camera_init_stage = "CAMERA_WARMUP";
    for (int i = 0; i < 20; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) return ESP_FAIL;
        esp_camera_fb_return(fb);
    }
    g_camera_init_stage = "OK";
    return ESP_OK;
}

const char *kamera_sollwerte_setzen(const kamera_sollwerte_t *v)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return "NO_SENSOR";
    if (v->framesize != FRAMESIZE_UXGA || v->sharpness != 0 || v->denoise != 0 ||
        v->awb_gain != 1 || v->gain_raw < 0 || v->gain_raw > 255 ||
        v->wb_r < 0 || v->wb_r > 255 || v->wb_g < 0 || v->wb_g > 255 || v->wb_b < 0 || v->wb_b > 255 ||
        v->aec_value < 0 || v->aec_value > 65535) {
        return "RESTORE_CAMERA_ARGS";
    }
#define TRY_SETTING(expr) do { if ((expr) != 0) return "RESTORE_SENSOR_WRITE"; } while (0)
    TRY_SETTING(s->set_exposure_ctrl(s, 0));
    TRY_SETTING(s->set_gain_ctrl(s, 0));
    TRY_SETTING(s->set_whitebal(s, 0));
    TRY_SETTING(switch_camera_size((framesize_t)v->framesize));
    TRY_SETTING(s->set_brightness(s, v->brightness));
    TRY_SETTING(s->set_contrast(s, v->contrast));
    TRY_SETTING(s->set_saturation(s, v->saturation));
    TRY_SETTING(s->set_special_effect(s, v->special_effect));
    TRY_SETTING(s->set_wb_mode(s, v->wb_mode));
    TRY_SETTING(s->set_awb_gain(s, v->awb_gain));
    TRY_SETTING(s->set_aec2(s, v->aec2));
    TRY_SETTING(s->set_ae_level(s, v->ae_level));
    TRY_SETTING(set_raw_exposure(s, v->aec_value));
    TRY_SETTING(s->set_agc_gain(s, v->agc_gain));
    TRY_SETTING(s->set_gainceiling(s, (gainceiling_t)v->gainceiling));
    TRY_SETTING(s->set_bpc(s, v->bpc));
    TRY_SETTING(s->set_wpc(s, v->wpc));
    TRY_SETTING(s->set_raw_gma(s, v->raw_gma));
    TRY_SETTING(s->set_lenc(s, v->lenc));
    TRY_SETTING(s->set_hmirror(s, v->hmirror));
    TRY_SETTING(s->set_vflip(s, v->vflip));
    TRY_SETTING(s->set_dcw(s, v->dcw));
    TRY_SETTING(s->set_colorbar(s, v->colorbar));
    TRY_SETTING(s->set_exposure_ctrl(s, 0));
    TRY_SETTING(s->set_gain_ctrl(s, 0));
    TRY_SETTING(s->set_whitebal(s, 0));
    TRY_SETTING(s->set_reg(s, 0x100, 0xff, v->gain_raw));
    TRY_SETTING(s->set_reg(s, 0x0cc, 0xff, v->wb_r));
    TRY_SETTING(s->set_reg(s, 0x0cd, 0xff, v->wb_g));
    TRY_SETTING(s->set_reg(s, 0x0ce, 0xff, v->wb_b));
    s->status.agc_gain = gain_index_from_reg(v->gain_raw);
#undef TRY_SETTING
    kamera_register_t r;
    if (!kamera_register_lesen(&r) || !kamera_manuell_fixiert(&r) ||
        kamera_belichtung(&r) != v->aec_value || r.gain != v->gain_raw ||
        r.wb_r != v->wb_r || r.wb_g != v->wb_g || r.wb_b != v->wb_b) {
        return "RESTORE_SENSOR_VERIFY";
    }
    return NULL;
}

int kamera_statuszeile(char *buf, size_t len)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return snprintf(buf, len, "ERR NO_SENSOR");
    kamera_register_t r;
    if (!kamera_register_lesen(&r)) return snprintf(buf, len, "ERR SENSOR_REGISTER_READ");
    return snprintf(buf, len,
        "OK STATUS pid=0x%04x firmware=" FIRMWARE_REV " frame=%s pixfmt=%s fb_count=1 grab=WHEN_EMPTY fb_location=PSRAM "
        "xclk_hz=%d framesize=%d scale=%d binning=%d quality=%d "
        "brightness=%d contrast=%d saturation=%d sharpness=%d denoise=%d special_effect=%d wb_mode=%d "
        "awb=%d awb_gain=%d aec=%d aec2=%d ae_level=%d aec_value=%d agc=%d agc_gain=%d gainceiling=%d "
        "bpc=%d wpc=%d raw_gma=%d lenc=%d hmirror=%d vflip=%d dcw=%d colorbar=%d "
        "reg_com8=%d reg_reg04=%d reg_aec=%d reg_reg45=%d reg_gain=%d reg_ctrl1=%d reg_quality=%d "
        "reg_wb_r=%d reg_wb_g=%d reg_wb_b=%d reg_manual_ok=%d",
        s->id.PID,
        size_label(s->status.framesize),
        s->pixformat == PIXFORMAT_GRAYSCALE ? "GRAYSCALE" : "MISMATCH",
        s->xclk_freq_hz,
        s->status.framesize, s->status.scale, s->status.binning, s->status.quality,
        s->status.brightness, s->status.contrast, s->status.saturation, s->status.sharpness,
        s->status.denoise, s->status.special_effect, s->status.wb_mode,
        s->status.awb, s->status.awb_gain, s->status.aec, s->status.aec2, s->status.ae_level,
        kamera_belichtung(&r),
        s->status.agc,
        gain_index_from_reg(r.gain),
        s->status.gainceiling,
        s->status.bpc, s->status.wpc, s->status.raw_gma, s->status.lenc,
        s->status.hmirror, s->status.vflip, s->status.dcw, s->status.colorbar,
        r.com8, r.reg04, r.aec, r.reg45, r.gain, r.ctrl1, r.quality,
        r.wb_r, r.wb_g, r.wb_b,
        kamera_manuell_fixiert(&r) ? 1 : 0);
}

static uint32_t frame_checksum(const uint8_t *data, size_t length)
{
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < length; i++) hash = (hash ^ data[i]) * 16777619u;
    return hash;
}

bool kamera_frame_senden(const char *kind, const char *id, const uint8_t *pixels,
                         unsigned width, unsigned height)
{
    const size_t out_len = (size_t)width * height;
    const size_t encoded_size = 4u * ((out_len + 2u) / 3u);
    const uint32_t checksum = frame_checksum(pixels, out_len);
    printf("FRAME_BEGIN kind=%s capture_id=%s gray_bytes=%u base64_bytes=%u width=%u height=%u checksum=%08" PRIx32 "\n",
           kind, id, (unsigned)out_len, (unsigned)encoded_size, width, height, checksum);
    unsigned char encoded[1025];
    char output_line[1060];
    unsigned chunk_number = 0;
    for (size_t off = 0; off < out_len; off += 768u, ++chunk_number) {
        size_t count = out_len - off;
        if (count > 768u) count = 768u;
        size_t encoded_len = 0;
        if (mbedtls_base64_encode(encoded, sizeof(encoded), &encoded_len, pixels + off, count) != 0) {
            printf("ERR BASE64_ENCODE\n");
            return false;
        }
        const int prefix_len = snprintf(output_line, sizeof(output_line), "Y8_CHUNK %u ", chunk_number);
        if (prefix_len <= 0 || (size_t)prefix_len + encoded_len + 1u > sizeof(output_line)) {
            printf("ERR FRAME_CHUNK_FORMAT\n");
            return false;
        }
        memcpy(output_line + prefix_len, encoded, encoded_len);
        output_line[prefix_len + encoded_len] = '\n';
        if (!kamera_usb_write_all(output_line, (size_t)prefix_len + encoded_len + 1u)) {
            printf("ERR FRAME_TRANSPORT_WRITE\n");
            return false;
        }
    }
    static const char frame_end[] = "FRAME_END\n";
    if (!kamera_usb_write_all(frame_end, sizeof(frame_end) - 1u)) {
        printf("ERR FRAME_TRANSPORT_END\n");
        return false;
    }
    return true;
}