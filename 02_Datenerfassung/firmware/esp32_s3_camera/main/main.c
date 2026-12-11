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
//   Datenerfassung
//
// Projektpfad:
//   02_Datenerfassung/firmware/esp32_s3_camera/main/main.c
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
#include <stdlib.h>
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

static const char *TAG = "DATASET_CAMERA";

static bool write_frame_bytes(const void *data, size_t length)
{
    const uint8_t *cursor = (const uint8_t *)data;
    size_t offset = 0;
    int no_progress = 0;
    while (offset < length) {
        if (!usb_serial_jtag_is_connected()) return false;
        const int sent = usb_serial_jtag_write_bytes(cursor + offset,
            length - offset, pdMS_TO_TICKS(1000));
        if (sent < 0) return false;
        if (sent == 0) {
            if (++no_progress >= 20) return false;
            continue;
        }
        no_progress = 0;
        offset += (size_t)sent;
    }
    return true;
}

#define FIRMWARE_REV "DATASET_Y8_UXGA"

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

typedef struct {
    int com8, reg04, aec, reg45, gain, ctrl1, quality;
    int wb_r, wb_g, wb_b;
} sensor_regs_t;

static bool sensor_readback(sensor_t *s, sensor_regs_t *r)
{
    if (!s || !s->get_reg) return false;
    r->com8 = s->get_reg(s, 0x113, 0xff);   // sensor bank: COM8 AEC/AGC bits
    r->reg04 = s->get_reg(s, 0x104, 0xff);  // exposure low bits/orientation
    r->aec = s->get_reg(s, 0x110, 0xff);    // exposure middle bits
    r->reg45 = s->get_reg(s, 0x145, 0xff);  // exposure high bits
    r->gain = s->get_reg(s, 0x100, 0xff);   // analog gain
    r->ctrl1 = s->get_reg(s, 0x0c3, 0xff);  // DSP white balance
    r->quality = s->get_reg(s, 0x044, 0xff); // JPEG quality register (inactive for Y8)
    // DSP gains also influence Y; record/restore for reproducible grayscale.
    r->wb_r = s->get_reg(s, 0x0cc, 0xff);
    r->wb_g = s->get_reg(s, 0x0cd, 0xff);
    r->wb_b = s->get_reg(s, 0x0ce, 0xff);
    return r->wb_r >= 0 && r->wb_g >= 0 && r->wb_b >= 0 && r->com8 >= 0 && r->reg04 >= 0 && r->aec >= 0 &&
           r->reg45 >= 0 && r->gain >= 0 && r->ctrl1 >= 0 && r->quality >= 0;
}

static int exposure_from_regs(const sensor_regs_t *r)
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

static bool sensor_manual_state(sensor_t *s, const sensor_regs_t *r)
{
    return s->status.aec == 0 && s->status.agc == 0 && s->status.awb == 0 &&
           s->status.awb_gain == 1 &&
           (r->com8 & 0x05) == 0 && (r->ctrl1 & 0x0c) == 0x04 &&
           exposure_from_regs(r) == s->status.aec_value;
}

static bool same_regs(const sensor_regs_t *a, const sensor_regs_t *b)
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


static esp_err_t camera_init_dataset(void)
{
    ESP_ERROR_CHECK(bsp_i2c_init());
    camera_config_t cfg = BSP_CAMERA_DEFAULT_CONFIG;
    cfg.pixel_format = PIXFORMAT_GRAYSCALE;
    cfg.frame_size = FRAMESIZE_UXGA;      // direct 1600 x 1200 Y luminance
    cfg.jpeg_quality = 12;
    cfg.fb_count = 1;
    cfg.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed: %s", esp_err_to_name(err));
        return err;
    }
    sensor_t *s = esp_camera_sensor_get();
    if (!s) {
        return ESP_FAIL;
    }
    if (s->set_vflip(s, 1) != 0 || s->set_hmirror(s, 0) != 0) {
        ESP_LOGE(TAG, "Camera orientation setup failed");
        return ESP_FAIL;
    }
    if (switch_camera_size(FRAMESIZE_UXGA) != ESP_OK) {
        ESP_LOGE(TAG, "Could not set camera to UXGA");
        return ESP_FAIL;
    }
    if (s->set_exposure_ctrl(s, 1) != 0 || s->set_gain_ctrl(s, 1) != 0 ||
        s->set_whitebal(s, 1) != 0 || s->set_awb_gain(s, 1) != 0) {
        ESP_LOGE(TAG, "Initial automatic camera setup failed");
        return ESP_FAIL;
    }
    for (int i = 0; i < 20; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) {
            ESP_LOGE(TAG, "Initial camera frame failed");
            return ESP_FAIL;
        }
        esp_camera_fb_return(fb);
    }
    return ESP_OK;
}

static void print_status_line(void)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) {
        printf("ERR NO_SENSOR\n");
        return;
    }
    sensor_regs_t r;
    if (!sensor_readback(s, &r)) {
        printf("ERR SENSOR_REGISTER_READ\n");
        return;
    }
    printf(
        "OK STATUS pid=0x%04x firmware=" FIRMWARE_REV " frame=%s pixfmt=%s fb_count=1 grab=WHEN_EMPTY fb_location=PSRAM "
        "xclk_hz=%d framesize=%d scale=%d binning=%d quality=%d "
        "brightness=%d contrast=%d saturation=%d sharpness=%d denoise=%d special_effect=%d wb_mode=%d "
        "awb=%d awb_gain=%d aec=%d aec2=%d ae_level=%d aec_value=%d agc=%d agc_gain=%d gainceiling=%d "
        "bpc=%d wpc=%d raw_gma=%d lenc=%d hmirror=%d vflip=%d dcw=%d colorbar=%d "
        "reg_com8=%d reg_reg04=%d reg_aec=%d reg_reg45=%d reg_gain=%d reg_ctrl1=%d reg_quality=%d "
        "reg_wb_r=%d reg_wb_g=%d reg_wb_b=%d reg_manual_ok=%d\n",
        s->id.PID,
        size_label(s->status.framesize),
        s->pixformat == PIXFORMAT_GRAYSCALE ? "GRAYSCALE" : "MISMATCH",
        s->xclk_freq_hz,
        s->status.framesize,
        s->status.scale,
        s->status.binning,
        s->status.quality,
        s->status.brightness,
        s->status.contrast,
        s->status.saturation,
        s->status.sharpness,
        s->status.denoise,
        s->status.special_effect,
        s->status.wb_mode,
        s->status.awb,
        s->status.awb_gain,
        s->status.aec,
        s->status.aec2,
        s->status.ae_level,
        exposure_from_regs(&r), // live hardware AEC, not the stale driver cache
        s->status.agc,
        gain_index_from_reg(r.gain), // derived from the live hardware gain
        s->status.gainceiling,
        s->status.bpc,
        s->status.wpc,
        s->status.raw_gma,
        s->status.lenc,
        s->status.hmirror,
        s->status.vflip,
        s->status.dcw,
        s->status.colorbar,
        r.com8, r.reg04, r.aec, r.reg45, r.gain, r.ctrl1, r.quality,
        r.wb_r, r.wb_g, r.wb_b,
        sensor_manual_state(s, &r) ? 1 : 0
    );
}

static void auto_on(void)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) {
        printf("ERR NO_SENSOR\n");
        return;
    }
    if (s->set_exposure_ctrl(s, 1) != 0 || s->set_gain_ctrl(s, 1) != 0 ||
        s->set_whitebal(s, 1) != 0 || s->set_awb_gain(s, 1) != 0) {
        printf("ERR AUTO_SENSOR_WRITE\n"); return;
    }
    sensor_regs_t checked;
    if (!sensor_readback(s, &checked) ||
        s->status.aec != 1 || s->status.agc != 1 ||
        s->status.awb != 1 || s->status.awb_gain != 1 ||
        (checked.com8 & 0x05) != 0x05 || (checked.ctrl1 & 0x0c) != 0x0c) {
        printf("ERR AUTO_VERIFY\n"); return;
    }
    printf("OK AUTO_ON\n");
}

static void freeze_auto(const char *reply)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) { printf("ERR NO_SENSOR\n"); return; }
    for (int i = 0; i < 20; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) { printf("ERR FREEZE_FRAME index=%d\n", i + 1); return; }
        esp_camera_fb_return(fb);
    }
    sensor_regs_t before, after;
    if (!sensor_readback(s, &before)) { printf("ERR FREEZE_READBACK\n"); return; }
    int exposure = exposure_from_regs(&before);
    if (exposure < 0 || exposure > 65535) {
        printf("ERR FREEZE_EXPOSURE_RANGE value=%d\n", exposure); return;
    }
    if (s->set_exposure_ctrl(s, 0) != 0 || s->set_gain_ctrl(s, 0) != 0 ||
        s->set_whitebal(s, 0) != 0 || s->set_awb_gain(s, 1) != 0 ||
        set_raw_exposure(s, exposure) != 0 ||
        s->set_reg(s, 0x100, 0xff, before.gain) != 0 ||
        s->set_reg(s, 0x0cc, 0xff, before.wb_r) != 0 ||
        s->set_reg(s, 0x0cd, 0xff, before.wb_g) != 0 ||
        s->set_reg(s, 0x0ce, 0xff, before.wb_b) != 0) {
        printf("ERR FREEZE_SENSOR_WRITE\n"); return;
    }
    s->status.agc_gain = gain_index_from_reg(before.gain);
    if (!sensor_readback(s, &after) || !sensor_manual_state(s, &after) ||
        exposure_from_regs(&after) != exposure || after.gain != before.gain ||
        after.wb_r != before.wb_r || after.wb_g != before.wb_g ||
        after.wb_b != before.wb_b) {
        printf("ERR FREEZE_VERIFY\n"); return;
    }
    printf("OK %s aec_value=%d reg_gain=%d wb_r=%d wb_g=%d wb_b=%d\n",
           reply, exposure, after.gain, after.wb_r, after.wb_g, after.wb_b);
}

static void set_manual_camera(const char *args)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) { printf("ERR NO_SENSOR\n"); return; }
    int aec, gain, brightness, contrast;
    if (sscanf(args,"%d %d %d %d",&aec,&gain,&brightness,&contrast)!=4) {
        printf("ERR MANUAL_ARGS expected=4\n"); return;
    }
    if (aec<0 || aec>65535 || gain<0 || gain>30 || brightness<-2 || brightness>2 ||
        contrast<-2 || contrast>2) {
        printf("ERR MANUAL_RANGE\n"); return;
    }
    if (s->set_exposure_ctrl(s,0) != 0 || s->set_gain_ctrl(s,0) != 0 ||
        s->set_whitebal(s,0) != 0 || s->set_awb_gain(s,1) != 0 ||
        set_raw_exposure(s,aec) != 0 ||
        s->set_agc_gain(s,gain) != 0 || s->set_brightness(s,brightness) != 0 ||
        s->set_contrast(s,contrast) != 0) { printf("ERR MANUAL_SENSOR_WRITE\n"); return; }
    sensor_regs_t r;
    if (!sensor_readback(s,&r) || !sensor_manual_state(s,&r) || exposure_from_regs(&r)!=aec ||
        s->status.brightness != brightness || s->status.contrast != contrast) {
        printf("ERR MANUAL_VERIFY\n"); return;
    }
    printf("OK SET_MANUAL aec_value=%d agc_gain=%d\n",aec,gain);
}

static void freeze_now(void)
{
    freeze_auto("FREEZE_NOW");
}

static void restore_camera(const char *args)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) { printf("ERR NO_SENSOR\n"); return; }
    int framesize, quality, brightness, contrast, saturation, sharpness, denoise, special_effect;
    int wb_mode, awb_gain, aec2, ae_level, aec_value, agc_gain, gainceiling;
    int bpc, wpc, raw_gma, lenc, hmirror, vflip, dcw, colorbar, gain_raw;
    int wb_r, wb_g, wb_b;
    int n = sscanf(args,
        "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d",
        &framesize,&quality,&brightness,&contrast,&saturation,&sharpness,&denoise,&special_effect,
        &wb_mode,&awb_gain,&aec2,&ae_level,&aec_value,&agc_gain,&gainceiling,&bpc,&wpc,&raw_gma,
        &lenc,&hmirror,&vflip,&dcw,&colorbar,&gain_raw,&wb_r,&wb_g,&wb_b);
    if (n!=27 || framesize!=FRAMESIZE_UXGA || sharpness!=0 || denoise!=0 ||
        awb_gain!=1 || gain_raw<0 || gain_raw>255 ||
        wb_r<0 || wb_r>255 || wb_g<0 || wb_g>255 || wb_b<0 || wb_b>255 ||
        aec_value<0 || aec_value>65535) {
        printf("ERR RESTORE_CAMERA_ARGS\n"); return;
    }
    
#define TRY_SETTING(expr) do { if ((expr) != 0) { printf("ERR RESTORE_SENSOR_WRITE\n"); return; } } while(0)
    TRY_SETTING(s->set_exposure_ctrl(s,0));
    TRY_SETTING(s->set_gain_ctrl(s,0));
    TRY_SETTING(s->set_whitebal(s,0));
    TRY_SETTING(switch_camera_size((framesize_t)framesize));
    TRY_SETTING(s->set_brightness(s,brightness));
    TRY_SETTING(s->set_contrast(s,contrast));
    TRY_SETTING(s->set_saturation(s,saturation));
    TRY_SETTING(s->set_special_effect(s,special_effect));
    TRY_SETTING(s->set_wb_mode(s,wb_mode));
    TRY_SETTING(s->set_awb_gain(s,awb_gain));
    TRY_SETTING(s->set_aec2(s,aec2));
    TRY_SETTING(s->set_ae_level(s,ae_level));
    TRY_SETTING(set_raw_exposure(s,aec_value));
    TRY_SETTING(s->set_agc_gain(s,agc_gain));
    TRY_SETTING(s->set_gainceiling(s,(gainceiling_t)gainceiling));
    TRY_SETTING(s->set_bpc(s,bpc));
    TRY_SETTING(s->set_wpc(s,wpc));
    TRY_SETTING(s->set_raw_gma(s,raw_gma));
    TRY_SETTING(s->set_lenc(s,lenc));
    TRY_SETTING(s->set_hmirror(s,hmirror));
    TRY_SETTING(s->set_vflip(s,vflip));
    TRY_SETTING(s->set_dcw(s,dcw));
    TRY_SETTING(s->set_colorbar(s,colorbar));
    TRY_SETTING(s->set_exposure_ctrl(s,0));
    TRY_SETTING(s->set_gain_ctrl(s,0));
    TRY_SETTING(s->set_whitebal(s,0));
    TRY_SETTING(s->set_reg(s,0x100,0xff,gain_raw));
    TRY_SETTING(s->set_reg(s,0x0cc,0xff,wb_r));
    TRY_SETTING(s->set_reg(s,0x0cd,0xff,wb_g));
    TRY_SETTING(s->set_reg(s,0x0ce,0xff,wb_b));
    s->status.agc_gain = gain_index_from_reg(gain_raw);
#undef TRY_SETTING
    sensor_regs_t r;
    if (!sensor_readback(s,&r) || !sensor_manual_state(s,&r) ||
        exposure_from_regs(&r) != aec_value || r.gain != gain_raw ||
        r.wb_r != wb_r || r.wb_g != wb_g || r.wb_b != wb_b) {
        printf("ERR RESTORE_SENSOR_VERIFY\n"); return;
    }
    printf("OK RESTORE_CAMERA aec_value=%d reg_gain=%d\n",aec_value,gain_raw);
}

static uint32_t frame_checksum(const uint8_t *data, size_t length)
{
    uint32_t hash=2166136261u;
    for(size_t i=0;i<length;i++) hash=(hash ^ data[i])*16777619u;
    return hash;
}

static void send_frame(const char *kind, const char *capture_id, framesize_t desired)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s || desired != FRAMESIZE_UXGA || s->status.framesize != FRAMESIZE_UXGA ||
        s->pixformat != PIXFORMAT_GRAYSCALE) {
        printf("ERR SENSOR_MODE_DRIFT expected=1600x1200\n");
        return;
    }
    sensor_regs_t before, after;
    const bool is_capture = strcmp(kind, "capture") == 0;
    if (is_capture &&
        (!sensor_readback(s, &before) || !sensor_manual_state(s,&before))) {
        printf("ERR CAPTURE_SENSOR_NOT_LOCKED\n"); return;
    }
    if (is_capture) {
        for (int i = 0; i < 2; ++i) {
            camera_fb_t *stale = esp_camera_fb_get();
            if (!stale) {
                printf("ERR CAPTURE_SETTLE_FRAME index=%d free_psram=%u largest_psram=%u\n",
                       i + 1, (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                       (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
                return;
            }
            esp_camera_fb_return(stale);
        }
    }
    const int expected_width = 1600;
    const int expected_height = 1200;
    camera_fb_t *fb = NULL;
    bool received_wrong_size = false;
    for (int tries = 0; tries < 4; ++tries) {
        fb=esp_camera_fb_get();
        if (!fb) continue;
        if (fb->width == expected_width && fb->height == expected_height) break;
        received_wrong_size = true;
        esp_camera_fb_return(fb);
        fb=NULL;
    }
    if (!fb) {
        printf("ERR CAPTURE_FRAME_FAILED expected=%dx%d wrong_size=%d free_psram=%u largest_psram=%u\n",
               expected_width, expected_height, received_wrong_size ? 1 : 0,
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
        return;
    }
    if (is_capture &&
        (!sensor_readback(s,&after) || !sensor_manual_state(s,&after) ||
         !same_regs(&before,&after))) {
        esp_camera_fb_return(fb);
        printf("ERR CAPTURE_REGISTER_DRIFT\n"); return;
    }
    if (fb->format != PIXFORMAT_GRAYSCALE || fb->len != 1600u * 1200u) {
        printf("ERR FRAME_INVALID_Y8 format=%d length=%u expected=1920000\n",
               (int)fb->format, (unsigned)fb->len);
        esp_camera_fb_return(fb);
        return;
    }
    const uint8_t *pixels = fb->buf;
    uint8_t *preview_pixels = NULL;
    unsigned out_width = (unsigned)fb->width;
    unsigned out_height = (unsigned)fb->height;
    size_t out_len = fb->len;
    if (!is_capture) {
        out_width = 400;
        out_height = 300;
        out_len = (size_t)out_width * out_height;
        preview_pixels = heap_caps_malloc(out_len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!preview_pixels) {
            printf("ERR PREVIEW_ALLOC free_psram=%u\n",
                   (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
            esp_camera_fb_return(fb);
            return;
        }
        for (unsigned y = 0; y < out_height; ++y) {
            for (unsigned x = 0; x < out_width; ++x) {
                unsigned sum = 0;
                const uint8_t *block = fb->buf + (size_t)y * 4u * 1600u + x * 4u;
                for (unsigned dy = 0; dy < 4; ++dy) {
                    for (unsigned dx = 0; dx < 4; ++dx) sum += block[dy * 1600u + dx];
                }
                preview_pixels[(size_t)y * out_width + x] = (uint8_t)((sum + 8u) / 16u);
            }
        }
        pixels = preview_pixels;
    }
    const size_t encoded_size = 4u * ((out_len + 2u) / 3u);
    const uint32_t checksum = frame_checksum(pixels, out_len);
    printf(
        "FRAME_BEGIN kind=%s capture_id=%s gray_bytes=%u base64_bytes=%u width=%u height=%u checksum=%08" PRIx32 "\n",
        kind, capture_id,
        (unsigned)out_len, (unsigned)encoded_size,
        out_width, out_height, checksum
    );
    unsigned char encoded[1025];
    char output_line[1060];
    unsigned chunk_number = 0;
    for (size_t off = 0; off < out_len; off += 768u, ++chunk_number) {
        size_t count = out_len - off;
        if (count > 768u) count = 768u;
        size_t encoded_len = 0;
        const int rc = mbedtls_base64_encode(encoded, sizeof(encoded), &encoded_len,
                                             pixels + off, count);
        if (rc != 0) {
            printf("ERR BASE64_ENCODE code=%d\n", rc);
            if (preview_pixels) heap_caps_free(preview_pixels);
            esp_camera_fb_return(fb);
            return;
        }
        const int prefix_len = snprintf(output_line, sizeof(output_line),
                                        "Y8_CHUNK %u ", chunk_number);
        if (prefix_len <= 0 || (size_t)prefix_len + encoded_len + 1u > sizeof(output_line)) {
            printf("ERR FRAME_CHUNK_FORMAT\n");
            if (preview_pixels) heap_caps_free(preview_pixels);
            esp_camera_fb_return(fb);
            return;
        }
        memcpy(output_line + prefix_len, encoded, encoded_len);
        output_line[prefix_len + encoded_len] = '\n';
        if (!write_frame_bytes(output_line, (size_t)prefix_len + encoded_len + 1u)) {
            if (preview_pixels) heap_caps_free(preview_pixels);
            esp_camera_fb_return(fb);
            printf("ERR FRAME_TRANSPORT_WRITE\n");
            return;
        }
    }
    static const char frame_end[] = "FRAME_END\n";
    if (!write_frame_bytes(frame_end, sizeof(frame_end) - 1u)) {
        if (preview_pixels) heap_caps_free(preview_pixels);
        esp_camera_fb_return(fb);
        printf("ERR FRAME_TRANSPORT_END\n");
        return;
    }
    if (preview_pixels) heap_caps_free(preview_pixels);
    esp_camera_fb_return(fb);
}

static void process_command(char *line)
{
    line[strcspn(line, "\r\n")] = 0;
    if (strcmp(line, "PING") == 0) {
        printf("OK PING ESP32_S3_DATASET_CAMERA\n");
    }
    else if (strcmp(line, "STATUS") == 0) {
        print_status_line();
    }
    else if (strcmp(line, "PROTOCOL") == 0) {
        sensor_t *s = esp_camera_sensor_get();
        if (!s || s->pixformat != PIXFORMAT_GRAYSCALE || s->status.framesize != FRAMESIZE_UXGA)
            printf("ERR SENSOR_MODE_DRIFT expected=GRAYSCALE_1600x1200\n");
        else
            printf("OK PROTOCOL version=10 pixel_format=GRAYSCALE pixel_source=OV2640_YUV422_Y sensor=1600x1200 preview=400x300 capture=1600x1200\n");
    }
    else if (strcmp(line, "AUTO_ON") == 0) {
        auto_on();
    }
    else if (strcmp(line, "FREEZE_AUTO") == 0) {
        freeze_auto("FREEZE_AUTO");
    }
    else if (strcmp(line, "FREEZE_NOW") == 0) {
        freeze_now();
    }
    else if (strncmp(line, "SET_MANUAL ", 11) == 0) {
        set_manual_camera(line + 11);
    }
    else if (strncmp(line, "RESTORE_CAMERA ", 15) == 0) {
        restore_camera(line + 15);
    }
    else if (strcmp(line, "PREVIEW") == 0) {
        send_frame("preview", "preview", FRAMESIZE_UXGA);
    }
    else if (strcmp(line, "PREPARE_CAPTURE") == 0) {
        sensor_t *s = esp_camera_sensor_get();
        if (!s || s->status.framesize != FRAMESIZE_UXGA || s->pixformat != PIXFORMAT_GRAYSCALE)
            printf("ERR SENSOR_MODE_DRIFT expected=GRAYSCALE_1600x1200\n");
        else printf("OK PREPARE_CAPTURE width=1600 height=1200\n");
    }
    else if (strncmp(line, "CAPTURE ", 8) == 0) {
        const char *id = line + 8;
        if (*id == '\0') {
            printf("ERR CAPTURE_ID\n");
        } else {
            send_frame("capture", id, FRAMESIZE_UXGA);
        }
    }
    else if (*line != '\0') {
        printf("ERR UNKNOWN_COMMAND %s\n", line);
    }
}

void app_main(void)
{
    usb_serial_jtag_driver_config_t usb_cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usb_cfg.tx_buffer_size = 16384;
    usb_cfg.rx_buffer_size = 2048;
    const esp_err_t usb_err = usb_serial_jtag_driver_install(&usb_cfg);
    if (usb_err != ESP_OK && usb_err != ESP_ERR_INVALID_STATE) {
        printf("ERR USB_TRANSPORT_INIT %s\n", esp_err_to_name(usb_err));
        return;
    }
    usb_serial_jtag_vfs_use_driver();
    esp_log_level_set("*", ESP_LOG_ERROR);
    setvbuf(stdout, NULL, _IONBF, 0);
    esp_err_t err = camera_init_dataset();
    if (err != ESP_OK) {
        printf("ERR CAMERA_INIT %s\n", esp_err_to_name(err));
        return;
    }
    printf("READY ESP32_S3_DATASET_CAMERA\n");
    print_status_line();
    char line[384];
    while (1) {
        if (fgets(line, sizeof(line), stdin) != NULL) {
            process_command(line);
        }
    }
}