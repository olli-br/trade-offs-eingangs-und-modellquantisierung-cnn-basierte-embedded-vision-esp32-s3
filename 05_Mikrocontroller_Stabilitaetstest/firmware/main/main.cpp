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
//   05_Mikrocontroller_Stabilitaetstest/firmware/main/main.cpp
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



#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cinttypes>
#include <cstdarg>
#include <algorithm>
#include "esp_system.h"
#include "esp_chip_info.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_err.h"
#include "esp_flash.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_camera.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"
#include "lanczos_data.h"
#include "test_config.h"
#include "live_input_quantization.h"
#include "kamera.h"
#include "vorverarbeitung.h"

static constexpr int kFrameW = 1600;
static constexpr int kFrameH = 1200;
static constexpr size_t kFrameBytes = (size_t)kFrameW * (size_t)kFrameH;
static constexpr int kImg = TEST_IMAGE_SIZE;
static constexpr int kPixels = kImg * kImg;
static constexpr uint32_t kInternal = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
static constexpr uint32_t kPsram = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
static constexpr uint32_t kArenaCaps = TEST_ARENA_INTERNAL ? kInternal : kPsram;
static constexpr const char* kArenaLocation = TEST_ARENA_INTERNAL ? "internal" : "psram";
static_assert(LANCZOS_DST_SIZE == TEST_IMAGE_SIZE, "Lanczos-Tabelle passt nicht zur Bildgroesse");
static_assert(LANCZOS_SRC_SIZE == kFrameH, "Lanczos-Tabelle passt nicht zum 1200x1200-Zuschnitt");
static uint8_t* g_arena = nullptr;
static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;
static size_t g_arena_used_bytes = 0, g_arena_probe_used_bytes = 0, g_arena_reserved_bytes = 0;
static size_t g_internal_free_before_arena = 0, g_internal_largest_before_arena = 0;
static uint8_t* g_img = nullptr;  
static uint8_t* g_tmp = nullptr;        
static int32_t* g_coeffs = nullptr;
static int16_t* g_bounds = nullptr;
static LanczosPlan g_plan{};
static bool g_init_ok = false;
static char g_init_error[96] = "NOT_STARTED";
static kamera_register_t g_reg_baseline{};
static char g_restore_result[48] = "";
struct MemSnap { size_t internal_free; size_t psram_free; };
static MemSnap g_mem_boot{}, g_mem_after_usb{}, g_mem_after_camera{}, g_mem_after_restore{}, g_mem_after_model{}, g_mem_after_buffers{};
static size_t g_internal_largest_after_usb = 0, g_internal_largest_after_camera = 0;
static MemSnap mem_snap()
{
    return {heap_caps_get_free_size(kInternal), heap_caps_get_free_size(kPsram)};
}
static char g_line_buf[1600];
static uint32_t crc32_ieee(const char* s, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= (uint8_t)s[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}
static bool emit_crc_line(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static bool emit_crc_line(const char* fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    const int len = vsnprintf(g_line_buf, sizeof(g_line_buf) - 20, fmt, ap);
    va_end(ap);
    if (len < 0 || (size_t)len >= sizeof(g_line_buf) - 20) {
        printf("ERR,LINE_BUFFER,len=%d\n", len);
        return false;
    }
    const uint32_t crc = crc32_ieee(g_line_buf, (size_t)len);
    const int tail = snprintf(g_line_buf + len, 20, ",crc32=%08" PRIx32 "\n", crc);
    return kamera_usb_write_all(g_line_buf, (size_t)len + (size_t)tail);
}
static tflite::MicroMutableOpResolver<6>& op_resolver()
{
    static tflite::MicroMutableOpResolver<6> resolver;
    static bool initialized = false;
    if (!initialized) {
        resolver.AddAdd();
        resolver.AddConv2D();
        resolver.AddDepthwiseConv2D();
        resolver.AddFullyConnected();
        resolver.AddLogistic();
        resolver.AddMean();
        initialized = true;
    }
    return resolver;
}
static bool setup_model()
{
    const tflite::Model* model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        snprintf(g_init_error, sizeof(g_init_error), "MODEL_SCHEMA");
        return false;
    }
    auto& resolver = op_resolver();
    const size_t probe_bytes = TEST_TENSOR_ARENA_PROBE_BYTES;
    uint8_t* probe_arena = (uint8_t*)heap_caps_malloc(probe_bytes, kPsram);
    if (!probe_arena) {
        snprintf(g_init_error, sizeof(g_init_error), "ARENA_PROBE_ALLOC");
        return false;
    }
    bool probe_ok = false;
    {
        tflite::MicroInterpreter probe(model, resolver, probe_arena, probe_bytes);
        if (probe.AllocateTensors() == kTfLiteOk) {
            g_arena_probe_used_bytes = probe.arena_used_bytes();
            probe_ok = g_arena_probe_used_bytes > 0 && g_arena_probe_used_bytes <= probe_bytes;
        }
    }
    heap_caps_free(probe_arena);
    if (!probe_ok) {
        snprintf(g_init_error, sizeof(g_init_error), "ARENA_PROBE_FAILED");
        return false;
    }
    const size_t raw_size = g_arena_probe_used_bytes + (size_t)TEST_TENSOR_ARENA_MARGIN_BYTES;
    g_arena_reserved_bytes = (raw_size + 15U) & ~((size_t)15U);
    g_internal_free_before_arena = heap_caps_get_free_size(kInternal);
    g_internal_largest_before_arena = heap_caps_get_largest_free_block(kInternal);
    g_arena = (uint8_t*)heap_caps_malloc(g_arena_reserved_bytes, kArenaCaps);
    if (!g_arena) {
        snprintf(g_init_error, sizeof(g_init_error), "ARENA_ALLOC");
        return false;
    }
    g_interpreter = new tflite::MicroInterpreter(model, resolver, g_arena, g_arena_reserved_bytes);
    if (!g_interpreter || g_interpreter->AllocateTensors() != kTfLiteOk) {
        snprintf(g_init_error, sizeof(g_init_error), "ALLOCATE_TENSORS");
        return false;
    }
    g_arena_used_bytes = g_interpreter->arena_used_bytes();
    g_input = g_interpreter->input(0);
    g_output = g_interpreter->output(0);
    if (!g_input || !g_output || !g_input->dims || g_input->dims->size != 4 ||
        g_input->dims->data[1] != kImg || g_input->dims->data[2] != kImg || g_input->dims->data[3] != 1) {
        snprintf(g_init_error, sizeof(g_init_error), "INPUT_SHAPE");
        return false;
    }
    int output_elements = 1;
    for (int i = 0; i < g_output->dims->size; i++) output_elements *= g_output->dims->data[i];
    if (output_elements != 3) {
        snprintf(g_init_error, sizeof(g_init_error), "OUTPUT_SHAPE");
        return false;
    }
#if TEST_MODEL_INT8
    if (g_input->type != kTfLiteInt8 || g_output->type != kTfLiteInt8) {
        snprintf(g_init_error, sizeof(g_init_error), "EXPECTED_INT8");
        return false;
    }
    if (std::fabs(g_input->params.scale - (1.0f / 128.0f)) > 1.0e-8f || g_input->params.zero_point != 0) {
        snprintf(g_init_error, sizeof(g_init_error), "INT8_INPUT_QUANTIZATION");
        return false;
    }
#else
    if (g_input->type != kTfLiteFloat32 || g_output->type != kTfLiteFloat32) {
        snprintf(g_init_error, sizeof(g_init_error), "EXPECTED_FP32");
        return false;
    }
#endif
    return true;
}

static bool quantisierungs_selbsttest()
{
    for (unsigned x = 0; x < 256; ++x) {
        unsigned referenz = x;
#if TEST_INPUT_BITS == 4 && TEST_RECONSTRUCTION == 1
        // Alternative, fuer alle 256 Codes aequivalente Round-Rekonstruktion.
        referenz = 17u * ((x + 8u) / 17u);
#elif TEST_INPUT_BITS == 4 && TEST_RECONSTRUCTION == 2
        // M04: q=x>>4, dann g=16*q+8.
        referenz = 16u * (x >> 4) + 8u;
#endif
        if (live_input_gray((uint8_t)x) != referenz) return false;
    }
    return true;
}

static void fill_input()
{
    if (g_input->type == kTfLiteFloat32) {
        float* dst = g_input->data.f;
        for (int i = 0; i < kPixels; ++i) {
            const int g = live_input_gray(g_img[i]);
            dst[i] = ((float)g - 128.0f) / 128.0f;
        }
    } else {
        int8_t* dst = g_input->data.int8;
        for (int i = 0; i < kPixels; ++i) {
            const int g = live_input_gray(g_img[i]);
            dst[i] = (int8_t)(g - 128);
        }
    }
}

static void snapshot_input_gray(uint8_t* snapshot)
{
    if (!snapshot) return;
    if (g_input->type == kTfLiteInt8) {
        for (int i = 0; i < kPixels; ++i)
            snapshot[i] = (uint8_t)((int)g_input->data.int8[i] + 128);
    } else {
        for (int i = 0; i < kPixels; ++i)
            snapshot[i] = (uint8_t)std::lround((double)g_input->data.f[i] * 128.0 + 128.0);
    }
}

static void get_probs(float p[3])
{
    if (g_output->type == kTfLiteFloat32) {
        for (int i = 0; i < 3; i++) p[i] = g_output->data.f[i];
    } else {
        const float s = g_output->params.scale;
        const int z = g_output->params.zero_point;
        for (int i = 0; i < 3; i++) p[i] = ((int)g_output->data.int8[i] - z) * s;
    }
}

static bool one_inference(float p[3], int64_t* total_us, int64_t* invoke_us,
                          int64_t* input_us, uint8_t* check_input_gray = nullptr)
{
    const int64_t t0 = esp_timer_get_time();
    fill_input();  
    const int64_t ti = esp_timer_get_time();
    snapshot_input_gray(check_input_gray);
    const int64_t t_inv0 = check_input_gray ? esp_timer_get_time() : ti;
    if (g_interpreter->Invoke() != kTfLiteOk) return false;
    const int64_t tj = esp_timer_get_time();
    get_probs(p);
    volatile int d0 = p[0] >= TEST_THRESHOLD;
    volatile int d1 = p[1] >= TEST_THRESHOLD;
    volatile int d2 = p[2] >= TEST_THRESHOLD;
    (void)d0; (void)d1; (void)d2;
    const int64_t t1 = esp_timer_get_time();
    *input_us = ti - t0;
    *invoke_us = tj - t_inv0;
    *total_us = (ti - t0) + (tj - t_inv0) + (t1 - tj);
    return true;
}

static bool frame_gueltig(const camera_fb_t* fb)
{
    return fb && fb->format == PIXFORMAT_GRAYSCALE && fb->width == (size_t)kFrameW &&
           fb->height == (size_t)kFrameH && fb->len == kFrameBytes;
}

static void initialisieren()
{
    g_mem_boot = mem_snap();
#if TEST_ARENA_INTERNAL
    if (!setup_model()) return;
    g_mem_after_model = mem_snap();
#endif
    if (!kamera_usb_init()) {
        snprintf(g_init_error, sizeof(g_init_error), "USB_INIT");
        return;
    }
    g_mem_after_usb = mem_snap();
    g_internal_largest_after_usb = heap_caps_get_largest_free_block(kInternal);
    const esp_err_t cam = kamera_init();
    g_mem_after_camera = mem_snap();
    g_internal_largest_after_camera = heap_caps_get_largest_free_block(kInternal);
    if (cam != ESP_OK) {
        snprintf(g_init_error, sizeof(g_init_error), "CAMERA_INIT_%s_%s",
                 kamera_init_stage(), esp_err_to_name(cam));
        return;
    }
    static const kamera_sollwerte_t soll = CAM_SOLLWERTE;
    const char* restore_error = kamera_sollwerte_setzen(&soll);
    if (restore_error) {
        snprintf(g_init_error, sizeof(g_init_error), "%s", restore_error);
        return;
    }
    snprintf(g_restore_result, sizeof(g_restore_result), "OK RESTORE_CAMERA");
    if (!kamera_register_lesen(&g_reg_baseline) || !kamera_manuell_fixiert(&g_reg_baseline)) {
        snprintf(g_init_error, sizeof(g_init_error), "REGISTER_BASELINE");
        return;
    }
    g_mem_after_restore = mem_snap();

#if !TEST_ARENA_INTERNAL
    if (!setup_model()) return;
    g_mem_after_model = mem_snap();
#endif

    g_plan.src_size = LANCZOS_SRC_SIZE;
    g_plan.dst_size = LANCZOS_DST_SIZE;
    g_plan.ksize = LANCZOS_KSIZE;
    g_plan.precision_bits = LANCZOS_PRECISION_BITS;
    g_coeffs = (int32_t*)heap_caps_malloc(sizeof(int32_t) * LANCZOS_DST_SIZE * LANCZOS_KSIZE, kPsram);
    g_bounds = (int16_t*)heap_caps_malloc(sizeof(int16_t) * LANCZOS_DST_SIZE * 2, kPsram);
    g_img = (uint8_t*)heap_caps_malloc(kPixels, kPsram);
    bool puffer_ok = g_coeffs && g_bounds && g_img;
    if (!puffer_ok) {
        snprintf(g_init_error, sizeof(g_init_error), "BUFFER_ALLOC_PSRAM_IMG");
        return;
    }
    memcpy(g_coeffs, g_lanczos_coeffs, sizeof(int32_t) * LANCZOS_DST_SIZE * LANCZOS_KSIZE);
    memcpy(g_bounds, g_lanczos_bounds, sizeof(int16_t) * LANCZOS_DST_SIZE * 2);
    g_plan.coeffs = g_coeffs;
    g_plan.bounds = g_bounds;
    g_tmp = (uint8_t*)heap_caps_malloc(vv_zwischenpuffer_bytes(g_plan), kPsram);
    if (!g_tmp) {
        snprintf(g_init_error, sizeof(g_init_error), "BUFFER_ALLOC_PSRAM");
        return;
    }
    g_mem_after_buffers = mem_snap();
    if (!quantisierungs_selbsttest()) {
        snprintf(g_init_error, sizeof(g_init_error), "INPUT_QUANT_FORMULA_SELFTEST");
        return;
    }
    snprintf(g_init_error, sizeof(g_init_error), "NONE");
    g_init_ok = true;
}

static void befehl_info()
{
    esp_chip_info_t ci{};
    esp_chip_info(&ci);
    uint32_t flash_bytes = 0;
    if (esp_flash_get_size(nullptr, &flash_bytes) != ESP_OK) flash_bytes = 0;
    printf("DEVICE_INFO,chip_model=%d,chip_revision=%d,cores=%d,cpu_mhz=%d,flash_bytes=%u,psram_bytes=%u\n",
           (int)ci.model, (int)ci.revision, (int)ci.cores, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,
           (unsigned)flash_bytes, (unsigned)heap_caps_get_total_size(kPsram));
    emit_crc_line("TEST_INFO,variant=%s,input_bits=%d,model_int8=%d,arena_location=%s,image=%dx%d,"
                  "frame=%dx%d,crop=%dx%d,lanczos_ksize=%d,precision_bits=%d,q4_reconstruction=%d,q4_in_cycle=%d,"
                  "input_preparation=direct_to_tensor,q4_packed_buffer=0,input_transform_time_in_input_us=1,"
                  "init_order=%s,init_ok=%d,init_error=%s,reset_reason=%d,uptime_us=%lld",
                  TEST_VARIANT, TEST_INPUT_BITS, TEST_MODEL_INT8, kArenaLocation, kImg, kImg, kFrameW, kFrameH,
                  LANCZOS_SRC_SIZE, LANCZOS_SRC_SIZE, LANCZOS_KSIZE, LANCZOS_PRECISION_BITS, TEST_RECONSTRUCTION, TEST_INPUT_BITS == 4 ? 1 : 0,
                  TEST_ARENA_INTERNAL ? "arena_before_camera" : "camera_before_arena",
                  g_init_ok ? 1 : 0, g_init_error, (int)esp_reset_reason(),
                  (long long)esp_timer_get_time());
    if (g_restore_result[0]) printf("%s\n", g_restore_result);
    if (esp_camera_sensor_get()) {
        char status[1100];
        kamera_statuszeile(status, sizeof(status));
        emit_crc_line("CAM_STATUS,%s", status);
    }
    emit_crc_line("ARENA_CAPACITY,location=%s,requested_bytes=%u,internal_free_before=%u,internal_largest_before=%u",
                  kArenaLocation, (unsigned)g_arena_reserved_bytes,
                  (unsigned)g_internal_free_before_arena, (unsigned)g_internal_largest_before_arena);
    if (g_interpreter && g_input && g_output) {
        emit_crc_line("ARENA,location=%s,probe_used_bytes=%u,reserved_bytes=%u,used_bytes=%u,margin_bytes=%u,model_bytes=%u",
                      kArenaLocation, (unsigned)g_arena_probe_used_bytes, (unsigned)g_arena_reserved_bytes,
                      (unsigned)g_arena_used_bytes, (unsigned)TEST_TENSOR_ARENA_MARGIN_BYTES, g_model_len);
        printf("INPUT_OK,bytes=%d,type=%d,scale=%.9g,zero_point=%" PRId32 "\n",
               g_input->bytes, (int)g_input->type, (double)g_input->params.scale,
               static_cast<int32_t>(g_input->params.zero_point));
        printf("OUTPUT_OK,bytes=%d,type=%d,scale=%.9g,zero_point=%" PRId32 "\n",
               g_output->bytes, (int)g_output->type, (double)g_output->params.scale,
               static_cast<int32_t>(g_output->params.zero_point));
    }
    emit_crc_line("MEM_INIT,internal_total=%u,psram_total=%u,internal_free_boot=%u,psram_free_boot=%u,"
                  "internal_after_usb=%u,psram_after_usb=%u,internal_largest_after_usb=%u,"
                  "internal_after_camera=%u,psram_after_camera=%u,internal_largest_after_camera=%u,"
                  "internal_after_restore=%u,psram_after_restore=%u,"
                  "internal_after_model=%u,psram_after_model=%u,internal_after_buffers=%u,psram_after_buffers=%u,"
                  "camera_frame_bytes=%u,camera_fb_count=1,lanczos_tmp_bytes=%u,lanczos_tmp_location=psram,"
                  "image_buffers_bytes=%u,image_buffers_location=psram,coeff_bytes=%u,coeff_location=psram,"
                  "usb_tx_buffer_bytes=1024,usb_rx_buffer_bytes=512,camera_dma_buffer_max=8192",
                  (unsigned)heap_caps_get_total_size(kInternal), (unsigned)heap_caps_get_total_size(kPsram),
                  (unsigned)g_mem_boot.internal_free, (unsigned)g_mem_boot.psram_free,
                  (unsigned)g_mem_after_usb.internal_free, (unsigned)g_mem_after_usb.psram_free,
                  (unsigned)g_internal_largest_after_usb,
                  (unsigned)g_mem_after_camera.internal_free, (unsigned)g_mem_after_camera.psram_free,
                  (unsigned)g_internal_largest_after_camera,
                  (unsigned)g_mem_after_restore.internal_free, (unsigned)g_mem_after_restore.psram_free,
                  (unsigned)g_mem_after_model.internal_free, (unsigned)g_mem_after_model.psram_free,
                  (unsigned)g_mem_after_buffers.internal_free, (unsigned)g_mem_after_buffers.psram_free,
                  (unsigned)kFrameBytes, (unsigned)(g_tmp ? vv_zwischenpuffer_bytes(g_plan) : 0),
                  (unsigned)kPixels,
                  (unsigned)(sizeof(int32_t) * LANCZOS_DST_SIZE * LANCZOS_KSIZE + sizeof(int16_t) * LANCZOS_DST_SIZE * 2));
    printf("INFO_END\n");
}

static camera_fb_t* frisches_bild(const char* praefix)
{
    for (int i = 0; i < 2; ++i) {
        camera_fb_t* stale = esp_camera_fb_get();
        if (!stale) { printf("%s,STALE_FRAME_%d\n", praefix, i + 1); return nullptr; }
        esp_camera_fb_return(stale);
    }
    camera_fb_t* fb = esp_camera_fb_get();
    if (!frame_gueltig(fb)) {
        if (fb) esp_camera_fb_return(fb);
        printf("%s,FRAME_INVALID\n", praefix);
        return nullptr;
    }
    return fb;
}

static void befehl_check()
{
    if (!g_init_ok) { printf("CHECK_ERROR,%s\n", g_init_error); return; }
    camera_fb_t* fb = frisches_bild("CHECK_ERROR");
    if (!fb) return;
    uint8_t* input_gray = (uint8_t*)heap_caps_malloc(kPixels, kPsram);
    if (!input_gray) {
        esp_camera_fb_return(fb);
        printf("CHECK_ERROR,INPUT_SNAPSHOT_ALLOC\n");
        return;
    }
    const int64_t t0 = esp_timer_get_time();
    vv_zuschnitt_lanczos(fb->buf, kFrameW, kFrameH, g_plan, g_tmp, g_img, nullptr);
    const int64_t t1 = esp_timer_get_time();
    float p[3];
    int64_t tt = 0, ti = 0, tin = 0;
    const bool ok = one_inference(p, &tt, &ti, &tin, input_gray);
    const uint32_t summe = vv_bildsumme(g_img, kPixels); // ausserhalb der Zeitfenster
    bool sent = kamera_frame_senden("raw", "check", fb->buf, kFrameW, kFrameH) &&
                kamera_frame_senden("mcuimg", "check", g_img, kImg, kImg) &&
                kamera_frame_senden("inputgray", "check", input_gray, kImg, kImg);
    heap_caps_free(input_gray);
    esp_camera_fb_return(fb);
    if (!ok) { printf("CHECK_ERROR,INVOKE\n"); return; }
    if (!sent) { printf("CHECK_ERROR,TRANSPORT\n"); return; }
    emit_crc_line("CHECK_RESULT,sum96=%u,preprocess_us=%lld,q4_us=NA,input_us=%lld,invoke_us=%lld,total_us=%lld,"
                  "p0=%.8f,p1=%.8f,p2=%.8f,d0=%d,d1=%d,d2=%d",
                  (unsigned)summe, (long long)(t1 - t0), (long long)tin, (long long)ti, (long long)tt,
                  (double)p[0], (double)p[1], (double)p[2],
                  p[0] >= TEST_THRESHOLD, p[1] >= TEST_THRESHOLD, p[2] >= TEST_THRESHOLD);
}

static volatile uint32_t g_qb_sink = 0;

static inline uint8_t qb_gray(uint8_t x, int method)
{
    if (method == 0) return x;
    if (method == 1 || method == 3)
        return (uint8_t)(17u * ((15u * (unsigned)x + 127u) / 255u));
    return (uint8_t)((x & 0xF0u) | 0x08u);
}

template<int METHOD>
static void qb_direct_transform(const uint8_t* src, int8_t* dst)
{
    static_assert(METHOD >= 0 && METHOD <= 2, "Nur drei direkte Eingabepfade");
    for (int i = 0; i < kPixels; ++i) {
        const unsigned x = src[i];
        unsigned g = x;
        if constexpr (METHOD == 1)
            g = 17u * ((15u * x + 127u) / 255u);
        else if constexpr (METHOD == 2)
            g = (x & 0xF0u) | 0x08u;
        dst[i] = (int8_t)((int)g - 128);
    }
}

template<bool ROUND>
static void qb_packed_transform(const uint8_t* src, int8_t* dst, uint8_t* packed)
{
    for (int i = 0; i < kPixels; i += 2) {
        const uint8_t a = ROUND
            ? (uint8_t)((15u * (unsigned)src[i] + 127u) / 255u)
            : (uint8_t)(src[i] >> 4);
        const uint8_t b = ROUND
            ? (uint8_t)((15u * (unsigned)src[i+1] + 127u) / 255u)
            : (uint8_t)(src[i+1] >> 4);
        packed[i >> 1] = (uint8_t)((a << 4) | b);
    }
    for (int i = 0; i < kPixels; i += 2) {
        const uint8_t c = packed[i >> 1];
        const uint8_t a = (uint8_t)(c >> 4), b = (uint8_t)(c & 15u);
        dst[i]   = (int8_t)((int)(ROUND ? 17u * a : 16u * a + 8u) - 128);
        dst[i+1] = (int8_t)((int)(ROUND ? 17u * b : 16u * b + 8u) - 128);
    }
}

static void qb_transform(const uint8_t* src, int8_t* dst, uint8_t* packed, int method)
{
    switch (method) {
        case 0: qb_direct_transform<0>(src, dst); break;
        case 1: qb_direct_transform<1>(src, dst); break;
        case 2: qb_direct_transform<2>(src, dst); break;
        case 3: qb_packed_transform<true>(src, dst, packed); break;
        case 4: qb_packed_transform<false>(src, dst, packed); break;
        default: break;
    }
}

static const char* qb_method_name(int method)
{
    static const char* const names[] = {
        "8bit_direct", "round_direct", "cut_direct", "round_packed", "cut_packed"
    };
    return (method >= 0 && method < 5) ? names[method] : "unknown";
}

static bool qb_sample(int frame, int reps, int method, const char* location,
                      int8_t* dst, uint8_t* packed)
{
    for (int k = 0; k < 4; ++k) qb_transform(g_img, dst, packed, method);
    __asm__ volatile("" ::: "memory");
    const int64_t start = esp_timer_get_time();
    for (int k = 0; k < reps; ++k) {
        qb_transform(g_img, dst, packed, method);
        __asm__ volatile("" ::: "memory");
    }
    const int64_t elapsed = esp_timer_get_time() - start;
    __asm__ volatile("" ::: "memory");
    unsigned diffs = 0;
    for (int i = 0; i < kPixels; ++i) {
        const int8_t expected = (int8_t)((int)qb_gray(g_img[i], method) - 128);
        if (dst[i] != expected) ++diffs;
    }
    const uint32_t crc = crc32_ieee(reinterpret_cast<const char*>(dst), (size_t)kPixels);
    g_qb_sink ^= crc;  // Compiler darf die wiederholten Tensor-Schreibvorgaenge nicht entfernen.
    if (!emit_crc_line("QB_SAMPLE,frame=%d,resolution=%d,location=%s,method=%s,reps=%d,elapsed_us=%lld,"
                       "diff_pixels=%u,digest=%08" PRIx32 ",pixels=%d,packed_bytes=%d",
                       frame, kImg, location, qb_method_name(method), reps, (long long)elapsed,
                       diffs, crc, kPixels, method >= 3 ? kPixels / 2 : 0)) return false;
    return diffs == 0;
}

static void befehl_qb(const char* args)
{
    if (!g_init_ok) { printf("QB_ERROR,reason=INIT_%s\n", g_init_error); return; }
    if (g_input->type != kTfLiteInt8) {
        printf("QB_ERROR,reason=INT8_MODEL_REQUIRED\n"); return;
    }
    int frames = 0, reps = 0;
    if (sscanf(args, "%d %d", &frames, &reps) != 2 || frames < 2 || frames > 40 ||
        reps < 8 || reps > 256) {
        printf("QB_ERROR,reason=ARGS\n"); return;
    }
    int8_t* internal_dst = TEST_ARENA_INTERNAL ? g_input->data.int8 :
        (int8_t*)heap_caps_malloc(kPixels, kInternal);
    int8_t* psram_dst = TEST_ARENA_INTERNAL ?
        (int8_t*)heap_caps_malloc(kPixels, kPsram) : g_input->data.int8;
    uint8_t* packed = (uint8_t*)heap_caps_malloc(kPixels / 2, kPsram);
    if (!packed || (!internal_dst && !psram_dst)) {
        printf("QB_ERROR,reason=BENCH_BUFFERS_ALLOC\n");
        if (packed) heap_caps_free(packed);
        if (!TEST_ARENA_INTERNAL && internal_dst) heap_caps_free(internal_dst);
        if (TEST_ARENA_INTERNAL && psram_dst) heap_caps_free(psram_dst);
        return;
    }
    if (!internal_dst)
        emit_crc_line("QB_SKIP,location=sram,reason=INSUFFICIENT_CONTIGUOUS_SRAM,bytes=%d", kPixels);
    if (!psram_dst)
        emit_crc_line("QB_SKIP,location=psram,reason=INSUFFICIENT_PSRAM,bytes=%d", kPixels);
    emit_crc_line("QB_START,variant=%s,resolution=%d,frames=%d,reps=%d,"
                  "source_location=psram,output_sram=%d,output_psram=%d,"
                  "packed_scratch_location=psram,packed_scratch_bytes=%d,"
                  "camera_frame=%dx%d,live_code_unchanged=1",
                  TEST_VARIANT, kImg, frames, reps, internal_dst ? 1 : 0, psram_dst ? 1 : 0,
                  kPixels/2, kFrameW, kFrameH);
    bool ok = true;
    int completed = 0;
    for (int f = 0; f < frames && ok; ++f) {
        camera_fb_t* fb = esp_camera_fb_get();
        if (!frame_gueltig(fb)) {
            if (fb) esp_camera_fb_return(fb);
            printf("QB_ERROR,reason=CAMERA_FRAME_INVALID,frame=%d\n", f);
            ok = false;
            break;
        }
        vv_zuschnitt_lanczos(fb->buf, kFrameW, kFrameH, g_plan, g_tmp, g_img, nullptr);
        esp_camera_fb_return(fb);
        const uint32_t sum = vv_bildsumme(g_img, kPixels);
        if (!emit_crc_line("QB_FRAME,index=%d,resolution=%d,source_sum=%u", f, kImg, (unsigned)sum)) {
            ok = false;
            break;
        }
        for (int j = 0; j < 5 && ok; ++j) {
            const int method = (j + f) % 5;
            const bool psram_first = (f & 1) != 0;
            if (psram_first && psram_dst && !qb_sample(f, reps, method, "psram", psram_dst, packed)) ok = false;
            if (ok && internal_dst && !qb_sample(f, reps, method, "sram", internal_dst, packed)) ok = false;
            if (ok && !psram_first && psram_dst && !qb_sample(f, reps, method, "psram", psram_dst, packed)) ok = false;
        }
        if (ok && (f == 0 || f == frames-1)) {
            char fid[20];
            snprintf(fid, sizeof(fid), "f%d", f);
            if (!kamera_frame_senden("qbimg", fid, g_img, kImg, kImg)) {
                printf("QB_ERROR,reason=FRAME_TRANSPORT,frame=%d\n", f);
                ok = false;
            }
        }
        if (ok) ++completed;
    }
    if (!TEST_ARENA_INTERNAL && internal_dst) heap_caps_free(internal_dst);
    if (TEST_ARENA_INTERNAL && psram_dst) heap_caps_free(psram_dst);
    heap_caps_free(packed);
    emit_crc_line("QB_DONE,variant=%s,resolution=%d,frames_completed=%d,frames_requested=%d,"
                  "ok=%d,sink=%u", TEST_VARIANT, kImg, completed, frames,
                  ok ? 1 : 0, (unsigned)g_qb_sink);
}

static const char *g_run_state = "IDLE";
static const char *g_usb_failed_at = "NONE";
static uint32_t g_usb_failed_cycle = 0;
static void usb_abort(const char *stage, uint32_t cycle)
{
    g_run_state = "USB_ABORT";
    g_usb_failed_at = stage;
    g_usb_failed_cycle = cycle;
    heap_caps_monitor_local_minimum_free_size_stop();
}

static void befehl_start(const char* args)
{
    if (!g_init_ok) { printf("START_ERROR,%s\n", g_init_error); return; }
    int dauer_s = 0, register_s = 0, snapshot_s = 0;
    if (sscanf(args, "%d %d %d", &dauer_s, &register_s, &snapshot_s) != 3 ||
        dauer_s < 10 || dauer_s > 7200 || register_s < 5 || snapshot_s < 10) {
        printf("START_ERROR,ARGS\n");
        return;
    }
    if (heap_caps_monitor_local_minimum_free_size_start() != ESP_OK) {
        printf("START_ERROR,HEAP_MONITOR\n");
        return;
    }
    g_run_state = "RUNNING";
    g_usb_failed_at = "NONE";
    g_usb_failed_cycle = 0;
    if (!emit_crc_line("START_OK,variant=%s,duration_s=%d,register_s=%d,snapshot_s=%d,internal_free=%u,psram_free=%u",
                       TEST_VARIANT, dauer_s, register_s, snapshot_s,
                       (unsigned)heap_caps_get_free_size(kInternal), (unsigned)heap_caps_get_free_size(kPsram))) {
        usb_abort("START", 0);
        return;
    }
    const int64_t start_us = esp_timer_get_time();
    const int64_t ende_us = start_us + (int64_t)dauer_s * 1000000LL;
    int64_t naechste_registerpruefung = start_us + (int64_t)register_s * 1000000LL;
    int64_t naechster_snapshot = start_us;
    uint32_t zyklen = 0, kamerafehler = 0, kamerafehler_folge = 0, registerpruefungen = 0, registerabweichungen = 0;
    uint32_t heapfehler = 0;
    while (esp_timer_get_time() < ende_us) {
        const int64_t t0 = esp_timer_get_time();
        camera_fb_t* fb = esp_camera_fb_get();
        const int64_t t1 = esp_timer_get_time();
        if (!frame_gueltig(fb)) {
            kamerafehler++;
            kamerafehler_folge++;
            emit_crc_line("CAM_ERR,index=%u,cycle=%u,uptime_us=%lld,wait_us=%lld,reason=%s,len=%u,width=%u,height=%u,format=%d",
                          (unsigned)kamerafehler, (unsigned)zyklen, (long long)t1, (long long)(t1 - t0),
                          fb ? "INVALID_FRAME" : "NULL_FRAME", fb ? (unsigned)fb->len : 0u,
                          fb ? (unsigned)fb->width : 0u, fb ? (unsigned)fb->height : 0u,
                          fb ? (int)fb->format : -1);
            if (fb) esp_camera_fb_return(fb);
            if (kamerafehler_folge >= (uint32_t)TEST_MAX_CONSECUTIVE_CAMERA_ERRORS) {
                emit_crc_line("FATAL,reason=CAMERA_ERRORS_IN_A_ROW,count=%u,cycle=%u", (unsigned)kamerafehler_folge, (unsigned)zyklen);
                g_run_state = "CAMERA_ABORT";
                heap_caps_monitor_local_minimum_free_size_stop();
                return;
            }
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        kamerafehler_folge = 0;
        const int64_t frame_ts_us = (int64_t)fb->timestamp.tv_sec * 1000000LL + (int64_t)fb->timestamp.tv_usec;
        vv_zuschnitt_lanczos(fb->buf, kFrameW, kFrameH, g_plan, g_tmp, g_img, nullptr);
        const int64_t t2 = esp_timer_get_time();
        esp_camera_fb_return(fb);
        const int64_t t3 = esp_timer_get_time();
        float p[3];
        int64_t tt = 0, ti = 0, tin = 0;
        if (!one_inference(p, &tt, &ti, &tin)) {
            g_run_state = "INVOKE_ABORT";
            emit_crc_line("FATAL,reason=INVOKE,cycle=%u", (unsigned)zyklen);
            heap_caps_monitor_local_minimum_free_size_stop();
            return;
        }
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
            g_run_state = "NONFINITE_ABORT";
            emit_crc_line("FATAL,reason=NONFINITE,cycle=%u", (unsigned)zyklen);
            heap_caps_monitor_local_minimum_free_size_stop();
            return;
        }
        const int64_t t6 = esp_timer_get_time();
        const uint32_t summe = vv_bildsumme(g_img, kPixels);
        if (!emit_crc_line("CYC,%u,%lld,%lld,%lld,%lld,%lld,%s,%lld,%lld,%lld,%lld,%u,%.8f,%.8f,%.8f,%d,%d,%d,%u,%u,%u,%u",
                           (unsigned)zyklen, (long long)t0, (long long)frame_ts_us,
                           (long long)(t1 - t0), (long long)(t2 - t1), (long long)(t3 - t2), "NA",
                           (long long)tin, (long long)ti, (long long)tt, (long long)(t6 - t0), (unsigned)summe,
                           (double)p[0], (double)p[1], (double)p[2],
                           p[0] >= TEST_THRESHOLD, p[1] >= TEST_THRESHOLD, p[2] >= TEST_THRESHOLD,
                           (unsigned)heap_caps_get_free_size(kInternal), (unsigned)heap_caps_get_free_size(kPsram),
                           (unsigned)heap_caps_get_minimum_free_size(kInternal),
                           (unsigned)heap_caps_get_minimum_free_size(kPsram))) {
            usb_abort("CYC", zyklen);
            return;
        }
        zyklen++;
        const int64_t jetzt = esp_timer_get_time();
        if (jetzt >= naechste_registerpruefung) {
            kamera_register_t r{};
            const bool gelesen = kamera_register_lesen(&r);
            const bool fixiert = gelesen && kamera_manuell_fixiert(&r) && kamera_register_gleich(&r, &g_reg_baseline);
            const bool heap_ok = heap_caps_check_integrity_all(false);
            registerpruefungen++;
            if (!fixiert) registerabweichungen++;
            if (!heap_ok) heapfehler++;
            if (!emit_crc_line("REG,index=%u,cycle=%u,uptime_us=%lld,read_ok=%d,locked_ok=%d,aec_value=%d,reg_gain=%d,"
                               "wb_r=%d,wb_g=%d,wb_b=%d,com8=%d,ctrl1=%d,heap_integrity=%d",
                               (unsigned)registerpruefungen, (unsigned)zyklen, (long long)jetzt, gelesen ? 1 : 0,
                               fixiert ? 1 : 0, kamera_belichtung(&r), r.gain, r.wb_r, r.wb_g, r.wb_b,
                               r.com8, r.ctrl1, heap_ok ? 1 : 0)) {
                usb_abort("REG", zyklen);
                return;
            }
            naechste_registerpruefung += (int64_t)register_s * 1000000LL;
        }
        if (jetzt >= naechster_snapshot) {
            char id[24];
            snprintf(id, sizeof(id), "c%u", (unsigned)(zyklen - 1));
            if (!kamera_frame_senden("snapimg", id, g_img, kImg, kImg)) {
                usb_abort("SNAPSHOT", zyklen);
                return;
            }
            naechster_snapshot += (int64_t)snapshot_s * 1000000LL;
        }
        vTaskDelay(1);
    }

    const int64_t elapsed = esp_timer_get_time() - start_us;
    char id[24];
    snprintf(id, sizeof(id), "c%u", zyklen ? (unsigned)(zyklen - 1) : 0u);
    if (!kamera_frame_senden("snapimg", id, g_img, kImg, kImg)) {
        usb_abort("FINAL_SNAPSHOT", zyklen);
        return;
    }
    const bool heap_ok_end = heap_caps_check_integrity_all(false);
    const size_t internal_min = heap_caps_get_minimum_free_size(kInternal);
    const size_t psram_min = heap_caps_get_minimum_free_size(kPsram);
    heap_caps_monitor_local_minimum_free_size_stop();
    if (!emit_crc_line("DONE,variant=%s,cycles=%u,elapsed_us=%lld,camera_errors=%u,register_checks=%u,register_drift=%u,"
                       "heap_integrity_failures=%u,heap_integrity_end=%d,internal_total=%u,psram_total=%u,"
                       "internal_min_free=%u,psram_min_free=%u,internal_free_end=%u,psram_free_end=%u,stack_free_min_bytes=%u",
                       TEST_VARIANT, (unsigned)zyklen, (long long)elapsed, (unsigned)kamerafehler,
                       (unsigned)registerpruefungen, (unsigned)registerabweichungen, (unsigned)heapfehler,
                       heap_ok_end ? 1 : 0,
                       (unsigned)heap_caps_get_total_size(kInternal), (unsigned)heap_caps_get_total_size(kPsram),
                       (unsigned)internal_min, (unsigned)psram_min,
                       (unsigned)heap_caps_get_free_size(kInternal), (unsigned)heap_caps_get_free_size(kPsram),
                       (unsigned)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t)))) {
        g_run_state = "USB_ABORT";
        g_usb_failed_at = "DONE";
        g_usb_failed_cycle = zyklen;
        return;
    }
    g_run_state = "DONE";
}

extern "C" void app_main(void)
{
    esp_log_level_set("*", ESP_LOG_WARN);
    initialisieren();
    char line[128];
    while (true) {
        if (fgets(line, sizeof(line), stdin) == nullptr) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        line[strcspn(line, "\r\n")] = 0;
        if (strcmp(line, "PING") == 0) {
            printf("OK PING CAMERA_STABILITY init_ok=%d\n", g_init_ok ? 1 : 0);
        } else if (strcmp(line, "STATUS") == 0) {
            printf("RUN_STATUS,state=%s,usb_error=%s,failed_at=%s,cycle=%u\n",
                   g_run_state, kamera_usb_last_error(), g_usb_failed_at,
                   (unsigned)g_usb_failed_cycle);
        } else if (strcmp(line, "INFO") == 0) {
            befehl_info();
        } else if (strcmp(line, "CHECK") == 0) {
            befehl_check();
        } else if (strncmp(line, "QB ", 3) == 0) {
            befehl_qb(line + 3);
        } else if (strncmp(line, "START ", 6) == 0) {
            befehl_start(line + 6);
        } else if (line[0] != '\0') {
            printf("ERR UNKNOWN_COMMAND %s\n", line);
        }
    }
}