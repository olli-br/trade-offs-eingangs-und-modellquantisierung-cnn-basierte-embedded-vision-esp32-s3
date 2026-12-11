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
//   Mikrocontroller-Inferenz
//
// Projektpfad:
//   04_Mikrocontroller_Inferenz/firmware/main/main.cpp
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
#include <algorithm>
#include <cstdarg>
#include "esp_system.h"
#include "esp_chip_info.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_err.h"
#include "esp_mac.h"
#include "esp_flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"
#include "verification_data.h"
#include "benchmark_config.h"

static uint8_t* g_arena = nullptr;
static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;
static uint8_t* g_source_buffer = nullptr;
static size_t g_arena_used_bytes = 0;
static size_t g_arena_probe_used_bytes = 0;
static size_t g_arena_reserved_bytes = 0;
static size_t g_internal_free_baseline = 0, g_psram_free_baseline = 0;
static size_t g_internal_after_model = 0, g_psram_after_model = 0;
static size_t g_internal_after_source = 0, g_psram_after_source = 0;
static size_t g_internal_after_first = 0, g_psram_after_first = 0;
static size_t g_internal_setup_min = 0, g_psram_setup_min = 0;
static size_t g_internal_warmup_min = 0, g_psram_warmup_min = 0;
static void print_device_info() {
    esp_chip_info_t ci{}; esp_chip_info(&ci);
    const size_t psram_bytes=heap_caps_get_total_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    uint32_t flash_bytes=0; if(esp_flash_get_size(nullptr,&flash_bytes)!=ESP_OK) flash_bytes=0;
    printf("DEVICE_INFO,chip_model=%d,chip_revision=%d,cores=%d,cpu_mhz=%d,flash_bytes=%u,psram_bytes=%u\n",
           (int)ci.model,(int)ci.revision,(int)ci.cores,CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ,(unsigned)flash_bytes,(unsigned)psram_bytes);
}
static inline uint8_t unpack4(const uint8_t* src, int pix) {
    uint8_t b=src[pix>>1];
    uint8_t q=(pix&1)?(b&0x0F):(b>>4);
    return (uint8_t)(BENCH_INPUT_RECONSTRUCTION==2 ? ((q<<4)|8) : q*17);
}
static inline uint8_t source_u8(const uint8_t* src, int pix) {
#if BENCH_INPUT_BITS == 8
    return src[pix];
#else
    return unpack4(src,pix);
#endif
}
static bool fill_input_from_source(const uint8_t* src) {
    const int N=BENCH_IMAGE_WIDTH*BENCH_IMAGE_HEIGHT;
    if (g_input->type==kTfLiteFloat32) {
        float* dst=g_input->data.f;
        for(int i=0;i<N;i++) dst[i]=(((float)source_u8(src,i))-128.0f)/128.0f;
        return true;
    }
    if (g_input->type==kTfLiteInt8) {
        int8_t* dst=g_input->data.int8;
        const float scale=g_input->params.scale;
        const int zp=g_input->params.zero_point;
        if (std::fabs(scale-(1.0f/128.0f))>1.0e-8f || zp!=0) {
            printf("ERR,INT8_INPUT_QUANTIZATION,scale=%.9g,zero_point=%d\n",(double)scale,zp);
            return false;
        }
        for(int i=0;i<N;i++) dst[i]=(int8_t)((int)source_u8(src,i)-128);
        return true;
    }
    return false;

static void get_probs(float p[3]) {
    if (g_output->type==kTfLiteFloat32) {
        for(int i=0;i<3;i++) p[i]=g_output->data.f[i];
    } else if (g_output->type==kTfLiteInt8) {
        float s=g_output->params.scale;
        int z=g_output->params.zero_point;
        for(int i=0;i<3;i++) p[i]=((int)g_output->data.int8[i]-z)*s;
    } else {
        p[0]=p[1]=p[2]=NAN;
    }
}
static tflite::MicroMutableOpResolver<6>& op_resolver() {
    static tflite::MicroMutableOpResolver<6> resolver;
    static bool initialized=false;
    if(!initialized) {
        if (resolver.AddAdd()!=kTfLiteOk || resolver.AddConv2D()!=kTfLiteOk ||
            resolver.AddDepthwiseConv2D()!=kTfLiteOk || resolver.AddFullyConnected()!=kTfLiteOk ||
            resolver.AddLogistic()!=kTfLiteOk || resolver.AddMean()!=kTfLiteOk) {
            printf("ERR,OP_RESOLVER_INIT\n");
        }
        initialized=true;
    }
    return resolver;
}
static bool setup_model() {
    const tflite::Model* model=tflite::GetModel(g_model);
    if (model->version()!=TFLITE_SCHEMA_VERSION) {
        printf("ERR,MODEL_SCHEMA,%" PRIu32 ",%d\n",static_cast<uint32_t>(model->version()),TFLITE_SCHEMA_VERSION);
        return false;
    }
    auto& resolver=op_resolver();
    const size_t probe_bytes=BENCH_TENSOR_ARENA_PROBE_BYTES;
    uint8_t* probe_arena=(uint8_t*)heap_caps_malloc(probe_bytes,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(!probe_arena) {
        printf("ERR,ARENA_PROBE_ALLOC,bytes=%u\n",(unsigned)probe_bytes);
        return false;
    }
    bool probe_ok=false;
    {
        tflite::MicroInterpreter probe(model,resolver,probe_arena,probe_bytes);
        if(probe.AllocateTensors()==kTfLiteOk) {
            g_arena_probe_used_bytes=probe.arena_used_bytes();
            probe_ok=g_arena_probe_used_bytes>0 && g_arena_probe_used_bytes<=probe_bytes;
        }
    }
    heap_caps_free(probe_arena);
    if(!probe_ok) {
        printf("ERR,ARENA_PROBE_FAILED,capacity=%u,used=%u\n",
               (unsigned)probe_bytes,(unsigned)g_arena_probe_used_bytes);
        return false;
    }
    const size_t raw_size=g_arena_probe_used_bytes+(size_t)BENCH_TENSOR_ARENA_MARGIN_BYTES;
    if(raw_size<g_arena_probe_used_bytes || raw_size>probe_bytes) {
        printf("ERR,ARENA_SIZING,probe_used=%u,margin=%u\n",
               (unsigned)g_arena_probe_used_bytes,(unsigned)BENCH_TENSOR_ARENA_MARGIN_BYTES);
        return false;
    }
    g_arena_reserved_bytes=(raw_size+15U)&~((size_t)15U);
    const uint32_t arena_caps=BENCH_ARENA_INTERNAL ? (MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT)
                                                  : (MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    const size_t largest_block=heap_caps_get_largest_free_block(arena_caps);
    if(largest_block < g_arena_reserved_bytes) {
        printf("ERR,ARENA_NOT_FEASIBLE,location=%s,required=%u,largest_block=%u\n",
               BENCH_ARENA_LOCATION,(unsigned)g_arena_reserved_bytes,(unsigned)largest_block);
        return false;
    }
    g_internal_free_baseline=heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    g_psram_free_baseline=heap_caps_get_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(heap_caps_monitor_local_minimum_free_size_start()!=ESP_OK) {
        printf("ERR,HEAP_MONITOR_START\n"); return false;
    }
    g_arena=(uint8_t*)heap_caps_malloc(g_arena_reserved_bytes,arena_caps);
    if(!g_arena) {
        printf("ERR,ARENA_ALLOC,location=%s,required=%u,largest_block=%u\n",
               BENCH_ARENA_LOCATION,(unsigned)g_arena_reserved_bytes,(unsigned)largest_block);
        return false;
    }
    g_interpreter=new tflite::MicroInterpreter(model,resolver,g_arena,g_arena_reserved_bytes);
    if(!g_interpreter || g_interpreter->AllocateTensors()!=kTfLiteOk) {
        printf("ERR,ALLOCATE_TENSORS,location=%s,reserved=%u\n",
               BENCH_ARENA_LOCATION,(unsigned)g_arena_reserved_bytes);
        return false;
    }
    g_arena_used_bytes=g_interpreter->arena_used_bytes();
    if(g_arena_used_bytes==0 || g_arena_used_bytes>g_arena_reserved_bytes) {
        printf("ERR,ARENA_USED_INVALID,reserved=%u,used=%u\n",
               (unsigned)g_arena_reserved_bytes,(unsigned)g_arena_used_bytes);
        return false;
    }
    g_input=g_interpreter->input(0);g_output=g_interpreter->output(0);
    if(!g_input || !g_output || !g_input->dims || g_input->dims->size!=4 ||
       g_input->dims->data[0]!=1 || g_input->dims->data[1]!=BENCH_IMAGE_HEIGHT ||
       g_input->dims->data[2]!=BENCH_IMAGE_WIDTH || g_input->dims->data[3]!=1) {
        printf("ERR,INPUT_SHAPE\n");return false;
    }
    if(!g_output || !g_output->dims) { printf("ERR,OUTPUT_NULL\n"); return false; }
    int output_elements=1;
    for(int i=0;i<g_output->dims->size;i++)output_elements*=g_output->dims->data[i];
    if(output_elements!=3) { printf("ERR,OUTPUT_SHAPE,elements=%d\n",output_elements); return false; }
#if BENCH_MODEL_INT8
    if(g_input->type!=kTfLiteInt8 || g_output->type!=kTfLiteInt8) {
        printf("ERR,EXPECTED_INT8,input=%d,output=%d\n",(int)g_input->type,(int)g_output->type);return false;
    }
#else
    if(g_input->type!=kTfLiteFloat32 || g_output->type!=kTfLiteFloat32) {
        printf("ERR,EXPECTED_FP32,input=%d,output=%d\n",(int)g_input->type,(int)g_output->type);return false;
    }
#endif

    g_internal_setup_min=heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    g_psram_setup_min=heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(heap_caps_monitor_local_minimum_free_size_stop()!=ESP_OK) {
        printf("ERR,HEAP_MONITOR_SETUP_STOP\n");return false;
    }
    printf("MODEL_OK,bytes=%u\n",g_model_len);
    printf("ARENA_OK,method=measured_then_tight_capacity,location=%s,probe_used_bytes=%u,reserved_bytes=%u,used_bytes=%u,margin_bytes=%u\n",
           BENCH_ARENA_LOCATION,(unsigned)g_arena_probe_used_bytes,
           (unsigned)g_arena_reserved_bytes,(unsigned)g_arena_used_bytes,
           (unsigned)BENCH_TENSOR_ARENA_MARGIN_BYTES);
    return true;
}
static char g_line_buf[1280];
static uint32_t crc32_ieee(const char* s, size_t n) {
    uint32_t c=0xFFFFFFFFu;
    for(size_t i=0;i<n;i++) {
        c^=(uint8_t)s[i];
        for(int k=0;k<8;k++) c=(c>>1)^(0xEDB88320u&(0u-(c&1u)));
    }
    return ~c;
}
static bool emit_crc_line(const char* fmt, ...) __attribute__((format(printf,1,2)));
static bool emit_crc_line(const char* fmt, ...) {
    va_list ap; va_start(ap,fmt);
    const int len=vsnprintf(g_line_buf,sizeof(g_line_buf),fmt,ap);
    va_end(ap);
    if(len<0 || (size_t)len>=sizeof(g_line_buf)) {
        printf("ERR,LINE_BUFFER,len=%d\n",len);
        return false;
    }
    printf("%s,crc32=%08" PRIx32 "\n",g_line_buf,crc32_ieee(g_line_buf,(size_t)len));
    return true;
}
static void print_tensor_info() {
    printf("INPUT_OK,bytes=%d,type=%d,scale=%.9g,zero_point=%" PRId32 "\n",
           g_input->bytes,(int)g_input->type,(double)g_input->params.scale,
           static_cast<int32_t>(g_input->params.zero_point));
    printf("OUTPUT_OK,bytes=%d,type=%d,scale=%.9g,zero_point=%" PRId32 "\n",
           g_output->bytes,(int)g_output->type,(double)g_output->params.scale,
           static_cast<int32_t>(g_output->params.zero_point));
}
static bool one_inference(const uint8_t* src,float p[3],int64_t* total_us,int64_t* invoke_us,int64_t* input_us) {
    int64_t t0=esp_timer_get_time();
    if(!fill_input_from_source(src)) return false;
    int64_t ti=esp_timer_get_time();
    if(g_interpreter->Invoke()!=kTfLiteOk) return false;
    int64_t tj=esp_timer_get_time();
    get_probs(p);
    volatile int d0=p[0]>=BENCH_THRESHOLD;
    volatile int d1=p[1]>=BENCH_THRESHOLD;
    volatile int d2=p[2]>=BENCH_THRESHOLD;
    (void)d0;(void)d1;(void)d2;
    int64_t t1=esp_timer_get_time();
    *input_us=ti-t0;
    *invoke_us=tj-ti;
    *total_us=t1-t0;
    return true;
}
static void run_benchmark() {
    printf("FLOAT_FORMAT_PRIME,scale=%.9g,prob=%.8f\n", 0.0078125, 0.87654321);
    fflush(stdout);
    print_device_info();
    printf("BENCHMARK_START,variant=%s,input_bits=%d,model_int8=%d,arena_location=%s,warmup_rounds=%d,measured_rounds=%d\n",
           BENCH_VARIANT,BENCH_INPUT_BITS,BENCH_MODEL_INT8,BENCH_ARENA_LOCATION,BENCH_WARMUP_ROUNDS,BENCH_MEASURED_ROUNDS);
    fflush(stdout);
    size_t internal_total=heap_caps_get_total_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    size_t psram_total=heap_caps_get_total_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    const size_t result_count=24U;
    const size_t internal_free_before_buffers=heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    const size_t psram_free_before_buffers=heap_caps_get_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    int64_t* total_us_buf=(int64_t*)heap_caps_malloc(result_count*sizeof(int64_t),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    int64_t* invoke_us_buf=(int64_t*)heap_caps_malloc(result_count*sizeof(int64_t),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    int64_t* input_us_buf=(int64_t*)heap_caps_malloc(result_count*sizeof(int64_t),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    float* probs_buf=(float*)heap_caps_malloc(result_count*3U*sizeof(float),MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(!total_us_buf || !invoke_us_buf || !input_us_buf || !probs_buf) { printf("ERR,RESULT_BUFFER_ALLOC\n"); return; }
    const size_t internal_free_after_buffers=heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    const size_t psram_free_after_buffers=heap_caps_get_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    const size_t result_payload_bytes=result_count*(3U*sizeof(int64_t)+3U*sizeof(float));
    size_t internal_free_start=0;
    size_t psram_free_start=0;
    if(!setup_model()) {
        printf("BENCHMARK_ABORT\n");
        return;
    }
    internal_free_start=g_internal_free_baseline; psram_free_start=g_psram_free_baseline;
    g_internal_after_model=heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    g_psram_after_model=heap_caps_get_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    const size_t source_bytes=(BENCH_INPUT_BITS==8)?(BENCH_IMAGE_WIDTH*BENCH_IMAGE_HEIGHT):(BENCH_IMAGE_WIDTH*BENCH_IMAGE_HEIGHT/2);
    g_source_buffer=(uint8_t*)heap_caps_malloc(source_bytes,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(!g_source_buffer) { printf("ERR,SOURCE_BUFFER_ALLOC,bytes=%u\n",(unsigned)source_bytes); return; }
    printf("SOURCE_BUFFER_OK,bytes=%u,location=PSRAM\n",(unsigned)source_bytes);
    g_internal_after_source=heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    g_psram_after_source=heap_caps_get_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    for(int i=0;i<24;i++) {
        if(g_verification[i].bytes!=source_bytes) { printf("ERR,SOURCE_LENGTH\n"); return; }
    }
    if(heap_caps_monitor_local_minimum_free_size_start()!=ESP_OK) {
        printf("ERR,HEAP_MONITOR_WARMUP_START\n");return;
    }
    {
        float p[3]; int64_t tt,ti,tprep;
        memcpy(g_source_buffer,g_verification[0].data,g_verification[0].bytes);
        if(!one_inference(g_source_buffer,p,&tt,&ti,&tprep)) { printf("ERR,FIRST_INFERENCE\n"); return; }
        g_internal_after_first=heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
        g_psram_after_first=heap_caps_get_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
        vTaskDelay(1);
    }
    for(int r=0;r<BENCH_WARMUP_ROUNDS;r++) {
        for(int i=0;i<24;i++) {
            float p[3]; int64_t tt,ti,tprep;
            memcpy(g_source_buffer,g_verification[i].data,g_verification[i].bytes);
            if(!one_inference(g_source_buffer,p,&tt,&ti,&tprep)) {
                printf("ERR,WARMUP_INVOKE,round=%d,image=%d\n",r,i);
                return;
            }
            vTaskDelay(1);
        }
    }
    g_internal_warmup_min=heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    g_psram_warmup_min=heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(heap_caps_monitor_local_minimum_free_size_stop()!=ESP_OK) {
        printf("ERR,HEAP_MONITOR_WARMUP_STOP\n");return;
    }
    printf("WARMUP_DONE,cycles=%d\n",BENCH_WARMUP_ROUNDS*24);
    fflush(stdout);
    if(heap_caps_monitor_local_minimum_free_size_start()!=ESP_OK) {
        printf("ERR,HEAP_MONITOR_ROUND_START\n");return;
    }
    int cycles=0;
    size_t internal_min=0, psram_min=0;
    for(int r=0;r<BENCH_MEASURED_ROUNDS;r++) {
        for(int i=0;i<24;i++) {
            float p[3]; int64_t tt,ti,tprep;
            memcpy(g_source_buffer,g_verification[i].data,g_verification[i].bytes);
            if(!one_inference(g_source_buffer,p,&tt,&ti,&tprep)) {
                printf("ERR,MEASURE_INVOKE,round=%d,image=%d\n",r,i);
                fflush(stdout);
                return;
            }
            const size_t k=(size_t)i;
            total_us_buf[k]=tt; invoke_us_buf[k]=ti; input_us_buf[k]=tprep;
            probs_buf[3U*k+0U]=p[0]; probs_buf[3U*k+1U]=p[1]; probs_buf[3U*k+2U]=p[2];
            cycles++;
            vTaskDelay(1);
        }
        if(r==0) {
            const size_t round_internal_min=heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
            const size_t round_psram_min=heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
            if(heap_caps_monitor_local_minimum_free_size_stop()!=ESP_OK) {
                printf("ERR,HEAP_MONITOR_ROUND_STOP\n"); return;
            }
            internal_min=std::min({g_internal_free_baseline,g_internal_setup_min,
                                   g_internal_after_model,g_internal_after_source,
                                   g_internal_warmup_min,g_internal_after_first,round_internal_min});
            psram_min=std::min({g_psram_free_baseline,g_psram_setup_min,
                                g_psram_after_model,g_psram_after_source,
                                g_psram_warmup_min,g_psram_after_first,round_psram_min});
            print_tensor_info();
        }
        for(int i=0;i<24;i++) {
            const size_t k=(size_t)i;
            const float* p=&probs_buf[3U*k];
            if(!emit_crc_line("MEAS,%s,%d,%d,%s,%s,%" PRId64 ",%" PRId64 ",%" PRId64 ",%.8f,%.8f,%.8f,%d,%d,%d",
                   BENCH_VARIANT,r,i,g_verification[i].id,g_verification[i].state,
                   total_us_buf[k],invoke_us_buf[k],input_us_buf[k],(double)p[0],(double)p[1],(double)p[2],
                   p[0]>=BENCH_THRESHOLD,p[1]>=BENCH_THRESHOLD,p[2]>=BENCH_THRESHOLD)) {
                fflush(stdout); return;
            }
        }
        printf("ROUND_DONE,variant=%s,round=%d,cycles=%d\n",BENCH_VARIANT,r,cycles);
        fflush(stdout);
    }
    size_t internal_peak=internal_total-internal_min, internal_delta=internal_free_start-internal_min;
    size_t psram_peak=psram_total-psram_min, psram_delta=psram_free_start-psram_min;
    if(!emit_crc_line("MEMORY,variant=%s,internal_total=%u,internal_free_start=%u,internal_min_free=%u,internal_peak_used=%u,"
           "internal_peak_delta=%u,psram_total=%u,psram_free_start=%u,psram_min_free=%u,psram_peak_used=%u,psram_peak_delta=%u,"
           "model_bytes=%u,source_buffer_bytes=%u,input_tensor_bytes=%d,arena_reserved_bytes=%u,arena_used_bytes=%u,arena_probe_used_bytes=%u,arena_location=%s,"
           "internal_after_model=%u,psram_after_model=%u,internal_after_source=%u,psram_after_source=%u,internal_after_first=%u,psram_after_first=%u,"
           "measurement_buffer_payload_bytes=%u,measurement_buffer_location=psram,"
           "internal_free_before_buffers=%u,internal_free_after_buffers=%u,"
           "psram_free_before_buffers=%u,psram_free_after_buffers=%u,"
           "heap_peak_scope=model_setup_first_invoke_warmup_first_measured_round_excluding_status_output,"
           "low_watermark_semantics=conservative_per_region",
           BENCH_VARIANT,(unsigned)internal_total,(unsigned)internal_free_start,(unsigned)internal_min,(unsigned)internal_peak,(unsigned)internal_delta,
           (unsigned)psram_total,(unsigned)psram_free_start,(unsigned)psram_min,(unsigned)psram_peak,(unsigned)psram_delta,
           g_model_len,(unsigned)source_bytes,g_input->bytes,(unsigned)g_arena_reserved_bytes,(unsigned)g_arena_used_bytes,
           (unsigned)g_arena_probe_used_bytes,BENCH_ARENA_LOCATION,
           (unsigned)g_internal_after_model,(unsigned)g_psram_after_model,(unsigned)g_internal_after_source,(unsigned)g_psram_after_source,
           (unsigned)g_internal_after_first,(unsigned)g_psram_after_first,
           (unsigned)result_payload_bytes,
           (unsigned)internal_free_before_buffers,(unsigned)internal_free_after_buffers,
           (unsigned)psram_free_before_buffers,(unsigned)psram_free_after_buffers)) { fflush(stdout); return; }

    printf("BENCHMARK_DONE,variant=%s,measured_cycles=%d\n",BENCH_VARIANT,cycles);
    fflush(stdout);
}
[[maybe_unused]] static void run_stability() {
    print_device_info();
    printf("STAB_BOOT,variant=%s,reset_reason=%d\n",BENCH_VARIANT,(int)esp_reset_reason());
    if(!setup_model()) {
        printf("STAB_ERROR,MODEL_SETUP\n");
        return;
    }
    const size_t source_bytes=(BENCH_INPUT_BITS==8)?(BENCH_IMAGE_WIDTH*BENCH_IMAGE_HEIGHT):(BENCH_IMAGE_WIDTH*BENCH_IMAGE_HEIGHT/2);
    g_source_buffer=(uint8_t*)heap_caps_malloc(source_bytes,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(!g_source_buffer) {
        printf("STAB_ERROR,SOURCE_BUFFER_ALLOC,bytes=%u\n",(unsigned)source_bytes);
        return;
    }
    printf("STAB_SOURCE_BUFFER_OK,bytes=%u,location=PSRAM\n",(unsigned)source_bytes);
    print_tensor_info();
    for(int i=0;i<24;i++) {
        if(g_verification[i].bytes!=source_bytes) {
            printf("STAB_ERROR,VERIFICATION_BYTES,image=%d,expected=%u,actual=%u\n",
                   i,(unsigned)source_bytes,(unsigned)g_verification[i].bytes);
            return;
        }
    }
    memcpy(g_source_buffer,g_verification[0].data,source_bytes);
    float p0[3]; int64_t tt0=0,ti0=0,tprep0=0;
    if(!one_inference(g_source_buffer,p0,&tt0,&ti0,&tprep0)) {
        printf("STAB_ERROR,PRECHECK_INVOKE\n");
        return;
    }
    if(!std::isfinite(p0[0]) || !std::isfinite(p0[1]) || !std::isfinite(p0[2])) {
        printf("STAB_ERROR,PRECHECK_NONFINITE\n");
        return;
    }
    vTaskDelay(1);
    printf("STAB_READY,variant=%s,duration_s=%d,input_source=stored_verification_set\n",
           BENCH_VARIANT,BENCH_STABILITY_SECONDS);
    const int64_t stab_start_us=esp_timer_get_time();
    uint32_t cycles=0;
    while((esp_timer_get_time()-stab_start_us) < (int64_t)BENCH_STABILITY_SECONDS*1000000LL) {
        const int image=(int)(cycles%24U);
        memcpy(g_source_buffer,g_verification[image].data,source_bytes);
        float p[3]; int64_t tt=0,ti=0,tprep=0;
        if(!one_inference(g_source_buffer,p,&tt,&ti,&tprep)) {
            printf("STAB_ERROR,INVOKE,image=%d,cycle=%u\n",image,(unsigned)cycles);
            return;
        }
        if(!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
            printf("STAB_ERROR,NONFINITE,image=%d,cycle=%u\n",image,(unsigned)cycles);
            return;
        }
        cycles++;
        if(cycles%25U==0U) {
            printf("STAB_HEARTBEAT,cycles=%u,elapsed_s=%lld,image=%d\n",
                   (unsigned)cycles,
                   (long long)((esp_timer_get_time()-stab_start_us)/1000000LL),
                   image);
        }
        vTaskDelay(1);
    }
    printf("STAB_DONE,variant=%s,cycles=%u,elapsed_us=%lld,input_source=stored_verification_set\n",
           BENCH_VARIANT,(unsigned)cycles,
           (long long)(esp_timer_get_time()-stab_start_us));
}
extern "C" void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(10000));
#if BENCH_MODE_STABILITY
    run_stability();
#else
    run_benchmark();
#endif
}