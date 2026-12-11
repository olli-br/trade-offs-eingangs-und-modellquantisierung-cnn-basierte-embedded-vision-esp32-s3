#!/usr/bin/env python3
# =============================================================================
# Bachelorarbeit | Embedded Vision auf dem ESP32-S3
# =============================================================================
#
# Arbeit:
#   Systematische Analyse der Trade-offs zwischen Eingangs- und
#   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
#   auf einem ESP32-S3-Mikrocontroller
#
# Teilbereich:
#   Mikrocontroller-Stabilitaetstest (Kamera-Dauertest)
#
# Projektpfad:
#   05_Mikrocontroller_Stabilitaetstest/tests/test_quant_benchmark.py
#
# Autor:    Oliver Braun
# GitHub:   https://github.com/olli-br
# Webseite: http://olli-br.de
# Jahr:     2026
#
# Copyright (c) 2026 Oliver Braun
# SPDX-License-Identifier: MIT
# Lizenztext: LICENSE im Hauptordner des Repositorys
# =============================================================================



from pathlib import Path
import subprocess, tempfile, json, sys, types, zlib, os
r=Path(__file__).resolve().parents[1]
s=(r/'firmware/main/main.cpp').read_text()
start=s.index('static inline uint8_t qb_gray(')
end=s.index('static const char* qb_method_name(',start)
logic=s[start:end]
cpp=r'''#include <cstdint>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <algorithm>
static int kPixels=0;
'''+logic+r'''
int main() {
  for (int dim: {96,128}) {
    kPixels=dim*dim;
    std::vector<uint8_t> src(kPixels), packed(kPixels/2);
    std::vector<int8_t> dest(kPixels);
    for (int seed=0;seed<8;seed++) {
      for (int i=0;i<kPixels;i++) src[i]=(uint8_t)((i*73 + (i>>3)*29 + seed*17)&255);
      for (int method=0;method<5;method++) {
        qb_transform(src.data(),dest.data(),packed.data(),method);
        unsigned differs=0;
        for (int i=0;i<kPixels;i++) {
          const int8_t ref=(int8_t)((int)qb_gray(src[i],method)-128);
          differs += dest[i]!=ref;
        }
        if (differs) { printf("ERR %d %d %d %u\\n",dim,seed,method,differs); return 1; }
        if (method==3 || method==4) {
          for(int i=0;i<kPixels;i+=2) {
            auto code=[&](uint8_t x)->uint8_t {return method==3?((15u*x+127u)/255u):(x>>4);};
            uint8_t p=(uint8_t)((code(src[i])<<4)|code(src[i+1]));
            if (packed[i/2]!=p) {printf("PACK_ERR\\n");return 2;}
          }
        }
      }
    }
    printf("QB_CPP_EXACT_OK dim=%d seeds=8 pixels=%d\\n",dim,kPixels);
  }
  return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='qb_cpp_') as td:
    t=Path(td)
    (t/'qb.cpp').write_text(cpp)
    cmd=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror',str(t/'qb.cpp'),'-o',str(t/'qb')]
    p=subprocess.run(cmd,text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    p=subprocess.run([str(t/'qb')],text=True,capture_output=True)
    assert p.returncode==0,p.stdout+p.stderr
    print(p.stdout.strip())
# Host validation of complete synthetic rounds including images, repeated images
sys.path.insert(0,str(r/'tools'))
try:
 import serial
except ImportError:
 serial=types.ModuleType('serial');serial.__version__='3.5'
 serial.SerialException=type('SerialException',(Exception,),{})
 serial.Serial=type('Serial',(),{})
 sys.modules['serial']=serial
import quant_benchmark as qb
for dimension in (96,128):
    frames=12; reps=48; samples=[]; images={}
    for f in range(frames):
        data=bytes(((i*73+(i>>3)*29+f*17)&255) for i in range(dimension*dimension))
        if f in (0,frames-1): images[f]=data
        for loc in qb.DESTINATIONS:
            for method in qb.METHODS:
                out=bytes((qb.quantize(x,method)-128)&255 for x in data)
                samples.append(dict(frame=f,location=loc,method=method,resolution=dimension,reps=reps,
                                    elapsed_us=10000+f*13,diff_pixels=0,digest=f'{zlib.crc32(out):08x}',
                                    pixels=dimension*dimension,packed_bytes=(dimension*dimension//2 if method.endswith('_packed') else 0),
                                    per_operation_us=(10000+f*13)/reps))
    assert qb.validate_samples(samples,images,set(),frames,dimension,reps)==['sram','psram']
    assert len(qb.summarize(samples))==10
    corrupt=samples[0]['digest']
    samples[0]['digest']='00000000'
    try: qb.validate_samples(samples,images,set(),frames,dimension,reps)
    except Exception: pass
    else: raise AssertionError('did not detect corruption')
    samples[0]['digest']=corrupt
    assert qb.validate_samples(samples,images,{'sram'} if False else set(),frames,dimension,reps)
    print(f'QB_HOST_CRC_AND_FRAME_CHECK_OK dim={dimension}, samples={len(samples)}')
print('ALL_QB_TESTS_OK')