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
#   05_Mikrocontroller_Stabilitaetstest/tests/test_direct_quantization.py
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
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / 'firmware/main/live_input_quantization.h'
CPP = r'''
#include <cstdint>
#include <cstdio>
#include <cmath>
#include "live_input_quantization.h"
static uint8_t m04_reconstruction(uint8_t code) {
#if TEST_INPUT_BITS == 8
    return code;
#elif TEST_RECONSTRUCTION == 1
    return (uint8_t)(17u * code);
#else
    return (uint8_t)((code << 4) | 8u);
#endif
}
[[maybe_unused]] static uint8_t m04_round_code(uint8_t x) {
    return (uint8_t)((15u * (unsigned)x + 127u) / 255u);
}
[[maybe_unused]] static uint8_t m04_cut_code(uint8_t x) {
    return (uint8_t)(x >> 4);
}
int main() {
    // Uebliche Packung: high nibble fuer Pixel 0, low nibble fuer Pixel 1.
    for (unsigned a=0; a<256; ++a) for (unsigned b=0; b<256; ++b) {
        unsigned qa = a, qb = b;
#if TEST_INPUT_BITS == 4 && TEST_RECONSTRUCTION == 1
        qa=m04_round_code((uint8_t)a); qb=m04_round_code((uint8_t)b);
#elif TEST_INPUT_BITS == 4 && TEST_RECONSTRUCTION == 2
        qa=m04_cut_code((uint8_t)a); qb=m04_cut_code((uint8_t)b);
#endif
#if TEST_INPUT_BITS == 4
        const uint8_t packed = (uint8_t)((qa << 4) | qb);
        qa = packed >> 4;
        qb = packed & 15u;
#endif
        uint8_t expect_a=m04_reconstruction((uint8_t)qa);
        uint8_t expect_b=m04_reconstruction((uint8_t)qb);
        uint8_t got_a=live_input_gray((uint8_t)a);
        uint8_t got_b=live_input_gray((uint8_t)b);
        if (got_a!=expect_a || got_b!=expect_b ||
            (int8_t)((int)got_a-128)!=(int8_t)((int)expect_a-128) ||
            (int8_t)((int)got_b-128)!=(int8_t)((int)expect_b-128)) {
            std::printf("MISMATCH input=%u,%u got=%u,%u expected=%u,%u\n",
                         a,b,got_a,got_b,expect_a,expect_b);
            return 1;
        }
    }
    std::puts("OK: alle 65536 Eingabepaare exakt wie M04, inkl. INT8");
    return 0;
}
'''

def main():
    compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
    if not compiler:
        raise SystemExit('C++-Compiler fehlt; fuer diesen isolierten Test c++/clang++ installieren')
    with tempfile.TemporaryDirectory(prefix='m05_quant_test_') as td:
        tmp=Path(td)
        (tmp/'unit.cpp').write_text(CPP)
        for image_size in (96, 128):
            for bits, recon, name in ((8,0,'8bit'),(4,1,'4bit_round'),(4,2,'4bit_cut')):
                config=f'#pragma once\n#define TEST_INPUT_BITS {bits}\n#define TEST_RECONSTRUCTION {recon}\n#define TEST_IMAGE_SIZE {image_size}\n'
                (tmp/'test_config.h').write_text(config)
                binary=tmp/'test_runner'
                cmd=[compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror',
                     '-I',str(tmp),'-I',str(HEADER.parent),str(tmp/'unit.cpp'),'-o',str(binary)]
                subprocess.run(cmd,check=True)
                result=subprocess.run([str(binary)],check=True,capture_output=True,text=True)
                print(f'{image_size}x{image_size}/{name}: {result.stdout.strip()}')
    print('INPUT_QUANTIZATION_CPP_TESTS_OK: 6 Konfigurationen')

if __name__=='__main__':main()