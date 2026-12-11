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
#   05_Mikrocontroller_Stabilitaetstest/tests/test_usb_transport.py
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
src = (ROOT / 'firmware/main/kamera.c').read_text()
start = src.index('static const char *g_usb_last_error =')
end = src.index('static esp_err_t switch_camera_size(', start)
func = src[start:end]
assert 'usb_serial_jtag_write_bytes' in func
main = r'''
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#define pdMS_TO_TICKS(x) (x)
static uint8_t wire[16384];
static size_t wire_size;
static int mode, calls;
static bool connected=true;
bool usb_serial_jtag_is_connected(void) {return connected;}
int usb_serial_jtag_write_bytes(const void *data, size_t len, int timeout) {
  (void)timeout; calls++;
  if (mode == 2) return -1;
  if (mode == 3) return 0;
  if (len>256) return -1; // test the 256-byte maximum transfer chunk
  size_t sent=(mode == 1) ? (len>7 ? 7 : len) : len;
  if (wire_size+sent>sizeof(wire)) return -1;
  memcpy(wire+wire_size,data,sent); wire_size+=sent;
  return (int)sent;
}
'''+func+r'''
int main(void) {
  char msg[4000];
  for(size_t i=0;i<sizeof(msg);i++)msg[i]=(char)('a'+i%26);
  mode=1; calls=0; wire_size=0;
  if (!kamera_usb_write_all(msg,sizeof(msg)) || wire_size!=sizeof(msg) || memcmp(wire,msg,sizeof(msg))) return 1;
  if(calls<500) return 2;
  mode=0; calls=0; wire_size=0;
  if (!kamera_usb_write_all(msg,sizeof(msg)) || wire_size!=sizeof(msg) || memcmp(wire,msg,sizeof(msg))) return 3;
  mode=2; if(kamera_usb_write_all(msg,sizeof(msg))) return 4;
  if(strcmp(kamera_usb_last_error(), "WRITE_NEGATIVE")) return 7;
  mode=3; if(kamera_usb_write_all(msg,sizeof(msg))) return 5;
  if(strcmp(kamera_usb_last_error(), "NO_WRITE_PROGRESS")) return 8;
  connected=false; if(kamera_usb_write_all(msg,sizeof(msg))) return 6;
  if(strcmp(kamera_usb_last_error(), "DISCONNECTED")) return 9;
  puts("USB_WRITE_ALL_PARTIAL_AND_FAILURE_OK");
  return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='m05_usb_') as temp:
    folder=Path(temp)
    (folder/'test.c').write_text(main)
    cc=shutil.which('clang') or shutil.which('gcc')
    assert cc,'C compiler not available'
    subprocess.run([cc,'-std=c11','-O2','-Wall','-Wextra','-Werror',str(folder/'test.c'),'-o',str(folder/'test')],check=True)
    subprocess.run([str(folder/'test')],check=True)
print('USB_TRANSPORT_SOURCE_TEST_OK')