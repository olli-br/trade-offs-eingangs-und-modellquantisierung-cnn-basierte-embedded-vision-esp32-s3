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
#   Datenerfassung
#
# Projektpfad:
#   02_Datenerfassung/imaging.py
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



from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
from PIL import Image

TARGET=96

def png_bytes(im:Image.Image)->bytes:
    out=BytesIO(); im.save(out,format='PNG'); return out.getvalue()

def quantize_plain(im:Image.Image)->Image.Image:
    
    if im.mode != 'L' or im.size != (96,96):
        raise ValueError('Erwartet Grauwertbild L mit 96x96 Pixeln')
    return Image.frombytes('L',im.size,bytes(17*((15*x+127)//255) for x in im.tobytes()))

def quantize_floyd_steinberg(im:Image.Image)->Image.Image:

    if im.mode != 'L' or im.size != (96,96):
        raise ValueError('Erwartet Grauwertbild L mit 96x96 Pixeln')
    w,h=im.size; buf=[float(x) for x in im.tobytes()]; result=bytearray(w*h)
    for y in range(h):
        for x in range(w):
            i=y*w+x; v=min(255,max(0,buf[i])); level=max(0,min(15,int(v/17+0.5)))
            out=level*17;result[i]=out;err=v-out
            if x+1<w: buf[i+1]+=err*7/16
            if y+1<h:
                if x>0:buf[i+w-1]+=err*3/16
                buf[i+w]+=err*5/16
                if x+1<w:buf[i+w+1]+=err/16
    return Image.frombytes('L',(w,h),bytes(result))

def pack_4bit(im:Image.Image)->bytes:
    if im.mode != 'L' or im.size != (96,96):
        raise ValueError('4-Bit-Packung benötigt ein Grauwertbild L mit 96x96 Pixeln')
    src=im.tobytes()
    if any(v%17 for v in src):raise ValueError('4-bit image not quantized to 16 levels')
    return bytes(((src[i]//17)<<4)|(src[i+1]//17) for i in range(0,len(src),2))

@dataclass(frozen=True)
class ImageVariants:
    source_gray_png: bytes
    master_gray_png: bytes
    image8_png: bytes
    image4_png: bytes
    image4_packed: bytes
    dither4_png: bytes
    dither4_packed: bytes
    source_width: int
    source_height: int

def build_variants(gray_data: bytes, width: int = 1600, height: int = 1200) -> ImageVariants:
    
    if (width, height) != (1600, 1200):
        raise ValueError(f'Kameraformat {width}x{height}; UXGA 1600x1200 erforderlich')
    if len(gray_data) != width * height:
        raise ValueError(f'Grauframe ist {len(gray_data)} Byte groß, erwartet {width*height}')
    source = Image.frombytes('L', (width, height), gray_data)
    side = min(width, height)
    master = source.crop(((width-side)//2, (height-side)//2,
                          (width+side)//2, (height+side)//2))
    gray = master.resize((TARGET, TARGET), Image.Resampling.LANCZOS)
    plain = quantize_plain(gray)
    dither = quantize_floyd_steinberg(gray)
    return ImageVariants(png_bytes(source), png_bytes(master), png_bytes(gray),
                         png_bytes(plain), pack_4bit(plain), png_bytes(dither),
                         pack_4bit(dither), width, height)

def build_variants_from_source_png(source_png: bytes) -> ImageVariants:
    
    with Image.open(BytesIO(source_png)) as source:
        if source.format != 'PNG' or source.mode != 'L' or source.size != (1600, 1200):
            raise ValueError('Original muss ein 8-Bit-Grau-PNG mit 1600x1200 Pixeln sein')
        return build_variants(source.tobytes(), *source.size)