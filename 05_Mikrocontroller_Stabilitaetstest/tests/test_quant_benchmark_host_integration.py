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
#   05_Mikrocontroller_Stabilitaetstest/tests/test_quant_benchmark_host_integration.py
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
import sys, tempfile, json, types, zlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
try: import serial
except ImportError:
    serial=types.ModuleType('serial');serial.__version__='3.5'
    serial.SerialException=type('SerialException',(Exception,),{})
    serial.Serial=type('Serial',(),{})
    sys.modules['serial']=serial
import quant_benchmark as qb

def wire(payload):
    return payload+',crc32=%08x'%zlib.crc32(payload.encode('utf-8'))

class FakeLink:
    def __init__(self, port, baud, rawlog):
        self.messages=[]
        self.images={}
    def send(self, text):
        assert text.startswith('QB ')
        fcnt,reps=map(int,text.split()[1:])
        dim=FakeRun.dim
        pixels=dim*dim
        has_extra_sram = dim == 96
        if not has_extra_sram:
            self.messages.append(wire(f'QB_SKIP,location=sram,reason=INSUFFICIENT_CONTIGUOUS_SRAM,bytes={pixels}'))
        self.messages.append(wire(f'QB_START,variant={FakeRun.variant},resolution={dim},frames={fcnt},reps={reps},source_location=psram,output_sram={1 if has_extra_sram else 0},output_psram=1,packed_scratch_location=psram,packed_scratch_bytes={pixels//2},camera_frame=1600x1200,live_code_unchanged=1'))
        for frame in range(fcnt):
            data=bytes((i*27+(i>>1)*37+frame*17)&255 for i in range(pixels))
            self.images[frame]=data
            self.messages.append(wire(f'QB_FRAME,index={frame},resolution={dim},source_sum={sum(data)}'))
            for j in range(5):
                method=qb.METHODS[(j+frame)%5]
                for loc in ((('psram','sram')) if (frame&1) else ('sram','psram')):
                    if loc=='sram' and not has_extra_sram:
                        continue
                    vals=bytes((qb.quantize(x,method)-128)&255 for x in data)
                    self.messages.append(wire(f'QB_SAMPLE,frame={frame},resolution={dim},location={loc},method={method},reps={reps},elapsed_us={300+frame*4},diff_pixels=0,digest={zlib.crc32(vals):08x},pixels={pixels},packed_bytes={pixels//2 if method.endswith("_packed") else 0}'))
            if frame in (0,fcnt-1): self.messages.append(f'FRAME_QB f{frame}')
        self.messages.append(wire(f'QB_DONE,variant={FakeRun.variant},resolution={dim},frames_completed={fcnt},frames_requested={fcnt},ok=1,sink=17'))
    def readline(self, timeout):
        return self.messages.pop(0) if self.messages else None
    def frame_header(self, line):
        return line if line.startswith('FRAME_QB') else None
    def read_frame(self, header, timeout):
        i=int(header.split()[-1][1:]); return ('qbimg','f'+str(i),FakeRun.dim,FakeRun.dim,self.images[i])
    def close(self): pass

class FakeRig:
    def __init__(self,port,baud): pass
    def leds_off(self): return 'OK'
    def angle(self, x): return 'OK'
    def close(self): pass

class FakeRun:
    dim=96
    variant='8qat_sram'
    def __init__(self,a,cfg,manifest,out):
        self.result={'arena':{'reserved_bytes':'249392'},'memory_init':{},'camera':{}}
    def connect_esp(self,esp): pass
    def read_info(self,esp): pass
    def prepare_scene(self,rig): self.result['rig']={}

qb.EspLink=FakeLink
qb.RigController=FakeRig
qb.Run=FakeRun

with tempfile.TemporaryDirectory(prefix='qb_host_') as td:
    wr=Path(td)
    (wr/'assets').mkdir()
    variants={
      '8qat_sram':{'resolution':[96,96],'input_variant':'8bit','arena_location':'internal'},
      '128_8qat':{'resolution':[128,128],'input_variant':'8bit','arena_location':'psram'},
    }
    (wr/'assets'/'manifest.json').write_text(json.dumps({'seed':1,'variants':variants}))
    for variant,dim in [('8qat_sram',96),('128_8qat',128)]:
        FakeRun.dim=dim;FakeRun.variant=variant
        args=types.SimpleNamespace(variant=variant,esp_port='FAKE',rig_port='FAKE2',work_root=str(wr),run_id='TEST')
        try:
            qb.execute(args)
        except SystemExit as exc:
            assert False,str(exc)
        out=wr/'results'/'quant_benchmark_runs'/'TEST'
        report=json.loads((out/(variant+'.json')).read_text())
        expected_locations=2 if dim==96 else 1
        assert report['passed'] and report['samples_count']==12*5*expected_locations
        assert len(report['paired_differences'])==6*expected_locations
        assert len(report['summary'])==5*expected_locations
        assert report['primary_comparison']['target_location']==('sram' if dim==96 else 'psram')
        assert len(report['primary_comparison']['method_summary'])==5
        assert len(report['primary_comparison']['paired_differences'])==5
        assert (out/(variant+'_quant_summary.csv')).is_file()
        assert (out/(variant+'_quant_differences.csv')).is_file()
        assert (out/(variant+'_cut_round_comparison.csv')).is_file()
        assert (out/(variant+'_cut_round_differences.csv')).is_file()
        if dim==128:
            assert report['available_locations']==['psram']
            assert report['skips'][0]['location']=='sram'
        assert len(list(out.glob(variant+'_quant_frame*.png')))==2
        print('QB_FULL_HOST_SIM_OK',variant,report['samples_count'])
print('QB_HOST_INTEGRATION_ALL_OK')