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
#   05_Mikrocontroller_Stabilitaetstest/tools/capture_camera_stability.py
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



import argparse
import csv
import datetime
import gzip
import json
import platform
import statistics
import sys
import time
from pathlib import Path
import serial
from PIL import Image, __version__ as PILLOW_VERSION
from common import check_crc, dump_json, kv, load_config, status_kv, work_root
from serial_devices import DeviceError, EspLink, RigController

CYCLE_FIELDS = (
    'cycle', 'uptime_us', 'frame_ts_us', 'capture_us', 'preprocess_us', 'fb_return_us',
    'q4_us', 'input_us', 'invoke_us', 'total_us',
    'cycle_us', 'sum96', 'p_screw', 'p_nut', 'p_washer', 'd_screw', 'd_nut', 'd_washer',
    'internal_free', 'psram_free', 'internal_min_free', 'psram_min_free')
DECISION_INDEX = tuple(CYCLE_FIELDS.index(n) for n in ('d_screw', 'd_nut', 'd_washer'))
REGISTER_FIELDS = ('index', 'cycle', 'uptime_us', 'read_ok', 'locked_ok', 'aec_value', 'reg_gain',
                   'wb_r', 'wb_g', 'wb_b', 'com8', 'ctrl1', 'heap_integrity')
REBOOT_MARKERS = ('ESP-ROM', 'rst:0x', 'Guru Meditation', 'Backtrace:', 'abort() was called',
                  'Rebooting...', 'Task watchdog got triggered')

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def save_gray(path, width, height, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.frombytes('L', (width, height), data).save(path, format='PNG')

class Run:
    def __init__(self, a, cfg, manifest, outdir):
        self.a = a
        self.cfg = cfg
        self.m = manifest
        self.outdir = outdir
        self.v = a.variant
        self.bits = int(manifest['variants'][a.variant]['input_bit_depth'])
        self.input_variant = manifest['variants'][a.variant]['input_variant']
        self.arena_location = manifest['variants'][a.variant]['arena_location']
        self.cfg = dict(cfg, resolution=manifest['variants'][a.variant]['resolution'])
        self.result = {
            'schema': 2,
            'variant': a.variant,
            'mode': 'check_only' if a.check_only else 'stability',
            'seed': manifest['seed'],
            'resolution': self.cfg['resolution'],
            'input_source': 'camera_live_ov2640_y8_uxga',
            'duration_s_requested': a.duration,
            'duration_s_config': int(cfg['duration_seconds']),
            'trial_run': a.duration != int(cfg['duration_seconds']),
            'passed': False,
            'fail_reasons': [],
            'scene': manifest['scene'],
            'model': manifest['variants'][a.variant],
            'host': {'started_utc': utc_now(), 'python': platform.python_version(),
                     'pillow': PILLOW_VERSION, 'pyserial': serial.__version__,
                     'platform': platform.platform()},
            'sources': manifest['sources'],
        }

    def fail(self, reason):
        if reason not in self.result['fail_reasons']:
            self.result['fail_reasons'].append(reason)
        print(f'CAMERA_STABILITY_FAIL {reason}', file=sys.stderr, flush=True)

    def connect_esp(self, esp):
        deadline = time.monotonic() + int(self.cfg['esp_startup_timeout_seconds'])
        while time.monotonic() < deadline:
            esp.send('PING')
            line = esp.wait_for('OK PING CAMERA_STABILITY', 2.0)
            if line:
                print(f'ESP_READY {line}', flush=True)
                return
        raise DeviceError('ESP32-S3 antwortet nicht auf PING: Port, Flash und USB-Kabel pruefen')

    def read_info(self, esp):
        esp.send('INFO')
        info = {}
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            line = esp.readline(1.0)
            if line is None:
                continue
            if line == 'INFO_END':
                break
            if line.startswith('DEVICE_INFO,'):
                info['device'] = kv(line)
            elif line.startswith('INPUT_OK,'):
                info['input_tensor'] = kv(line)
            elif line.startswith('OUTPUT_OK,'):
                info['output_tensor'] = kv(line)
            elif line.startswith('OK RESTORE_CAMERA'):
                info['restore_reply'] = line
            elif ',crc32=' in line:
                payload = check_crc(line)
                if payload is None:
                    raise DeviceError(f'CRC-Fehler in INFO-Zeile: {line[:60]}')
                name = payload.split(',', 1)[0]
                if name == 'CAM_STATUS':
                    info['camera_status_line'] = payload.split(',', 1)[1]
                elif name in ('TEST_INFO', 'ARENA', 'ARENA_CAPACITY', 'MEM_INIT'):
                    info[name.lower()] = kv(payload)
        else:
            raise DeviceError('INFO_END nicht empfangen')
        self.result['device'] = info.get('device')
        self.result['firmware_info'] = info.get('test_info')
        self.result['arena'] = info.get('arena')
        self.result['arena_capacity'] = info.get('arena_capacity')
        self.result['memory_init'] = info.get('mem_init')
        self.result['input_tensor'] = info.get('input_tensor')
        self.result['output_tensor'] = info.get('output_tensor')
        ti = info.get('test_info') or {}
        if ti.get('init_ok') != '1':
            cap = info.get('arena_capacity') or {}
            mem = info.get('mem_init') or {}
            raise DeviceError(
                f"Initialisierung auf dem Board fehlgeschlagen: {ti.get('init_error')}; "
                f"init_order={ti.get('init_order', 'unbekannt')}, "
                f"arena_required={cap.get('requested_bytes', 'unbekannt')} B, "
                f"internal_largest_before_arena={cap.get('internal_largest_before', 'unbekannt')} B, "
                f"internal_after_usb={mem.get('internal_after_usb', 'unbekannt')} B, "
                f"internal_largest_after_usb={mem.get('internal_largest_after_usb', 'unbekannt')} B, "
                f"internal_after_camera={mem.get('internal_after_camera', 'unbekannt')} B, "
                f"internal_largest_after_camera={mem.get('internal_largest_after_camera', 'unbekannt')} B, "
                f"internal_after_model={mem.get('internal_after_model', 'unbekannt')} B"
            )
        if ti.get('variant') != self.v:
            raise DeviceError(f"Geflashte Firmware ist {ti.get('variant')}, erwartet {self.v}")
        if (ti.get('input_preparation') != 'direct_to_tensor' or
                ti.get('q4_packed_buffer') != '0' or
                ti.get('input_transform_time_in_input_us') != '1'):
            raise DeviceError('Firmware benutzt nicht den direkten Live-Quantisierungspfad')
        if int(ti.get('q4_reconstruction', -1)) != {'8bit': 0, '4bit_round': 1, '4bit_cut': 2}[self.input_variant]:
            raise DeviceError('Quantisierungsverfahren auf dem Board weicht vom M04-Manifest ab')
        if ti.get('arena_location') != self.arena_location or ti.get('image') != f'{self.cfg["resolution"][0]}x{self.cfg["resolution"][1]}':
            raise DeviceError('Arena-Speicherort oder Modellaufloesung weicht vom Manifest ab')
        frozen = self.m['camera']['frozen_status']
        live = status_kv(info.get('camera_status_line', ''))
        mismatch = {k: [frozen[k], live.get(k)] for k in frozen if k != 'firmware' and live.get(k) != frozen[k]}
        self.result['camera'] = {
            'restore_reply': info.get('restore_reply'),
            'status_line': info.get('camera_status_line'),
            'frozen_status_line': self.m['camera']['frozen_status_line'],
            'compared_keys': sorted(k for k in frozen if k != 'firmware'),
            'mismatched_keys': mismatch,
            'status_matches_dataset_config': not mismatch,
        }
        if mismatch:
            raise DeviceError(f'Kamerastatus weicht von dataset_config.json ab: {mismatch}')
        print(f"CAMERA_STATUS_OK keys={len(frozen) - 1} arena_reserved={self.result['arena'].get('reserved_bytes')}",
              flush=True)

    def prepare_scene(self, rig):
        scene = self.m['scene']
        rig_info = {'ping': rig.ping(), 'status_initial': rig.status()}
        rig_info['angle_reply'] = rig.angle(scene['turntable_angle_deg'])
        turn = float(self.m['camera']['turn_settle_s'])
        time.sleep(turn)
        rig_info['leds_reply'] = rig.leds(scene['light_command'])
        settle = float(self.m['camera']['light_settle_s'])
        time.sleep(settle)
        rig_info['turn_settle_s'] = turn
        rig_info['light_settle_s'] = settle
        rig_info['status_before'] = rig.status()
        st = status_kv(rig_info['status_before'])
        want_leds, want_pwm = scene['light_command'].split()[1:3]
        if st.get('leds') != want_leds or st.get('pwm') != want_pwm or float(st.get('angle', -1)) != scene['turntable_angle_deg']:
            raise DeviceError(f"Arduino-Status passt nicht zur Szene: {rig_info['status_before']}")
        self.result['rig'] = rig_info
        print(f"SCENE_READY image={scene['image']} light='{scene['light_command']}' turntable={scene['turntable_angle_deg']}",
              flush=True)

    def check_frame(self, esp, tag):
        """Pruefbild vor (tag='start') oder nach (tag='end') dem Dauerbetrieb."""
        esp.send('CHECK')
        frames = {}
        t0 = time.monotonic()
        deadline = t0 + int(self.cfg['check_timeout_seconds'])
        result = None
        while time.monotonic() < deadline:
            line = esp.readline(1.0)
            if line is None:
                continue
            if line.startswith('CHECK_ERROR,'):
                raise DeviceError(f'Pruefbild fehlgeschlagen: {line}')
            header = esp.frame_header(line)
            if header:
                kind, _, w, h, data = esp.read_frame(header, int(self.cfg['check_timeout_seconds']))
                frames[kind] = (w, h, data)
                print(f'CHECK_FRAME {kind} {w}x{h}', flush=True)
                continue
            if line.startswith('CHECK_RESULT,'):
                payload = check_crc(line)
                if payload is None:
                    raise DeviceError('CRC-Fehler in CHECK_RESULT')
                result = kv(payload)
                break
        noetig = ('raw', 'mcuimg', 'inputgray')
        if result is None or not all(k in frames for k in noetig):
            raise DeviceError('Pruefbild unvollstaendig empfangen')
        fw, fh = self.cfg['camera_frame']
        w, h = self.cfg['resolution']
        if (frames['raw'][:2] != tuple(self.cfg['camera_frame']) or
                frames['mcuimg'][:2] != (w,h) or frames['inputgray'][:2] != (w,h)):
            raise DeviceError('Pruefbild hat abweichende Roh-, Lanczos- oder Modelleingangsaufloesung')
        raw = frames['raw'][2]
        mcu = frames['mcuimg'][2]
        tensor_input = frames['inputgray'][2]
        side = min(fw, fh)
        box = ((fw - side) // 2, (fh - side) // 2, (fw + side) // 2, (fh + side) // 2)
        pillow = Image.frombytes('L', (fw, fh), raw).crop(box).resize((w, h), Image.Resampling.LANCZOS).tobytes()
        diff = [abs(x - y) for x, y in zip(mcu, pillow)]
        base = self.outdir / 'images'
        save_gray(base / f'{self.v}_{tag}_frame_1600x1200.png', fw, fh, raw)
        save_gray(base / f'{self.v}_{tag}_mcu_{w}x{h}.png', w, h, mcu)
        save_gray(base / f'{self.v}_{tag}_pillow_{w}x{h}.png', w, h, pillow)
        save_gray(base / f'{self.v}_{tag}_model_input_{w}x{h}.png', w, h, tensor_input)
        bilder = ['frame_1600x1200', f'mcu_{w}x{h}', f'pillow_{w}x{h}', f'model_input_{w}x{h}']
        if self.input_variant == '8bit':
            expected_input = mcu
        elif self.input_variant == '4bit_round':
            expected_input = bytes(17*((15*x+127)//255) for x in mcu)
        elif self.input_variant == '4bit_cut':
            expected_input = bytes(16*(x >> 4)+8 for x in mcu)
        else:
            raise DeviceError('Unbekannte Eingangsrepräsentation: ' + self.input_variant)
        input_diff = [abs(a-b) for a,b in zip(tensor_input, expected_input)]
        input_ok = tensor_input == expected_input
        q4_ok = input_ok if self.bits == 4 else None
        if self.bits == 4:
            save_gray(base / f'{self.v}_{tag}_mcu_4bit_{w}x{h}.png', w, h, tensor_input)
            bilder.append(f'mcu_4bit_{w}x{h}')
        check = {
            'mcu_equals_pillow': mcu == pillow,
            'differing_pixels': sum(d > 0 for d in diff),
            'max_abs_difference': max(diff),
            'pillow_version': PILLOW_VERSION,
            'q4_equals_training_formula': q4_ok,
            'input_equals_training_formula': input_ok,
            'input_differing_pixels': sum(d > 0 for d in input_diff),
            'input_max_abs_difference': max(input_diff),
            'input_source': 'actual_model_tensor_pre_invoke',
            'input_variant': self.input_variant,
            'arena_location': self.arena_location,
            'sum96_mcu': int(result['sum96']),
            'sum96_matches_image': int(result['sum96']) == sum(mcu),
            'frame_mean_gray': sum(raw) / len(raw),
            'board': result,
            'transfer_seconds': round(time.monotonic() - t0, 1),
        }
        check['images'] = [f'images/{self.v}_{tag}_{n}.png' for n in bilder]
        check['dataset_comparison'] = self.compare_dataset(mcu, w, h, tag)
        check['pc_reference_scene_image'] = self.m['scene'].get('pc_reference', {}).get(self.v)
        self.result['check' if tag == 'start' else 'check_end'] = check
        if tag == 'start':
            self.write_scene_comparison(raw, fw, fh)
        print(f"CHECK_RESULT tag={tag} mcu_equals_pillow={check['mcu_equals_pillow']} differing_pixels={check['differing_pixels']} "
              f"input_equals_reference={input_ok} input_differing_pixels={check['input_differing_pixels']} "
              f"decisions={result['d0']},{result['d1']},{result['d2']} expected="
              f"{','.join(map(str, self.m['scene']['expected_decisions']))}", flush=True)
        if not check['mcu_equals_pillow']:
            self.fail(f'{tag}_mcu_preprocessing_differs_from_pillow')
        if not input_ok:
            self.fail(f'{tag}_model_input_differs_from_training_formula')
        if not check['sum96_matches_image']:
            self.fail(f'{tag}_sum96_mismatch')
        return check['mcu_equals_pillow'] and input_ok and check['sum96_matches_image']

    def compare_dataset(self, mcu, w, h, tag):
        """Live-Aufloesung gegen die entsprechende Datensatz-Referenzszene."""
        ref = Path(self.m['sources']['dataset_root']) / (
            self.m['scene']['reference_8bit_96x96'] if w == 96 else self.m['scene']['reference_camera_gray'])
        if not ref.is_file():
            return {'reference_file': str(ref), 'reference_found': False}
        with Image.open(ref) as im:
            gray = im.convert('L')
            if w == 128:
                side = min(gray.size)
                left = (gray.width - side)//2
                top = (gray.height - side)//2
                gray = gray.crop((left, top, left+side, top+side)).resize((w,h), Image.Resampling.LANCZOS)
            data = gray.tobytes()
        if len(data) != w * h:
            return {'reference_file': str(ref), 'reference_found': True, 'size_mismatch': True}
        diff = [abs(a - b) for a, b in zip(mcu, data)]
        side = Image.new('L', (w * 6 + 8, h * 3), 255)
        side.paste(Image.frombytes('L', (w, h), data).resize((w * 3, h * 3), Image.Resampling.NEAREST), (0, 0))
        side.paste(Image.frombytes('L', (w, h), mcu).resize((w * 3, h * 3), Image.Resampling.NEAREST), (w * 3 + 8, 0))
        side.save(self.outdir / 'images' / f'{self.v}_{tag}_dataset_vs_live_{w}x{h}.png')
        return {'reference_file': str(ref), 'reference_found': True,
                'mean_abs_difference': sum(diff) / len(diff), 'max_abs_difference': max(diff),
                'mean_gray_dataset': sum(data) / len(data), 'mean_gray_live': sum(mcu) / len(mcu),
                'image': f'images/{self.v}_{tag}_dataset_vs_live_{w}x{h}.png'}

    def write_scene_comparison(self, raw, fw, fh):
        """Nebeneinander: Kamerabild der Szene im Datensatz und aktuelles Kamerabild."""
        ref = Path(self.m['sources']['dataset_root']) / self.m['scene']['reference_camera_gray']
        live = Image.frombytes('L', (fw, fh), raw).resize((fw // 4, fh // 4), Image.Resampling.BOX)
        if ref.is_file():
            with Image.open(ref) as im:
                left = im.convert('L').resize((fw // 4, fh // 4), Image.Resampling.BOX)
        else:
            left = Image.new('L', live.size, 0)
        canvas = Image.new('L', (live.width * 2 + 8, live.height), 255)
        canvas.paste(left, (0, 0))
        canvas.paste(live, (live.width + 8, 0))
        canvas.save(self.outdir / 'images' / f'{self.v}_scene_reference_vs_live.png')
        self.result['scene_comparison'] = {'reference_file': str(ref), 'reference_found': ref.is_file(),
                                           'image': f'images/{self.v}_scene_reference_vs_live.png'}

    def diagnose_idle_timeout(self, esp, events, elapsed):
        """Probe only AFTER a failed run; never transmit during timed cycles."""
        try:
            esp.send('STATUS')
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                line = esp.readline(min(1.0, deadline - time.monotonic()))
                if not line or 'RUN_STATUS,' not in line:
                    continue
                status = kv(line[line.index('RUN_STATUS,'):])
                self.result['post_timeout_status'] = status
                events.writerow((round(elapsed, 3), 'POST_TIMEOUT_STATUS', line[:300]))
                if status.get('state') == 'USB_ABORT':
                    self.fail('usb_tx_' + status.get('usb_error', 'UNKNOWN').lower()
                              + '_at_' + status.get('failed_at', 'UNKNOWN').lower())
                return
            events.writerow((round(elapsed, 3), 'POST_TIMEOUT_STATUS', 'NO_RESPONSE'))
        except (DeviceError, serial.SerialException, OSError) as exc:
            events.writerow((round(elapsed, 3), 'POST_TIMEOUT_PROBE_ERROR',
                             f'{type(exc).__name__}: {exc}'[:300]))

    def stability(self, esp):
        dur = int(self.a.duration)
        reg_s = int(self.cfg['register_check_seconds'])
        snap_s = int(self.cfg['snapshot_seconds'])
        esp.send(f'START {dur} {reg_s} {snap_s}')
        line = esp.wait_for('START_', 30)
        if not line or not line.startswith('START_OK'):
            raise DeviceError(f'START nicht bestaetigt: {line}')
        payload = check_crc(line)
        self.result['start'] = kv(payload) if payload else {'crc_error': line}
        self.result['host']['stability_started_utc'] = utc_now()
        print(f'STABILITY_START variant={self.v} duration_s={dur}', flush=True)
        counts = {'cycles': 0, 'cycle_index_gaps': 0, 'camera_errors': 0, 'crc_errors': 0, 'q4_field_errors': 0,
                  'register_checks': 0, 'register_drift': 0, 'heap_integrity_failures': 0,
                  'reboot_or_panic_lines': 0, 'diagnostic_lines': 0, 'snapshots': 0,
                  'decisions_all_expected': 0, 'decisions_positive': [0, 0, 0]}
        expected = self.m['scene']['expected_decisions']
        done = None
        fatal = None
        t_start = time.monotonic()
        hard_deadline = t_start + dur + 600
        last_cycle_rx = t_start
        last_progress = t_start
        next_cycle = 0
        cyc_path = self.outdir / f'{self.v}_cycles.csv'
        reg_path = self.outdir / f'{self.v}_registers.csv'
        evt_path = self.outdir / f'{self.v}_events.csv'
        with cyc_path.open('w', newline='', encoding='utf-8') as fc, \
                reg_path.open('w', newline='', encoding='utf-8') as fr, \
                evt_path.open('w', newline='', encoding='utf-8') as fe:
            wc = csv.writer(fc)
            wr = csv.writer(fr)
            we = csv.writer(fe)
            wc.writerow(('host_s',) + CYCLE_FIELDS)
            wr.writerow(('host_s',) + REGISTER_FIELDS)
            we.writerow(('host_s', 'type', 'detail'))
            while True:
                now = time.monotonic()
                if now > hard_deadline:
                    self.fail('no_done_before_deadline')
                    break
                if now - last_cycle_rx > int(self.cfg['cycle_idle_timeout_seconds']):
                    self.fail('no_cycle_within_idle_timeout')
                    we.writerow((round(now - t_start, 3), 'IDLE_TIMEOUT', f'{now - last_cycle_rx:.0f}s'))
                    self.diagnose_idle_timeout(esp, we, now - t_start)
                    break
                if now - last_progress > 60:
                    print(f"STABILITY_PROGRESS t={now - t_start:.0f}s cycles={counts['cycles']} "
                          f"camera_errors={counts['camera_errors']} crc_errors={counts['crc_errors']}", flush=True)
                    last_progress = now
                line = esp.readline(1.0)
                if line is None:
                    continue
                host_s = round(time.monotonic() - t_start, 3)
                if any(marker in line for marker in REBOOT_MARKERS):
                    counts['reboot_or_panic_lines'] += 1
                    we.writerow((host_s, 'REBOOT_OR_PANIC', line[:300]))
                    continue
                header = esp.frame_header(line)
                if header:
                    kind, cid, w, h, data = esp.read_frame(header, 60)
                    save_gray(self.outdir / 'images' / 'snapshots' / f'{self.v}_{kind}_{cid}.png', w, h, data)
                    counts['snapshots'] += 1
                    we.writerow((host_s, 'SNAPSHOT', f'{kind}/{cid}'))
                    continue
                if ',crc32=' in line:
                    payload = check_crc(line)
                    if payload is None:
                        counts['crc_errors'] += 1
                        we.writerow((host_s, 'CRC_ERROR', line[:300]))
                        continue
                    name = payload.split(',', 1)[0]
                    if name == 'CYC':
                        fields = payload.split(',')[1:]
                        if len(fields) != len(CYCLE_FIELDS):
                            counts['crc_errors'] += 1
                            we.writerow((host_s, 'CYC_FIELD_COUNT', payload[:300]))
                            continue
                        q4 = fields[CYCLE_FIELDS.index('q4_us')]
                        if q4 != 'NA':
                            # Bei 4 Bit ist die Quantisierung direkt Teil von input_us;
                            # ein separater Zeitwert waere ein alter/falscher Firmwarepfad.
                            counts['q4_field_errors'] += 1
                            we.writerow((host_s, 'CYC_UNEXPECTED_PACK_PASS', payload[:300]))
                            continue
                        cycle = int(fields[0])
                        if cycle != next_cycle:
                            counts['cycle_index_gaps'] += 1
                            we.writerow((host_s, 'CYCLE_GAP', f'expected={next_cycle} got={cycle}'))
                        next_cycle = cycle + 1
                        counts['cycles'] += 1
                        d = [int(fields[i]) for i in DECISION_INDEX]
                        counts['decisions_all_expected'] += int(d == expected)
                        for i in range(3):
                            counts['decisions_positive'][i] += d[i]
                        wc.writerow([host_s] + fields)
                        last_cycle_rx = time.monotonic()
                        if counts['cycles'] % 50 == 0:
                            fc.flush()
                    elif name == 'CAM_ERR':
                        counts['camera_errors'] += 1
                        we.writerow((host_s, 'CAM_ERR', payload))
                        last_cycle_rx = time.monotonic()
                    elif name == 'REG':
                        r = kv(payload)
                        counts['register_checks'] += 1
                        counts['register_drift'] += int(r.get('locked_ok') != '1')
                        counts['heap_integrity_failures'] += int(r.get('heap_integrity') != '1')
                        wr.writerow([host_s] + [r.get(k, '') for k in REGISTER_FIELDS])
                        fr.flush()
                    elif name == 'DONE':
                        done = kv(payload)
                        we.writerow((host_s, 'DONE', payload))
                        break
                    elif name == 'FATAL':
                        fatal = kv(payload)
                        we.writerow((host_s, 'FATAL', payload))
                        self.fail('firmware_fatal_' + fatal.get('reason', 'unknown').lower())
                        break
                    else:
                        we.writerow((host_s, 'OTHER_CRC_LINE', payload[:300]))
                    continue
                counts['diagnostic_lines'] += 1
                if counts['diagnostic_lines'] <= 500:
                    we.writerow((host_s, 'DIAGNOSTIC', line[:300]))
        self.result['host']['stability_finished_utc'] = utc_now()
        self.result['counts'] = counts
        self.result['done'] = done
        self.result['fatal'] = fatal
        self.result['files'] = {'cycles': cyc_path.name, 'registers': reg_path.name, 'events': evt_path.name,
                                'serial_log': f'{self.v}_serial.log.gz', 'images': 'images/'}
        if done is None and fatal is None and not self.result['fail_reasons']:
            self.fail('no_done')
        if done:
            if int(done.get('elapsed_us', 0)) < dur * 1_000_000:
                self.fail('elapsed_shorter_than_duration')
            if int(done.get('cycles', -1)) != counts['cycles']:
                self.fail('cycle_count_board_host_differs')
            if done.get('heap_integrity_end') != '1':
                self.fail('heap_integrity_end')
        for key, reason in (('cycle_index_gaps', 'cycle_index_gaps'), ('camera_errors', 'camera_errors'),
                            ('crc_errors', 'crc_errors'), ('q4_field_errors', 'q4_step_in_wrong_chain'),
                            ('register_drift', 'camera_register_drift'),
                            ('heap_integrity_failures', 'heap_integrity'),
                            ('reboot_or_panic_lines', 'reboot_or_panic')):
            if counts[key]:
                self.fail(reason)
        if counts['cycles'] == 0:
            self.fail('no_cycles')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--esp-port', required=True)
    ap.add_argument('--rig-port', required=True)
    ap.add_argument('--work-root', required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--duration', type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    if a.variant not in cfg['allowed_variants']:
        raise SystemExit('Variante nicht zulaessig: ' + a.variant)
    if a.duration is None:
        a.duration = int(cfg['duration_seconds'])
    wr = work_root(a.work_root)
    manifest = json.loads((wr / 'assets' / 'manifest.json').read_text(encoding='utf-8'))
    sub = 'scene_checks' if a.check_only else 'camera_stability_runs'
    outdir = wr / 'results' / sub / a.run_id
    if (outdir / f'{a.variant}.json').exists():
        raise SystemExit(f'Ergebnis existiert bereits: {outdir / (a.variant + ".json")}. Neue RUN_ID verwenden.')
    outdir.mkdir(parents=True, exist_ok=True)
    run = Run(a, cfg, manifest, outdir)
    rig = None
    esp = None
    with gzip.open(outdir / f'{a.variant}_serial.log.gz', 'wt', encoding='utf-8') as raw_log:
        try:
            esp = EspLink(a.esp_port, int(cfg['serial_baud']), raw_log)
            run.connect_esp(esp)
            run.read_info(esp)
            rig = RigController(a.rig_port, int(cfg['serial_baud']))
            run.prepare_scene(rig)
            check_ok = run.check_frame(esp, 'start')
            if not a.check_only:
                if not check_ok:
                    raise DeviceError('Pruefbild stimmt nicht mit Pillow ueberein, Dauertest nicht gestartet')
                run.stability(esp)
                if run.result.get('done'):
                    run.check_frame(esp, 'end')
                run.result['rig']['status_after'] = rig.status()
                if run.result['rig']['status_after'] != run.result['rig']['status_before']:
                    run.fail('rig_status_changed_during_run')
            if not run.result['fail_reasons']:
                run.result['passed'] = True
        except KeyboardInterrupt:
            run.fail('aborted_by_user')
        except (DeviceError, serial.SerialException, OSError) as exc:
            run.fail(f'{type(exc).__name__}: {exc}')
        finally:
            if rig is not None:
                try:
                    run.result.setdefault('rig', {})['leds_off_reply'] = rig.leds_off()
                    run.result['rig']['home_reply'] = rig.angle(0.0)
                except Exception as exc:
                    run.result.setdefault('rig', {})['leds_off_reply'] = f'FEHLER: {exc}'
                rig.close()
            if esp is not None:
                esp.close()
            run.result['host']['finished_utc'] = utc_now()
            dump_json(run.result, outdir / f'{a.variant}.json')
    c = run.result.get('counts', {})
    print(f"CAMERA_STABILITY_DONE variant={a.variant} mode={run.result['mode']} passed={run.result['passed']} "
          f"cycles={c.get('cycles', 0)} camera_errors={c.get('camera_errors', 0)} "
          f"decisions_all_expected={c.get('decisions_all_expected', 0)} file={outdir / (a.variant + '.json')}",
          flush=True)
    if not run.result['passed']:
        print('Gruende: ' + ', '.join(run.result['fail_reasons']), file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()