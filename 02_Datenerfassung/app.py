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
#   02_Datenerfassung/app.py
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
import os
import queue
import shutil
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from serial.tools import list_ports
from controllers import CameraController, ControllerError, RigController
from protocol import CaptureGroup, CaptureProtocol, CaptureRow, DatasetSession, state_order, unique_in_order
from imaging import build_variants

APP_DIR = Path(__file__).resolve().parent
BUNDLED_PLAN = APP_DIR / "config" / "capture_plan.csv"
BUNDLED_XLSX = APP_DIR / "config" / "Aufnahmeplan_2400_LED_explizit_Verifikation24.xlsx"
THESIS_TITLE = "Bachelorarbeit · Datensatzaufnahme · 8/4-Bit · ESP32-S3"
TURN_SETTLE_S = 0.60
LIGHT_SETTLE_S = 1.00
POST_CAPTURE_LIGHT_S = 0.00

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Bachelorarbeit · Datensatzaufnahme")
        self.geometry("1600x1100")
        self.minsize(1120, 750)
        self.capture_protocol = CaptureProtocol.load_csv(BUNDLED_PLAN)
        self.session: DatasetSession | None = None
        self.rig = None
        self.camera = None
        self.worker_active = False
        self.preview_enabled = False
        self.ui_queue: queue.Queue = queue.Queue()
        self.thumb_refs: dict[int, ImageTk.PhotoImage] = {}
        self._timeline_refresh_pending = False
        self._thumbnail_cache = {}  
        self.selected_group: CaptureGroup | None = None
        self.selected_row: CaptureRow | None = None
        self.saved_variant_var = tk.StringVar(value="8 Bit · 96×96")
        self.live_view_var = tk.StringVar(value="8")
        self.latest_preview_gray = None
        self.latest_preview_size = None
        self.preview_seconds = 0.0
        self.preview_backlog = False
        self.last_camera_warning = ""
        self.preview_information = tk.StringVar(value="Live-Vorschau 400×300 · Sensor und Aufnahme 1600×1200 (UXGA)")
        self.rig_port_var = tk.StringVar()
        self.camera_port_var = tk.StringVar()
        self.dataset_var = tk.StringVar(value="Kein Datensatz gewählt")
        self.connection_var = tk.StringVar(value="Nicht verbunden")
        self.progress_var = tk.StringVar(value="0 / 2400")
        self.instruction_var = tk.StringVar(value="Datensatzordner wählen und Controller verbinden.")
        self.status_var = tk.StringVar(value="Bereit")
        self.config_var = tk.StringVar(value="Konfiguration: kein Datensatz")
        self.test_angle_var = tk.DoubleVar(value=0.0)
        self.test_pwm_var = tk.IntVar(value=50)
        self.test_led_vars = [tk.BooleanVar(value=False) for _ in range(4)]
        self.manual_aec=tk.IntVar(value=204)
        self.manual_gain=tk.IntVar(value=0)
        self.manual_brightness=tk.IntVar(value=0)
        self.manual_contrast=tk.IntVar(value=0)
        self.preview_generation=0
        self.live_photo=None
        self.live_resize_after = None
        self._style()
        self._build_ui()
        self._scan_ports()
        self.after(100, self._poll_ui_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _style(self):
        s = ttk.Style(self)
        try: s.theme_use("clam")
        except tk.TclError: pass
        bg="#F3F4F6"; surface="#FFFFFF"; text="#111827"; muted="#6B7280"; accent="#2563EB"
        self.configure(bg=bg)
        s.configure(".", font=("Helvetica Neue", 10), background=bg, foreground=text)
        s.configure("TFrame", background=bg)
        s.configure("Surface.TFrame", background=surface)
        s.configure("TLabel", background=bg, foreground=text)
        s.configure("Surface.TLabel", background=surface, foreground=text)
        s.configure("Title.TLabel", font=("Helvetica Neue", 18, "bold"), background=bg, foreground=text)
        s.configure("Muted.TLabel", background=bg, foreground=muted)
        s.configure("Section.TLabel", font=("Helvetica Neue", 11, "bold"), background=surface, foreground=text)
        s.configure("Primary.TButton", font=("Helvetica Neue", 10, "bold"), padding=(12,8), background=accent, foreground="white")
        s.map("Primary.TButton", background=[("active", "#1D4ED8")], foreground=[("!disabled", "white")])
        s.configure("Treeview", rowheight=59, font=("Helvetica Neue", 9), background="white", fieldbackground="white")
        s.configure("Treeview.Heading", font=("Helvetica Neue", 9, "bold"))
        s.map("Treeview", background=[("selected", "#DBEAFE")], foreground=[("selected", "#111827")])

    def _build_ui(self):
        root = ttk.Frame(self, padding=14); root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1); root.rowconfigure(3, weight=1)
        header=ttk.Frame(root); header.grid(row=0,column=0,sticky="ew",pady=(0,10)); header.columnconfigure(0,weight=1)
        ttk.Label(header,text=THESIS_TITLE,style="Title.TLabel").grid(row=0,column=0,sticky="w")
        ttk.Label(header,textvariable=self.status_var,style="Muted.TLabel").grid(row=0,column=1,sticky="e")
        bar=ttk.Frame(root); bar.grid(row=1,column=0,sticky="ew",pady=(0,10))
        for c in range(10): bar.columnconfigure(c, weight=0)
        bar.columnconfigure(9,weight=1)
        ttk.Label(bar,text="UNO R4").grid(row=0,column=0,padx=(0,5))
        self.rig_combo=ttk.Combobox(bar,textvariable=self.rig_port_var,width=26,state="readonly"); self.rig_combo.grid(row=0,column=1,padx=(0,10))
        ttk.Label(bar,text="ESP32-S3").grid(row=0,column=2,padx=(0,5))
        self.camera_combo=ttk.Combobox(bar,textvariable=self.camera_port_var,width=26,state="readonly"); self.camera_combo.grid(row=0,column=3,padx=(0,10))
        ttk.Button(bar,text="Scannen",command=self._scan_ports).grid(row=0,column=4,padx=3)
        ttk.Button(bar,text="Verbinden",style="Primary.TButton",command=self._connect).grid(row=0,column=5,padx=3)
        ttk.Button(bar,text="Trennen",command=self._disconnect).grid(row=0,column=6,padx=3)
        ttk.Label(bar,textvariable=self.connection_var,style="Muted.TLabel").grid(row=0,column=7,padx=(8,14))
        ttk.Button(bar,text="Datensatzordner wählen",command=self._choose_dataset).grid(row=0,column=8,padx=3)
        ttk.Label(bar,textvariable=self.dataset_var,style="Muted.TLabel").grid(row=0,column=9,sticky="ew",padx=(8,0))
        configbar=ttk.Frame(root); configbar.grid(row=2,column=0,sticky="ew",pady=(0,8))
        ttk.Label(configbar,textvariable=self.config_var,style="Muted.TLabel").pack(side="left")
        self.lock_configuration_button=ttk.Button(configbar,text="Parameter einfrieren + Datensatz sperren",command=self._lock_dataset_configuration)
        self.lock_configuration_button.pack(side="left",padx=(12,4))
        ttk.Button(configbar,text="Gespeicherte Kamera wiederherstellen",command=self._restore_camera_configuration).pack(side="left",padx=4)
        ttk.Button(configbar,text="Konfiguration prüfen",command=self._check_dataset_configuration).pack(side="left",padx=4)
        self.nb=ttk.Notebook(root); self.nb.grid(row=3,column=0,sticky="nsew")
        self.capture_tab=ttk.Frame(self.nb,padding=8); self.test_tab=ttk.Frame(self.nb,padding=12)
        self.nb.add(self.capture_tab,text="Aufnahme"); self.nb.add(self.test_tab,text="Apparatur testen")
        self._build_capture_tab(); self._build_test_tab()

    def _build_capture_tab(self):
        tab=self.capture_tab
        tab.columnconfigure(0,weight=1)
        tab.rowconfigure(0,weight=1)
        self.capture_split=ttk.Panedwindow(tab,orient="vertical")
        self.capture_split.grid(row=0,column=0,sticky="nsew")
        top=ttk.Panedwindow(self.capture_split,orient="horizontal")
        live=ttk.Frame(top,style="Surface.TFrame",padding=10); info=ttk.Frame(top,style="Surface.TFrame",padding=12)
        top.add(live,weight=6); top.add(info,weight=4)
        ttk.Label(live,text="Live-Bild",style="Section.TLabel").pack(anchor="w")
        viewbar=ttk.Frame(live,style="Surface.TFrame")
        viewbar.pack(fill="x",pady=(6,3))
        ttk.Radiobutton(viewbar,text="8 Bit · 96×96",value="8",
                        variable=self.live_view_var,command=self._live_mode_changed).pack(side="left",padx=(0,12))
        ttk.Radiobutton(viewbar,text="Sensor-Graubild · Vorschau",value="gray",
                        variable=self.live_view_var,command=self._live_mode_changed).pack(side="left")
        ttk.Label(live,text="Sensor 1600×1200 (UXGA) · ausschließlich die Live-Vorschau wird verkleinert",
                  style="Surface.TLabel").pack(anchor="w",pady=(0,5))
        self.live_canvas=tk.Canvas(live,bg="#101820",highlightthickness=0,bd=0,width=600,height=235)
        self.live_canvas.pack(fill="both",expand=True,pady=(2,5))
        self.live_canvas.bind("<Configure>",self._live_canvas_resize)
        self.live_canvas.create_text(320,220,text="Kamera noch nicht verbunden",fill="white",tags="frame")
        ttk.Label(live,textvariable=self.preview_information,style="Surface.TLabel",wraplength=660).pack(anchor="w")
        ttk.Label(info,text="Aktuelle Aufnahmegruppe",style="Section.TLabel").pack(anchor="w")
        self.instruction=tk.Text(info,height=12,wrap="word",bd=0,highlightthickness=0,font=("Helvetica Neue",10),background="white")
        self.instruction.pack(fill="both",expand=True,pady=(8,8)); self.instruction.configure(state="disabled")
        buttons=ttk.Frame(info,style="Surface.TFrame"); buttons.pack(fill="x")
        buttons.columnconfigure(0,weight=1)
        buttons.columnconfigure(1,weight=1)
        ttk.Button(buttons,text="Weiter",style="Primary.TButton",command=self._next_gap).grid(row=0,column=0,sticky="ew",padx=(0,4),pady=3)
        ttk.Button(buttons,text="Gruppe vorbereiten",command=self._prepare_group).grid(row=0,column=1,sticky="ew",padx=(4,0),pady=3)
        ttk.Button(buttons,text="Gruppe aufnehmen",command=self._record_group).grid(row=1,column=0,sticky="ew",padx=(0,4),pady=3)
        ttk.Button(buttons,text="Bild aufnehmen",command=self._record_selected_image).grid(row=1,column=1,sticky="ew",padx=(4,0),pady=3)
        timeline=ttk.Frame(self.capture_split,style="Surface.TFrame",padding=8)
        timeline.columnconfigure(0,weight=1)
        timeline.rowconfigure(1,weight=1)
        self.capture_split.add(top,weight=4)
        self.capture_split.add(timeline,weight=6)
        self.after(350,self._set_initial_capture_divider)
        head=ttk.Frame(timeline,style="Surface.TFrame"); head.grid(row=0,column=0,sticky="ew",pady=(0,6)); head.columnconfigure(2,weight=1)
        ttk.Label(head,text="Aufnahmeplan · alle 2400 Bilder",style="Section.TLabel").grid(row=0,column=0,sticky="w")
        ttk.Label(head,textvariable=self.progress_var,style="Surface.TLabel").grid(row=0,column=1,padx=12)
        variants=ttk.Frame(head,style="Surface.TFrame")
        variants.grid(row=0,column=2,sticky="e",padx=12)
        ttk.Label(variants,text="Gespeicherte Bilder anzeigen:",style="Surface.TLabel").pack(side="left",padx=(0,6))
        self.saved_variant_combo=ttk.Combobox(
            variants,textvariable=self.saved_variant_var,state="readonly",width=26,
            values=("8 Bit · 96×96", "4 Bit · ohne Dithering", "4 Bit · Floyd–Steinberg",
                    "Grauwert-Master · 1200×1200", "Sensor-Y · 1600×1200"))
        self.saved_variant_combo.set("8 Bit · 96×96")
        self.saved_variant_combo.pack(side="left")
        self.saved_variant_combo.bind("<<ComboboxSelected>>",self._on_saved_variant_changed)
        ttk.Button(head,text="Timeline aktualisieren",command=self._refresh_tree).grid(row=0,column=3)
        cols=("status","split","setup","turn","light")
        self.tree=ttk.Treeview(timeline,columns=cols,show="tree headings",selectmode="browse")
        self.tree.heading("#0",text="Zustand / Winkel / Bauteil / Gruppe / Bild")
        self.tree.heading("status",text="Status"); self.tree.heading("split",text="Split")
        self.tree.heading("setup",text="Platzierung"); self.tree.heading("turn",text="Drehteller")
        self.tree.heading("light",text="Beleuchtung")
        self.tree.column("#0",width=440,stretch=True); self.tree.column("status",width=90,anchor="center")
        self.tree.column("split",width=90,anchor="center"); self.tree.column("setup",width=300,stretch=True)
        self.tree.column("turn",width=110,anchor="center"); self.tree.column("light",width=260,stretch=True)
        y=ttk.Scrollbar(timeline,orient="vertical",command=self.tree.yview); x=ttk.Scrollbar(timeline,orient="horizontal",command=self.tree.xview)
        self.tree.configure(yscrollcommand=y.set,xscrollcommand=x.set)
        self.tree.grid(row=1,column=0,sticky="nsew"); y.grid(row=1,column=1,sticky="ns"); x.grid(row=2,column=0,sticky="ew")
        self.tree.bind("<<TreeviewSelect>>",self._tree_select)
        self.tree.bind("<Double-1>",self._menu_show_image)
        self.tree.bind("<Button-3>",self._tree_menu_event); self.tree.bind("<Button-2>",self._tree_menu_event)
        self.tree.tag_configure("done",foreground="#15803D"); self.tree.tag_configure("open",foreground="#6B7280"); self.tree.tag_configure("group_done",foreground="#15803D")
        self.menu=tk.Menu(self,tearoff=False)
        self.menu.add_command(label="Bild anzeigen",command=self._menu_show_image)
        self.menu.add_command(label="Bild verwerfen · aus Datensatz entfernen",command=self._menu_reject_image)
        self.menu.add_command(label="Bild endgültig löschen",command=self._menu_delete_image)
        self.menu.add_separator()
        self.menu.add_command(label="Gruppe komplett verwerfen",command=self._menu_reject_group)
        self.menu.add_command(label="Gruppe komplett neu aufnehmen",command=self._menu_rerecord_group)
        self._refresh_tree()

    def _set_initial_capture_divider(self):
        """Prefer a spacious timeline; divider can be dragged freely afterwards."""
        try:
            self.update_idletasks()
            height=self.capture_split.winfo_height()
            if height > 240:
                self.capture_split.sashpos(0,int(height*0.43))
        except tk.TclError:
            pass

    def _build_test_tab(self):
        tab=self.test_tab; tab.columnconfigure(0,weight=1)
        rig=ttk.LabelFrame(tab,text="UNO R4 · Drehteller und LEDs",padding=12); rig.grid(row=0,column=0,sticky="ew",pady=(0,12))
        ttk.Label(rig,text="Drehtellerwinkel [°]").grid(row=0,column=0,sticky="w")
        ttk.Spinbox(rig,from_=0,to=360,increment=1,textvariable=self.test_angle_var,width=10).grid(row=0,column=1,padx=8)
        ttk.Button(rig,text="Winkel anfahren",command=self._test_angle).grid(row=0,column=2,padx=5)
        ttk.Label(rig,text="PWM [%]").grid(row=1,column=0,sticky="w",pady=(10,0))
        ttk.Scale(rig,from_=0,to=100,variable=self.test_pwm_var,orient="horizontal",length=260).grid(row=1,column=1,columnspan=2,sticky="w",pady=(10,0))
        leds=ttk.Frame(rig); leds.grid(row=2,column=0,columnspan=5,sticky="w",pady=(10,0))
        for i,v in enumerate(self.test_led_vars,1): ttk.Checkbutton(leds,text=f"LED {i}",variable=v).pack(side="left",padx=(0,10))
        ttk.Button(leds,text="LEDs einschalten",command=self._test_leds).pack(side="left",padx=8)
        ttk.Button(leds,text="Alle LEDs aus",command=self._test_off).pack(side="left",padx=8)
        cam=ttk.LabelFrame(tab,text="ESP32-S3 Kamera",padding=12); cam.grid(row=1,column=0,sticky="ew")
        self.auto_button=ttk.Button(cam,text="Auto-Belichtung EIN",command=lambda:self._camera_simple("auto_on"))
        self.auto_button.pack(side="left",padx=5)
        self.freeze_button=ttk.Button(cam,text="Aktuelle Auto-Werte einfrieren",command=lambda:self._camera_simple("freeze_now"))
        self.freeze_button.pack(side="left",padx=5)
        ttk.Button(cam,text="Status",command=lambda:self._camera_simple("status")).pack(side="left",padx=5)
        manual=ttk.LabelFrame(tab,text="Kameraparameter manuell setzen (vor Datensatz-Lock)",padding=10)
        manual.grid(row=2,column=0,sticky="ew",pady=(10,0))
        self.manual_spinboxes=[]
        parameters=[("Belichtung AEC",self.manual_aec,0,65535),("Gain",self.manual_gain,0,30),
                    ("Helligkeit",self.manual_brightness,-2,2),("Kontrast",self.manual_contrast,-2,2)]
        for i,(label,var,low,high) in enumerate(parameters):
            ttk.Label(manual,text=label).grid(row=i//3,column=2*(i%3),sticky="w",padx=(6,3),pady=4)
            spin=ttk.Spinbox(manual,from_=low,to=high,textvariable=var,width=7)
            spin.grid(row=i//3,column=2*(i%3)+1,padx=3,pady=4)
            self.manual_spinboxes.append(spin)
        self.manual_apply_button=ttk.Button(manual,text="Manuelle Kamerawerte übernehmen",command=self._apply_manual)
        self.manual_apply_button.grid(row=2,column=0,columnspan=6,pady=6,sticky="w")
        ttk.Label(tab,text="LED-Profile: L0 = LED 1+2+3+4 @ 25 %; L1 = alle @ 50 %; L2 = LED 1 @ 100 %; L3 = LED 1+3 @ 75 %; L4 = alle @ 100 %. Manueller Testregler 0–100 %; Datensatzaufnahmen verwenden ausschließlich die festgelegten Profile. Vor der Aufnahme Ausleuchtung kontrollieren.",wraplength=1050).grid(row=3,column=0,sticky="w",pady=12)

    def _scan_ports(self):
        ports=[p.device for p in list_ports.comports()]
        self.rig_combo["values"]=ports; self.camera_combo["values"]=ports
        if ports and not self.rig_port_var.get(): self.rig_port_var.set(ports[0])
        if len(ports)>1 and not self.camera_port_var.get(): self.camera_port_var.set(ports[1])

    def _connect(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Während einer Hardwareaktion keine Verbindung ändern.")
            return
        rp=self.rig_port_var.get(); cp=self.camera_port_var.get()
        if not rp or not cp: messagebox.showerror("Ports fehlen","Bitte UNO- und ESP32-Port auswählen."); return
        try:
            self._disconnect(); self.rig=RigController(rp); self.camera=CameraController(cp)
            self.rig.connect(); self.camera.connect(); self.rig.ping(); self.camera.ping()
            protocol=self.camera.check_protocol()
            status=self.camera.status()
            self.rig.all_off(); self.connection_var.set("Beide Controller verbunden")
            if "firmware=DATASET_Y8_UXGA" not in status:
                raise ControllerError("Kamera meldet eine andere Firmware. DATASET_Y8_UXGA auf den ESP32-S3-EYE flashen und den richtigen Port auswählen. STATUS="+status[-120:])
            self.status_var.set("Hardware bereit · Sensor 1600×1200 · 8-Bit-Y-Kanal")
            self._start_preview()
        except Exception as e:
            self._disconnect(); messagebox.showerror("Verbindung fehlgeschlagen",str(e))

    def _disconnect(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Verbindung erst nach Abschluss der Aufnahme trennen.")
            return
        self.preview_enabled=False
        self.preview_generation+=1
        self.preview_backlog=False
        for c in (self.rig,self.camera):
            if c:
                try: c.close()
                except Exception: pass
        self.rig=None; self.camera=None; self.connection_var.set("Nicht verbunden")
        self.latest_preview_gray=None
        self.latest_preview_size=None
        self.live_photo=None
        self.preview_seconds=0.0
        self._redraw_live()

    def _choose_dataset(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Datensatz während der Aufnahme nicht wechseln.")
            return
        path=filedialog.askdirectory(title="Datensatzordner wählen oder neuen leeren Ordner anlegen")
        if not path: return
        try:
            session, protocol, mode=DatasetSession.create_or_open(Path(path),BUNDLED_PLAN,BUNDLED_XLSX)
            self.session=session; self.capture_protocol=protocol; self.dataset_var.set(str(session.root))
            if mode == "created":
                self.status_var.set("Neuer Datensatz angelegt")
            else:
                self.status_var.set("Bestehender Datensatz geladen")
            self._update_config_status()
            self._refresh_tree(expand_existing=True); self._update_progress()
        except Exception as e: messagebox.showerror("Datensatzfehler",str(e))

    def _start_preview(self):
        if self.preview_enabled:return
        self.preview_enabled=True
        self.preview_generation+=1
        generation=self.preview_generation
        threading.Thread(target=self._preview_loop,args=(generation,),daemon=True).start()

    def _live_mode_changed(self):
        self._redraw_live()

    def _live_canvas_resize(self,event=None):
        if self.live_resize_after is not None:
            self.after_cancel(self.live_resize_after)
        self.live_resize_after=self.after(90,self._redraw_live)

    def _preview_loop(self,generation):
        while self.preview_enabled and generation==self.preview_generation:
            if self.camera and not self.worker_active and not self.preview_backlog:
                try:
                    t0=time.monotonic()
                    frame=self.camera.preview()  
                    elapsed=time.monotonic()-t0
                    if generation != self.preview_generation:return
                    self.preview_backlog=True
                    self.ui_queue.put(("preview",frame.gray,frame.width,frame.height,elapsed))
                except Exception as e:
                    self.ui_queue.put(("soft_status",f"Live-Vorschau / Übertragung: {e}"))
                    time.sleep(0.8)
            
            time.sleep(0.7)

    def _poll_ui_queue(self):
        try:
            while True:
                item=self.ui_queue.get_nowait(); kind=item[0]
                if kind=="preview":
                    try:
                        if not self.worker_active and self.preview_enabled:
                            self._display_live_gray(item[1],item[2],item[3],item[4])
                    finally:self.preview_backlog=False
                elif kind=="image":
                    pass
                elif kind=="status": self.status_var.set(item[1])
                elif kind=="soft_status":
                    if not self.worker_active:self.status_var.set(item[1])
                elif kind=="refresh": self._refresh_tree(); self._update_progress()
                elif kind=="saved_row":
                    row=item[1]
                    iid=f"image:{row.image_number}"
                    if self.tree.exists(iid):
                        thumb=self._thumbnail_for(row)
                        self.tree.item(iid,text=f"✓ Bild {row.image_number:04d} · {row.output_filename}",
                                       values=("OK",row.split,"",f"{row.turntable_id} · {row.turntable_angle_deg:g}°",
                                               f"{row.light_id} · {row.light_active_leds} · {row.light_pwm_percent}%"),
                                       tags=("done",),**({"image":thumb} if thumb else {}))
                    self._update_progress()
                elif kind=="config_status": self._update_config_status()
                elif kind=="select_group": self._select_group(item[1])
                elif kind=="advance_next": self.after(250, self._next_gap)
                elif kind=="error": messagebox.showerror("Fehler",item[1])
                elif kind=="info": messagebox.showinfo("Hinweis",item[1])
        except queue.Empty:pass
        self.after(100,self._poll_ui_queue)

    def _preview_image(self, gray):
        """A 400x300 display frame derived from the unchanged UXGA sensor mode."""
        if self.latest_preview_size != (400, 300) or len(gray) != 400 * 300:
            raise ValueError("Live-Vorschau muss 400x300 Y-Pixel enthalten")
        sensor_preview = Image.frombytes('L', (400, 300), gray)
        if self.live_view_var.get() == 'gray':
            return sensor_preview, sensor_preview.size
        square = sensor_preview.crop((50, 0, 350, 300))
        return square.resize((96, 96), Image.Resampling.LANCZOS), sensor_preview.size

    def _redraw_live(self):
        self.live_resize_after=None
        canvas=self.live_canvas
        cw=max(1,canvas.winfo_width());ch=max(1,canvas.winfo_height())
        canvas.delete("frame")
        if self.latest_preview_gray is None:
            caption=("Live-Bild pausiert – Datenerfassung läuft" if self.worker_active
                     else "Live-Bild wird vorbereitet" if self.camera and self.camera.connected
                     else "Kamera noch nicht verbunden")
            canvas.create_text(cw//2,ch//2,text=caption,fill="white",tags="frame")
            return
        try:
            im,size=self._preview_image(self.latest_preview_gray)
            target_w=max(1,cw-20);target_h=max(1,ch-20)
            ratio=min(target_w/im.width,target_h/im.height)
            new_size=(max(1,int(im.width*ratio)),max(1,int(im.height*ratio)))
            resample=(Image.Resampling.NEAREST if self.live_view_var.get()=="8"
                      else Image.Resampling.BILINEAR)
            view=im.convert("RGB").resize(new_size,resample)
            self.live_photo=ImageTk.PhotoImage(view)
            canvas.create_image(cw//2,ch//2,image=self.live_photo,anchor="center",tags="frame")
            mode="Vorschau auf 96×96" if self.live_view_var.get()=="8" else "Sensor-Y-Vorschau 400×300"
            t=f" · Übertragung {self.preview_seconds:.1f} s" if self.preview_seconds else ""
            self.preview_information.set(f"Live {size[0]}×{size[1]} → {mode}{t} · Aufnahmebilder 1600×1200 (UXGA)")
        except Exception as e:self.status_var.set(f"Live-Bild konnte nicht dargestellt werden: {e}")

    def _display_live_gray(self,gray,width=None,height=None,elapsed=None):
        self.latest_preview_gray=gray
        self.latest_preview_size=(width,height)
        if elapsed is not None:self.preview_seconds=elapsed
        self._redraw_live()
        if width is not None and (width,height)!=(400,300):
            notice=(f"Vorschau liefert {width}×{height} statt 400×300. "
                    "Bitte Kamera-Firmware DATASET_Y8_UXGA und Port prüfen.")
            if notice!=self.last_camera_warning:
                self.status_var.set(notice);self.last_camera_warning=notice

    SAVED_VARIANTS = {
        "8 Bit · 96×96": "8",
        "4 Bit · ohne Dithering": "4",
        "4 Bit · Floyd–Steinberg": "dither",
        "Grauwert-Master · 1200×1200": "master",
        "Sensor-Y · 1600×1200": "gray",
    }

    def _selected_variant(self):
        return self.SAVED_VARIANTS.get(self.saved_variant_combo.get(),"8")

    def _variant_file(self,row):
        if not self.session:return None
        v=self._selected_variant()
        if v in ("8","4"):
            return self.session.image_path(row,int(v))
        return self.session.variant_path(row,v)

    def _open_saved_image(self,row):
        """Open a single selected image on demand, not permanently below timeline."""
        path=self._variant_file(row)
        if not path or not path.exists():
            messagebox.showinfo("Kein Bild", "Für diese Aufnahme ist die gewählte Variante noch nicht vorhanden.")
            return
        with Image.open(path) as im:
            source=im.convert("RGB").copy()
        win=tk.Toplevel(self)
        win.title(f"Bild {row.image_number:04d} · {self.saved_variant_var.get()}")
        win.geometry("850x730")
        ttk.Label(win,text=f"{path.name} · {source.width}×{source.height}").pack(anchor="w",padx=10,pady=7)
        viewer=tk.Canvas(win,bg="#101820",highlightthickness=0)
        viewer.pack(fill="both",expand=True,padx=8,pady=8)
        photo_ref=[]
        def redraw(event=None):
            w=max(1,viewer.winfo_width()-18);h=max(1,viewer.winfo_height()-18)
            factor=min(w/source.width,h/source.height)
            out=source.resize((max(1,int(source.width*factor)),max(1,int(source.height*factor))),
                              Image.Resampling.NEAREST if source.width==96 else Image.Resampling.LANCZOS)
            photo=ImageTk.PhotoImage(out)
            photo_ref[:]=[photo]
            viewer.delete("all")
            viewer.create_image(viewer.winfo_width()//2,viewer.winfo_height()//2,anchor="center",image=photo)
        viewer.bind("<Configure>",redraw)
        win.after(70,redraw)

    def _on_saved_variant_changed(self,event=None):
        if self.worker_active:
            self._timeline_refresh_pending = True
            return
        self._refresh_tree()

    def _show_live(self):
        self._redraw_live()

    def _refresh_tree(self, expand_existing=False):
        if self.worker_active:
            self._timeline_refresh_pending = True
            return
        if not hasattr(self,"tree"): return
        def all_iids(parent=""):
            out=[]
            for iid in self.tree.get_children(parent):
                out.append(iid); out.extend(all_iids(iid))
            return out
        open_ids={iid for iid in all_iids() if self.tree.item(iid,"open")}
        selected_before=self.tree.selection()[0] if self.tree.selection() else None
        self.tree.delete(*self.tree.get_children()); self.thumb_refs.clear()
        
        for sid,sname in state_order(self.capture_protocol):
            srows=[r for r in self.capture_protocol.rows if r.state_id==sid]
            done=sum(1 for r in srows if self.session and self.session.exists(r))
            s_iid=f"state:{sid}"; self.tree.insert("","end",iid=s_iid,text=f"{sname} ({sid}) · {done}/{len(srows)}",values=("✓" if done==len(srows) else "", "","","",""),tags=("done",) if done==len(srows) else ())
            angles=unique_in_order(r.camera_id for r in srows)
            for aid in angles:
                arows=[r for r in srows if r.camera_id==aid]; adone=sum(1 for r in arows if self.session and self.session.exists(r))
                a_iid=f"angle:{sid}:{aid}"; self.tree.insert(s_iid,"end",iid=a_iid,text=f"{aid} · Kamera {arows[0].camera_angle:g}° · {adone}/{len(arows)}",values=("✓" if adone==len(arows) else "", "","","",""))
                parts=unique_in_order(r.part_id for r in arows)
                for pid in parts:
                    prows=[r for r in arows if r.part_id==pid]; pdone=sum(1 for r in prows if self.session and self.session.exists(r))
                    p_iid=f"part:{sid}:{aid}:{pid}"; self.tree.insert(a_iid,"end",iid=p_iid,text=f"{pid} · {prows[0].part_description} · {pdone}/{len(prows)}",values=("✓" if pdone==len(prows) else "", "","","",""))
                    gids=unique_in_order(r.group_id for r in prows)
                    for gid in gids:
                        group=self.capture_protocol.groups[gid]; gdone=self.session.group_count(group) if self.session else 0
                        g_iid=f"group:{gid}"; complete=gdone==5
                        gkwargs={"values":("FERTIG" if complete else f"{gdone}/5",group.first.split,group.first.placement_description,"",""),"tags":("group_done",) if complete else ("open",)}
                        montage=self._group_thumbnail(group) if gdone else None
                        if montage: gkwargs["image"]=montage
                        self.tree.insert(p_iid,"end",iid=g_iid,text=f"{'✓ ' if complete else ''}{gid} · {group.first.placement_id} · {gdone}/5",**gkwargs)
                        for row in group.rows:
                            exists=bool(self.session and self.session.exists(row)); image_iid=f"image:{row.image_number}"
                            label=f"{'✓' if exists else '○'} Bild {row.image_number:04d} · {row.output_filename}"
                            vals=("OK" if exists else "OFFEN",row.split,"",f"{row.turntable_id} · {row.turntable_angle_deg:g}°",f"{row.light_id} · {row.light_active_leds} · {row.light_pwm_percent}%")
                            kwargs={"values":vals,"tags":("done",) if exists else ("open",)}
                            if exists:
                                thumb=self._thumbnail_for(row)
                                if thumb: kwargs["image"]=thumb
                            self.tree.insert(g_iid,"end",iid=image_iid,text=label,**kwargs)
                            if expand_existing and exists:
                                self.tree.item(s_iid,open=True); self.tree.item(a_iid,open=True); self.tree.item(p_iid,open=True); self.tree.item(g_iid,open=True)
        for iid in open_ids:
            if self.tree.exists(iid): self.tree.item(iid,open=True)
        if selected_before and self.tree.exists(selected_before):
            self.tree.selection_set(selected_before); self.tree.see(selected_before)
        self._update_progress()

    def _thumbnail_image(self,path,size):
        if not path or not path.exists():return None
        key=(str(path),path.stat().st_mtime_ns,*size)
        cached=self._thumbnail_cache.get(key)
        if cached is not None:return cached
        with Image.open(path) as im:
            thumb=im.convert("RGB")
            thumb.thumbnail(size,Image.Resampling.LANCZOS)
        if len(self._thumbnail_cache)>10000:self._thumbnail_cache.clear()
        self._thumbnail_cache[key]=thumb
        return thumb

    def _group_thumbnail(self,group):
        if not self.session:return None
        try:
            thumbs=[]
            for row in group.rows:
                thumb=self._thumbnail_image(self._variant_file(row),(40,48))
                if thumb is not None:thumbs.append(thumb)
            if not thumbs:return None
            canvas=Image.new("RGB",(40*5,48),(245,245,245))
            for i,im in enumerate(thumbs[:5]):canvas.paste(im,(i*40,0))
            ph=ImageTk.PhotoImage(canvas);self.thumb_refs[-group.first.image_number]=ph;return ph
        except Exception:return None

    def _thumbnail_for(self,row):
        if not self.session:return None
        try:
            thumb=self._thumbnail_image(self._variant_file(row),(74,52))
            if thumb is None:return None
            ph=ImageTk.PhotoImage(thumb);self.thumb_refs[row.image_number]=ph;return ph
        except Exception:return None

    def _update_progress(self):
        n=self.session.completed_images() if self.session else 0; self.progress_var.set(f"{n} / 2400 · {n/24:.1f}%")

    def _tree_select(self,event=None):
        sel=self.tree.selection();
        if not sel: return
        iid=sel[0]; self.selected_row=None; self.selected_group=None
        if iid.startswith("image:"):
            num=int(iid.split(":",1)[1]); row=self.capture_protocol.by_image_number[num]; self.selected_row=row; self.selected_group=self.capture_protocol.groups[row.group_id]
            self._set_instruction(self._row_instruction(row))
        elif iid.startswith("group:"):
            gid=iid.split(":",1)[1]; self.selected_group=self.capture_protocol.groups[gid]; self._set_instruction(self._group_instruction(self.selected_group))

    def _select_group(self,group):
        iid=f"group:{group.group_id}"; self.tree.selection_set(iid); self.tree.see(iid); self.selected_group=group; self.selected_row=None; self._set_instruction(self._group_instruction(group));

    def _group_instruction(self,g):
        r=g.first; done=self.session.group_count(g) if self.session else 0
        lines=[
            f"AUFNAHMEGRUPPE {g.group_id} · {done}/5 Bilder vorhanden",
            "",
            "MANUELL EINSTELLEN",
            f"1. Kamera: {r.camera_id} = {r.camera_angle:g}°.",
            f"2. Bauteil: {r.part_id} = {r.part_description}.",
            f"3. Platzierung: {r.placement_id} = {r.placement_description}",
            "4. Mit 'Gruppe vorbereiten' fährt der Drehteller auf 0° und alle LEDs gehen aus.",
            "5. Danach Objekt(e) platzieren und während der automatischen 5er-Serie NICHT mehr von Hand verändern.",
            "",
            "AUTOMATISCHE 5er-SERIE",
        ]
        for i,row in enumerate(g.rows,1):
            st="✓ vorhanden" if self.session and self.session.exists(row) else "○ offen"
            lines.append(f"{i}/5 · {row.turntable_id} = {row.turntable_angle_deg:g}° · {row.light_id}: {row.light_active_leds} @ {row.light_pwm_percent}% · {st}")
        lines += ["","Ablauf: LEDs AUS → Winkel anfahren → 0,60 s beruhigen → Licht EIN → 1,00 s stabilisieren → Sensoraufnahme → nach FRAME_BEGIN LEDs AUS; große Grauframe-Übertragung läuft ggf. länger weiter."]
        return "\n".join(lines)

    def _row_instruction(self,r):
        return "\n".join([
            f"EINZELBILD {r.image_number:04d} · {r.output_filename}","",
            f"Zustand: {r.state_name} ({r.state_id})",
            f"Kamera: {r.camera_id} = {r.camera_angle:g}°",
            f"Bauteil: {r.part_id} = {r.part_description}",
            f"Platzierung: {r.placement_id} = {r.placement_description}",
            f"Drehteller: {r.turntable_id} = {r.turntable_angle_deg:g}°",
            f"Beleuchtung: {r.light_id} = {r.light_active_leds} @ {r.light_pwm_percent}%",
            f"Split: {r.split}", f"ESP32-Benchmark (24 aus Validation): {'ja' if r.verification else 'nein'}",
        ])

    def _set_instruction(self,text):
        self.instruction.configure(state="normal"); self.instruction.delete("1.0","end"); self.instruction.insert("1.0",text); self.instruction.configure(state="disabled")

    def _require_ready(self,need_dataset=True,require_locked=False):
        if need_dataset and not self.session: messagebox.showwarning("Datensatz fehlt","Bitte zuerst einen Datensatzordner wählen."); return False
        if not self.rig or not self.camera: messagebox.showwarning("Hardware fehlt","Bitte beide Controller verbinden."); return False
        if require_locked and self.session and not self.session.configuration_locked:
            messagebox.showwarning("Konfiguration nicht eingefroren","Vor der ersten echten Aufnahme 'Parameter einfrieren + Datensatz sperren' ausführen.")
            return False
        if self.worker_active: messagebox.showinfo("Beschäftigt","Eine Hardwareaktion läuft bereits."); return False
        return True

    def _next_gap(self):
        if not self.session: messagebox.showwarning("Datensatz fehlt","Bitte Datensatzordner wählen."); return
        g=self.session.first_incomplete_group()
        if not g: messagebox.showinfo("Fertig","Alle 2400 Bilder sind vorhanden."); return
        self._select_group(g); self._prepare_group()

    def _prepare_group(self):
        if not self.selected_group: messagebox.showwarning("Gruppe fehlt","Bitte eine Aufnahmegruppe auswählen."); return
        if not self._require_ready(): return
        g=self.selected_group
        self.worker_active=True
        def work():
            try:
                self.ui_queue.put(("status",f"{g.group_id}: Drehteller fährt auf 0°")); self.rig.all_off(); self.rig.angle(0.0); self.rig.all_off()
                self.ui_queue.put(("info",f"{g.group_id} ist vorbereitet.\n\nJetzt Kamera {g.first.camera_angle:g}°, {g.first.part_description} und Platzierung {g.first.placement_id} einstellen. Danach 'Offene Bilder der Gruppe aufnehmen'."))
            except Exception as e:self.ui_queue.put(("error",str(e)))
            finally:self.worker_active=False
        threading.Thread(target=work,daemon=True).start()

    def _record_group(self):
        if not self.selected_group: messagebox.showwarning("Gruppe fehlt","Bitte Gruppe auswählen."); return
        if not self._require_ready(require_locked=True): return
        rows=self.session.missing_rows(self.selected_group)
        if not rows: messagebox.showinfo("Gruppe fertig","Alle fünf Bilder sind bereits vorhanden. Für Neuaufnahme Rechtsklick → Gruppe komplett neu aufnehmen."); return
        if not messagebox.askokcancel("Aufnahme starten",f"{self.selected_group.group_id}: {len(rows)} offene Bild(er) aufnehmen?\n\nBauteil und Platzierung müssen jetzt korrekt eingestellt sein."): return
        self._capture_rows(rows, auto_advance=True)

    def _record_selected_image(self):
        if not self.selected_row: messagebox.showwarning("Bild fehlt","Bitte ein einzelnes Bild auswählen."); return
        if not self._require_ready(require_locked=True): return
        if self.session.exists(self.selected_row):
            if not messagebox.askyesno("Bild vorhanden","Bild ist vorhanden. Erst verwerfen und neu aufnehmen?"): return
            self.session.reject_image(self.selected_row,"single_rerecord")
        self._capture_rows([self.selected_row], auto_advance=False)

    def _capture_rows(self,rows,auto_advance=False):
        if self.worker_active:
            messagebox.showwarning("Kamera beschäftigt","Bitte aktuellen Vorgang zuerst abschließen.")
            return
        self.worker_active=True
        self._timeline_refresh_pending = False
        self.preview_enabled=False
        self.preview_generation+=1
        self.preview_backlog=False
        self.latest_preview_gray=None
        self.live_photo=None
        self.live_canvas.delete("frame")
        self.live_canvas.create_text(max(1,self.live_canvas.winfo_width())//2,
                                     max(1,self.live_canvas.winfo_height())//2,
                                     text="Live-Bild pausiert – Datenerfassung läuft",
                                     fill="white",tags="frame")
        self.preview_information.set("Live-Vorschau pausiert · Kamera exklusiv für Datenerfassung")
        def work():
            try:
                with self.camera.lock:
                    self._capture_batch_locked(rows,auto_advance)
            except Exception as e:
                try:self.rig.all_off()
                except Exception:pass
                self.ui_queue.put(("error",str(e)))
            finally:
                self.worker_active=False
                if getattr(self, "_timeline_refresh_pending", False):
                    self.ui_queue.put(("refresh",))
                    self._timeline_refresh_pending = False
                if self.camera and self.camera.connected:
                    self._start_preview()
        threading.Thread(target=work,daemon=True).start()

    def _capture_batch_locked(self,rows,auto_advance=False):
            try:
                for i,row in enumerate(rows,1):
                    self.ui_queue.put(("status",f"{row.group_id}: Bild {row.image_number:04d} ({i}/{len(rows)})"))
                    self.rig.all_off()
                    self.rig.angle(row.turntable_angle_deg)
                    time.sleep(TURN_SETTLE_S)
                    self.camera.prepare_capture()
                    camera_before_light = self.camera.status()
                    self.session.verify_camera_configuration(camera_before_light)
                    self.rig.leds(row.led_channels,row.light_pwm_percent)
                    time.sleep(LIGHT_SETTLE_S)
                    light_off_done=threading.Event()
                    light_off_errors=[]
                    def release_leds_after_exposure():
                        try:self.rig.all_off()
                        except Exception as exc: light_off_errors.append(exc)
                        finally:light_off_done.set()
                    def frame_header_received():
                        
                        self.ui_queue.put(("status",f"{row.group_id} · Bild {row.image_number:04d}: Grauframe wird übertragen …"))
                        threading.Thread(target=release_leds_after_exposure,daemon=True).start()
                    try:
                        camera_status=self.camera.status()
                        rig_status_before=self.rig.status()
                        self.session.verify_hardware_configuration(camera_status,rig_status_before)
                        self.session.verify_acquisition_configuration(self._acquisition_config())
                        self.session.verify_capture_state(row,rig_status_before)
                        start_gray=time.monotonic()
                        def transfer_progress(received,total):
                            self.ui_queue.put(("status",f"Bild {row.image_number:04d}: "
                                                       f"Grauframe-Übertragung {100*received/total:.0f} % "
                                                       f"({received/1024:.0f}/{total/1024:.0f} KiB Base64)"))
                        
                        for capture_attempt in range(2):
                            try:
                                frame=self.camera.capture(row.capture_id,on_frame_start=frame_header_received,
                                                          on_progress=transfer_progress)
                                break
                            except ControllerError as exc:
                                transient = (str(exc).startswith("ERR CAPTURE_SETTLE_FRAME") or
                                             str(exc).startswith("ERR CAPTURE_FRAME_FAILED"))
                                if not transient or capture_attempt == 1:
                                    raise
                                self.session.log("CAPTURE_RETRY",row,str(exc))
                                self.ui_queue.put(("status",f"Bild {row.image_number:04d}: "
                                                             f"Kameraframe fehlgeschlagen; ein Wiederholungsversuch"))
                                
                                check_cam=self.camera.status()
                                check_rig=self.rig.status()
                                self.session.verify_hardware_configuration(check_cam,check_rig)
                                self.session.verify_capture_state(row,check_rig)
                                if check_cam != camera_status:
                                    raise RuntimeError("Kameraparameter vor Wiederholungsversuch verändert")
                                time.sleep(0.5)
                        transfer_seconds=time.monotonic()-start_gray
                        self.ui_queue.put(("status",f"Bild {row.image_number:04d}: "
                                                f"8-Bit-Y · 1600×1200 · {len(frame.gray)/1024:.0f} KiB in "
                                                f"{transfer_seconds:.1f} s empfangen · Speicherung …"))
                        if (frame.width,frame.height)!=(1600,1200):
                            raise RuntimeError(f"Kamera sendet {frame.width}×{frame.height} statt 1600×1200. Aufnahme nicht gespeichert! Firmware/Framesize prüfen.")
                        camera_after_capture = self.camera.status()
                        self.session.verify_camera_configuration(camera_after_capture)
                        if camera_after_capture != camera_status:
                            raise RuntimeError("Kamerastatus während der Aufnahme verändert; Bild wird nicht gespeichert.")
                    finally:
                        if not light_off_done.wait(timeout=5.0):
                            try:self.rig.all_off()
                            except Exception as exc: light_off_errors.append(exc)
                        if light_off_errors:
                            raise RuntimeError(f"LED-Abschaltung fehlgeschlagen: {light_off_errors[0]}")
                    self.session.write_image(row,frame.gray,camera_status,rig_status_before,self._acquisition_config())
                    self.ui_queue.put(("saved_row",row))
                    time.sleep(0.15)
                try:self.rig.all_off()
                except Exception:pass
                self.ui_queue.put(("status",f"Aufnahme abgeschlossen: {len(rows)} Bild(er)")); self.ui_queue.put(("refresh",))
                if auto_advance:
                    self.ui_queue.put(("advance_next",))
            except Exception as e:
                try:self.rig.all_off()
                except Exception:pass
                try:
                    self.session.log("CAPTURE_ERROR",row,f"{type(e).__name__}: {e}")
                except Exception:
                    pass
                self.ui_queue.put(("error",f"Aufnahme Bild {row.image_number:04d} "
                                           f"({row.group_id}) abgebrochen: {e}\n\n"
                                           f"Fehler ist in capture_log.csv protokolliert. "
                                           f"Nicht gespeicherte Bilder bleiben offen."))
            finally:
                try:self.rig.all_off()
                except Exception:pass

    def _tree_menu_event(self,event):
        iid=self.tree.identify_row(event.y)
        if iid:self.tree.selection_set(iid); self._tree_select(); self.menu.tk_popup(event.x_root,event.y_root)

    def _menu_show_image(self,event=None):
        if event is not None:
            iid=self.tree.identify_row(event.y)
            if not iid.startswith("image:"):return
            number=int(iid.split(":",1)[1])
            self.selected_row=self.capture_protocol.by_image_number[number]
        if self.selected_row and self.session and self.session.exists(self.selected_row):
            self._open_saved_image(self.selected_row)

    def _menu_reject_image(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Während der Aufnahme keine Datensatzdateien ändern.")
            return
        if not self.selected_row or not self.session:return
        if messagebox.askyesno("Bild verwerfen",f"{self.selected_row.output_filename} aus {self.selected_row.split} entfernen und nach rejected verschieben?"):
            self.session.reject_image(self.selected_row); self._refresh_tree()

    def _menu_delete_image(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Während der Aufnahme keine Datensatzdateien ändern.")
            return
        if not self.selected_row or not self.session:return
        if messagebox.askyesno("Endgültig löschen","Bild wirklich dauerhaft löschen? Diese Aktion kann nicht rückgängig gemacht werden."):
            self.session.delete_image(self.selected_row); self._refresh_tree()

    def _menu_reject_group(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Während der Aufnahme keine Datensatzdateien ändern.")
            return
        if not self.selected_group or not self.session:return
        if messagebox.askyesno("Gruppe verwerfen",f"Alle vorhandenen Bilder von {self.selected_group.group_id} nach rejected verschieben?"):
            self.session.reject_group(self.selected_group); self._refresh_tree()

    def _menu_rerecord_group(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Während der Aufnahme keine Datensatzdateien ändern.")
            return
        if not self.selected_group or not self.session:return
        g=self.selected_group
        if not messagebox.askyesno("Gruppe neu aufnehmen",f"Alle vorhandenen Bilder von {g.group_id} verwerfen und danach die komplette 5er-Gruppe neu aufnehmen?"):return
        self.session.reject_group(g,"group_rerecord"); self._refresh_tree(); self._prepare_group()

    def _test_angle(self):
        if not self.rig: messagebox.showwarning("UNO fehlt","UNO verbinden."); return
        self._run_rig_control(lambda:self.rig.angle(float(self.test_angle_var.get())))
    def _test_leds(self):
        if not self.rig: messagebox.showwarning("UNO fehlt","UNO verbinden."); return
        ch=[i+1 for i,v in enumerate(self.test_led_vars) if v.get()]; pwm=max(0,min(100,int(round(self.test_pwm_var.get()))))
        self._run_rig_control(lambda:self.rig.leds(ch,pwm))
    def _test_off(self):
        if self.rig: self._run_rig_control(self.rig.all_off)

    def _run_rig_control(self, fn):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Drehteller und Beleuchtung sind während der Aufnahme gesperrt.")
            return
        self.worker_active = True
        def work():
            try: self.ui_queue.put(("status", str(fn())))
            except Exception as exc: self.ui_queue.put(("error", str(exc)))
            finally: self.worker_active = False
        threading.Thread(target=work, daemon=True).start()
    def _apply_manual(self):
        if self.worker_active:
            messagebox.showwarning("Kamera beschäftigt","Manuelle Parameter während der Aufnahme nicht ändern."); return
        if not self.camera:
            messagebox.showwarning("Kamera fehlt","ESP32 verbinden.");return
        if self.session and self.session.configuration_locked:
            messagebox.showwarning("Konfiguration gesperrt","Manuelle Änderung nach dem Einfrieren nicht zulässig.");return
        try:
            values=[v.get() for v in (self.manual_aec,self.manual_gain,self.manual_brightness,
                                       self.manual_contrast)]
        except tk.TclError:
            messagebox.showerror("Kameraparameter","Bitte gültige Ganzzahlen eingeben.");return
        self._run_camera_control(lambda:self.camera.set_manual(*values), modifies_camera=True)

    def _camera_simple(self,name):
        if self.worker_active:
            messagebox.showwarning("Kamera beschäftigt","Kamera während der Aufnahme nicht verändern."); return
        if not self.camera: messagebox.showwarning("Kamera fehlt","ESP32 verbinden."); return
        if name in {"auto_on","freeze_auto","freeze_now"} and self.session and self.session.configuration_locked:
            messagebox.showwarning("Datensatz gesperrt","Kamera-Automatik bzw. neue Freeze-Werte dürfen nach Beginn dieses Datensatzes nicht mehr verändert werden.")
            return
        if name in {"status", "freeze_now", "freeze_auto"}:
            def show_register_status():
                from protocol import parse_status_line
                reply = getattr(self.camera, name)()
                raw = reply if name == "status" else self.camera.status()
                values = parse_status_line(raw)
                summary = (f"Belichtung (Hardware): {values.get('aec_value', '?')} · "
                           f"Gain-Register: {values.get('reg_gain', '?')} · "
                           f"RGB-Gains: {values.get('reg_wb_r', '?')}/"
                           f"{values.get('reg_wb_g', '?')}/"
                           f"{values.get('reg_wb_b', '?')} · "
                           f"AEC/AGC/AWB: {values.get('aec', '?')}/"
                           f"{values.get('agc', '?')}/{values.get('awb', '?')} · "
                           f"Hardware-Lock: {values.get('reg_manual_ok', '?')}")
                self.ui_queue.put(("status", summary))
                self.ui_queue.put(("info", f"{summary}\n\nVollständiger Sensorstatus:\n{raw}"))
                return None
            self._run_camera_control(show_register_status, modifies_camera=name != "status")
        else:
            self._run_camera_control(getattr(self.camera,name), modifies_camera=name != "status")

    def _run_camera_control(self,fn,modifies_camera=False):
        
        if modifies_camera and self.session and self.session.configuration_locked:
            messagebox.showwarning("Konfiguration gesperrt",
                "Kameraparameter sind für diesen Datensatz endgültig festgeschrieben.")
            return
        self.worker_active=True
        def work():
            try:
                with self.camera.lock:
                    if modifies_camera and self.session and self.session.configuration_locked:
                        raise RuntimeError("Kameraparameter für diesen Datensatz gesperrt")
                    result = fn()
                    if result is not None:
                        self.ui_queue.put(("status",str(result)))
            except Exception as e:self.ui_queue.put(("error",str(e)))
            finally:self.worker_active=False
        threading.Thread(target=work,daemon=True).start()

    def _acquisition_config(self):
        return {
            "turn_settle_s": TURN_SETTLE_S,
            "light_settle_s": LIGHT_SETTLE_S,
            "post_capture_light_s": POST_CAPTURE_LIGHT_S,
        }

    def _update_config_status(self):
        if not self.session:
            self.config_var.set("Konfiguration: kein Datensatz")
        elif self.session.configuration_locked:
            self.config_var.set("Konfiguration: 🔒 eingefroren · wird vor jedem Bild geprüft")
        else:
            self.config_var.set("Konfiguration: OFFEN · vor Hauptaufnahme einfrieren")
        frozen = bool(self.session and self.session.configuration_locked)
        state = "disabled" if frozen else "normal"
        for widget in (self.lock_configuration_button, self.auto_button,
                       self.freeze_button, self.manual_apply_button, *self.manual_spinboxes):
            widget.configure(state=state)

    def _lock_dataset_configuration(self):
        if self.worker_active:
            messagebox.showwarning("Kamera beschäftigt","Bitte laufenden Vorgang abwarten."); return
        if not self.session:
            messagebox.showwarning("Datensatz fehlt","Bitte zuerst einen Datensatzordner wählen."); return
        if not self._require_ready(require_locked=False): return
        if self.session.configuration_locked:
            messagebox.showinfo("Bereits gesperrt","Die Konfiguration ist bereits festgeschrieben und darf unabhängig von der Anzahl aufgenommener Bilder nicht mehr überschrieben werden.")
            return
        if not messagebox.askokcancel("Parameter einfrieren","Die Kamera wird jetzt auf dem AKTUELLEN Bild/der aktuellen Beleuchtung eingeregelt und anschließend eingefroren. Danach bleiben diese Parameter für den gesamten Datensatz fest. Fortfahren?"):
            return
        self.worker_active=True
        def work():
            try:
                with self.camera.lock:
                    self.camera.check_protocol()
                    self.camera.prepare_capture()
                    pre=self.camera.status()
                    from protocol import parse_status_line
                    rig=self.rig.status()
                    if any(parse_status_line(pre).get(k)!="0" for k in ("aec","agc","awb")):
                        if parse_status_line(rig).get("leds","off")=="off":
                            raise RuntimeError(
                                "Automatische Belichtung/Verstärkung ist noch aktiv, aber LEDs sind AUS. "
                                "Zuerst ein repräsentatives Lichtprofil einschalten und unter "
                                "dieser Beleuchtung Auto-Werte einfrieren oder manuelle Werte setzen. "
                                "Anschließend Datensatzkonfiguration erneut sperren.")
                        self.camera.freeze_now()
                    cam=self.camera.status(); rig=self.rig.status()
                    if parse_status_line(cam).get("reg_manual_ok") != "1":
                        raise RuntimeError("Der Kamerasensor bestätigt die manuellen Belichtungswerte nicht. Konfiguration wird nicht gesperrt.")
                    fp=self.session.lock_configuration(cam,rig,self._acquisition_config())
                self.ui_queue.put(("status",f"Konfiguration eingefroren · {fp[:12]}"))
                self.ui_queue.put(("config_status",))
                self.ui_queue.put(("info", f"Konfiguration gespeichert in:\n{self.session.config_path}\n\nKamera: {cam}\n\nApparatur: {rig}"))
            except Exception as e: self.ui_queue.put(("error",str(e)))
            finally: self.worker_active=False
        threading.Thread(target=work,daemon=True).start()

    def _restore_camera_configuration(self):
        if self.worker_active:
            messagebox.showwarning("Kamera beschäftigt","Bitte laufenden Vorgang abwarten."); return
        if not self.session:
            messagebox.showwarning("Datensatz fehlt","Bitte zuerst den begonnenen Datensatzordner wählen."); return
        if not self.camera:
            messagebox.showwarning("Kamera fehlt","ESP32 verbinden."); return
        if not self.session.configuration_locked:
            messagebox.showwarning("Keine gespeicherten Werte","Der Datensatz wurde noch nicht gesperrt; es gibt keine eingefrorene Kamerakonfiguration zum Wiederherstellen."); return
        self.worker_active=True
        def work():
            try:
                with self.camera.lock:
                    frozen=self.session.frozen_camera_status()
                    reply=self.camera.restore_camera(frozen)
                    cam=self.camera.status()
                    self.session.verify_camera_configuration(cam)
                self.ui_queue.put(("status","Gespeicherte Kamerakonfiguration wiederhergestellt · geprüft"))
                self.ui_queue.put(("info",f"Die Kamera wurde exakt auf die beim Datensatz-Lock gespeicherten manuellen Werte zurückgesetzt.\n\n{reply}\n\n{cam}\n\nDu kannst den begonnenen Datensatz jetzt fortsetzen."))
            except Exception as e: self.ui_queue.put(("error",str(e)))
            finally: self.worker_active=False
        threading.Thread(target=work,daemon=True).start()

    def _check_dataset_configuration(self):
        if self.worker_active:
            messagebox.showwarning("Kamera beschäftigt","Bitte laufenden Vorgang abwarten."); return
        if not self.session or not self.rig or not self.camera:
            messagebox.showwarning("Fehlt","Datensatz und beide Controller müssen verbunden sein."); return
        self.worker_active=True
        def work():
            try:
                with self.camera.lock:
                    self.camera.prepare_capture()
                    cam=self.camera.status(); rig=self.rig.status()
                    self.session.verify_hardware_configuration(cam,rig)
                self.ui_queue.put(("status","Konfiguration geprüft · unverändert"))
                self.ui_queue.put(("info","Kamera- und Apparaturparameter stimmen mit der eingefrorenen Datensatzkonfiguration überein."))
            except Exception as e: self.ui_queue.put(("error",str(e)))
            finally: self.worker_active=False
        threading.Thread(target=work,daemon=True).start()

    def _on_close(self):
        if self.worker_active:
            messagebox.showwarning("Aufnahme läuft", "Bitte die aktuelle Aufnahme abschließen lassen; das Schließen könnte die Beleuchtung vorzeitig ausschalten.")
            return
        self.preview_enabled=False
        self.preview_generation+=1
        try:
            if self.rig:self.rig.all_off()
        except Exception:pass
        self._disconnect(); self.destroy()

def main():
    App().mainloop()

if __name__=="__main__": main()