"""
Aplikasi GUI: segmentasi pembuluh darah retina (FIVES) dan klasifikasi Normal vs Retinopati Diabetik (DR).
UAS Pengolahan Citra Digital - Orlando Sugian (2410817210017)

Alur: pilih citra fundus -> preprocessing -> segmentasi (Output 1) -> fitur D, W, Nb, T -> prediksi (Output 2).

Berkas yang harus ada di folder yang sama:
  fives_pipeline.py         kode pipeline (dari notebook 01b)
  model_terbaik.joblib      model dari notebook 02 (berisi model, daftar fitur, parameter segmentasi)
Bila model_terbaik.joblib belum ada, aplikasi tetap bisa menampilkan segmentasi dan fitur (tanpa prediksi).
"""
import os
import io
import json
import queue
import base64
import threading
import importlib.metadata
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageDraw
import ttkbootstrap as tb
from ttkbootstrap.style import ThemeDefinition

import fives_pipeline as F
from cek_fundus import cek_fundus

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'model_terbaik.joblib')
PARAM_PATH = os.path.join(HERE, 'parameter_terbaik.json')
SETTINGS_PATH = os.path.join(HERE, 'gui_settings.json')

try:
    FRAMEWORK_NAME = f"ttkbootstrap {importlib.metadata.version('ttkbootstrap')}"
except Exception:
    FRAMEWORK_NAME = 'ttkbootstrap'

# bila tidak ada berkas parameter/model, pakai nilai bawaan (sistem v2 versi sederhana)
DEFAULT_PARAMS = dict(sigma_v=(2, 3), k_marker=0.7, edge_percentile=90, min_size=70, mask_mode='edge',
                      simple=True, size=1024, gt_interp='area')
FITUR_NAMA = {'D': 'D  kepadatan pembuluh', 'W': 'W  ketebalan (px)',
              'Nb': 'Nb  titik cabang', 'T': 'T  kelokan'}
LABEL = {0: 'Normal', 1: 'Retinopati Diabetik (DR)'}

FONT_FAMILY = 'Helvetica Neue'
DEFAULT_THEME = 'Dark'
LEGACY_THEME_KEYS = {'A': 'Dark', 'T1': 'Light', 'H2': 'Burgundy'}
THEMES = {
    'Dark': dict(
        label='Dark', tb_name='dark_theme', mode='dark',
        bg='#11161C', panel='#1A2128', border='#2A343E', fg='#E6EDF3',
        accent='#2DD4BF', accent_fg='#0B1014',
        muted_fg='#94A3B8', canvas_bg='#141A21', disabled_bg='#222B34', disabled_fg='#64748B',
        accent_hover='#26B8A6', panel_hover='#232C36',
    ),
    'Light': dict(
        label='Light', tb_name='light_theme', mode='light',
        bg='#E9EDF1', panel='#FFFFFF', border='#C9D1D9', fg='#1B2530',
        accent='#0F766E', accent_fg='#FFFFFF',
        muted_fg='#52606D', canvas_bg='#F1F5F9', disabled_bg='#DCE3EA', disabled_fg='#64748B',
        accent_hover='#0D665F', panel_hover='#F1F5F9',
    ),
    'Burgundy': dict(
        label='Burgundy', tb_name='burgundy_theme', mode='dark',
        bg='#190F14', panel='#231920', border='#3B2832', fg='#F3E8EC',
        accent='#F2A9BC', accent_fg='#2A0F18',
        muted_fg='#C4A9B4', canvas_bg='#1D1318', disabled_bg='#2E2029', disabled_fg='#8C6F7B',
        accent_hover='#DE93A7', panel_hover='#2F212A',
    ),
}
THEME_LABEL_TO_KEY = {v['label']: k for k, v in THEMES.items()}
CHIP_STYLES = {
    'dr': dict(bg='#FDE8E8', fg='#7F1D1D'),
    'normal': dict(bg='#DCFCE7', fg='#14532D'),
}
OVERLAY_LEGEND = [
    ('#00FF00', 'Hijau : benar (TP)'),
    ('#FF0000', 'Merah : salah deteksi (FP)'),
    ('#0000FF', 'Biru : terlewat (FN)'),
]
LEGEND_NOTE_NO_GT = 'Tanpa ground truth: pembuluh ditampilkan hijau pada citra asli.'
LEGEND_NOTE_WITH_GT = 'Overlay membandingkan hasil segmentasi dengan ground truth.'


# ------------------------------------------------------------------ pengaturan tema
def load_settings(settings_path=SETTINGS_PATH):
    """Memuat kode tema terakhir dari gui_settings.json dengan fallback aman."""
    try:
        with open(settings_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        key = data.get('theme', DEFAULT_THEME)
        key = LEGACY_THEME_KEYS.get(key, key)
        if key in THEMES:
            return key
    except Exception:
        pass
    return DEFAULT_THEME


def save_settings(theme_key, settings_path=SETTINGS_PATH):
    """Menyimpan pilihan tema ke gui_settings.json tanpa menggagalkan aplikasi."""
    try:
        with open(settings_path, 'w', encoding='utf-8') as f:
            json.dump({'theme': theme_key}, f, indent=2)
    except Exception:
        pass


# ------------------------------------------------------------------ logika (tanpa tampilan)
def load_bundle(model_path=MODEL_PATH, param_path=PARAM_PATH):
    """Mengembalikan dict(model, fitur, parameter_segmentasi, ada_model)."""
    if os.path.exists(model_path):
        import joblib
        b = joblib.load(model_path)
        p = {k: tuple(v) if isinstance(v, list) else v for k, v in b['parameter_segmentasi'].items()}
        return dict(model=b['model'], fitur=list(b['fitur']), parameter_segmentasi=p, ada_model=True)
    p = dict(DEFAULT_PARAMS)
    if os.path.exists(param_path):
        q = json.load(open(param_path))
        p = {k: tuple(v) if isinstance(v, list) else v for k, v in q.items()}
    return dict(model=None, fitur=['D', 'W', 'Nb', 'T'], parameter_segmentasi=p, ada_model=False)


def analyze(img_path, bundle, gt_path=None):
    """Satu citra -> semua keluaran yang ditampilkan. Berjalan di thread terpisah."""
    p = bundle['parameter_segmentasi']
    size = p.get('size', F.N)
    rgb, gt = F.load_pair(img_path, gt_path, size=size, gt_interp=p.get('gt_interp', 'area'))
    ok, alasan, metrik_fundus = cek_fundus(rgb)
    if not ok:
        return dict(ok=False, alasan=alasan, metrik_fundus=metrik_fundus, rgb=rgb, gt=gt,
                    enh=None, bin=None, fov=None, skel=None, feats=None, seconds=None,
                    pred=None, label=None, skor=None, skor_jenis=None, metrik=None, overlay=None)
    o = F.segment(rgb, p)
    B, fov = o['bin'], o['fov']
    feats, skel = F.features(B, fov)
    out = dict(ok=True, alasan=alasan, metrik_fundus=metrik_fundus,
               rgb=rgb, enh=o['enh'], bin=B, fov=fov, skel=skel, feats=feats, seconds=o['seconds'],
               gt=gt, pred=None, label=None, skor=None, skor_jenis=None, metrik=None, overlay=None)
    if bundle['ada_model']:
        x = np.array([[feats[k] for k in bundle['fitur']]], dtype=float)
        m = bundle['model']
        out['pred'] = int(m.predict(x)[0]); out['label'] = LABEL[out['pred']]
        try:
            out['skor'] = float(m.predict_proba(x)[0][out['pred']]); out['skor_jenis'] = 'proba'     # KNN
        except Exception:
            try:
                out['skor'] = float(m.decision_function(x)[0]); out['skor_jenis'] = 'margin'   # SVM: jarak ke batas keputusan
            except Exception:
                pass
    if gt is not None:
        out['metrik'] = F.metrics(B, gt, fov)
        out['overlay'] = np.dstack([B & ~gt, B & gt, ~B & gt]).astype(np.uint8) * 255   # merah FP, hijau TP, biru FN
    else:
        ov = rgb.copy(); ov[B] = (0, 255, 0)
        out['overlay'] = ov
    return out


def to_pil(arr, gray=False):
    a = np.asarray(arr)
    if a.dtype != np.uint8:                       # citra float 0..1 -> 0..255
        a = (np.clip(a.astype(float), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a)


def to_tk(pil):
    buf = io.BytesIO(); pil.convert('RGB').save(buf, format='PNG')
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode('ascii'))


def load_gt_pil(gt_path):
    g = np.asarray(Image.open(gt_path).convert('L'))
    return Image.fromarray(((g > 127).astype(np.uint8)) * 255)


# ------------------------------------------------------------------ tampilan
class App(tb.Window):
    PANEL = 270
    LEFT_W = 280

    def __init__(self, settings_path=SETTINGS_PATH):
        super().__init__()
        self.settings_path = settings_path
        self.title('Segmentasi Pembuluh Darah Retina dan Klasifikasi Normal vs DR')
        self.resizable(True, True)

        self.bundle = None
        self.img_path = None
        self.gt_path = None
        self.result = None
        self.q = queue.Queue()
        self._photos = []
        self._panel_has_img = set()
        self._running = False
        self._chip_state = 'neutral'  # 'neutral' | 'dr' | 'normal'

        self._register_custom_themes()
        self.theme_key = load_settings(self.settings_path)

        self._cards = []
        self._fg_labels = []
        self._muted_labels = []
        self._canvas_frames = []
        self._swatch_labels = []

        self._build_ui()
        self.fill_features(None)
        self.fill_metrics(None)
        self.apply_theme(self.theme_key, save=False)

        self._load_id = self.after(100, self.load_model)
        self._poll_id = self.after(150, self.poll)

    def destroy(self):
        for attr in ('_load_id', '_poll_id'):
            aid = getattr(self, attr, None)
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass
                setattr(self, attr, None)
        super().destroy()

    def _register_custom_themes(self):
        for t in THEMES.values():
            colors = dict(
                primary=t['accent'],
                secondary=t['border'],
                success='#14532D',
                info=t['accent'],
                warning='#D97706',
                danger='#7F1D1D',
                light=t['panel'],
                dark=t['bg'],
                bg=t['bg'],
                fg=t['fg'],
                selectbg=t['accent'],
                selectfg=t['accent_fg'],
                border=t['border'],
                inputfg=t['fg'],
                inputbg=t['panel'],
                active=t['panel_hover'],
            )
            self.style.register_theme(ThemeDefinition(name=t['tb_name'], mode=t['mode'], colors=colors))

    def _make_card(self, parent, title, padx=10, pady=8):
        card = tk.Frame(parent, highlightthickness=1, padx=padx, pady=pady)
        self._cards.append(card)
        lbl = tk.Label(card, text=title, font=(FONT_FAMILY, 9, 'bold'), anchor='w')
        lbl.pack(fill='x', pady=(0, 6))
        self._fg_labels.append(lbl)
        return card

    def _build_ui(self):
        self.main_area = tk.Frame(self)
        self.main_area.pack(fill='both', expand=True, padx=12, pady=(10, 6))
        self.main_area.columnconfigure(0, minsize=self.LEFT_W, weight=0)
        self.main_area.columnconfigure(1, weight=1)
        self.main_area.rowconfigure(0, weight=1)

        # --- Kolom Kiri (lebar ~280 px)
        self.left_col = tk.Frame(self.main_area, width=self.LEFT_W)
        self.left_col.grid(row=0, column=0, sticky='nsew', padx=(0, 12))

        # 1) KONTROL
        c_ctrl = self._make_card(self.left_col, 'KONTROL', pady=6)
        c_ctrl.pack(fill='x', pady=(0, 6))
        self.btn_pick = tb.Button(c_ctrl, text='1. Pilih citra fundus', command=self.pick_image, bootstyle='primary')
        self.btn_pick.pack(fill='x', pady=(0, 5))
        self.btn_gt = tb.Button(c_ctrl, text='Ground truth (opsional)', command=self.pick_gt,
                                bootstyle='secondary-outline', state='disabled')
        self.btn_gt.pack(fill='x', pady=(0, 5))
        btn_row = tk.Frame(c_ctrl)
        btn_row.pack(fill='x', pady=(0, 6))
        self._canvas_frames.append(btn_row)
        self.btn_run = tb.Button(btn_row, text='2. Proses', command=self.run,
                                 bootstyle='primary', state='disabled')
        self.btn_run.pack(side='left', fill='x', expand=True, padx=(0, 4))
        self.btn_save = tb.Button(btn_row, text='Simpan hasil', command=self.save,
                                  bootstyle='secondary-outline', state='disabled')
        self.btn_save.pack(side='left', fill='x', expand=True)
        self.lbl_file = tk.Label(c_ctrl, text='Belum ada citra dipilih', font=(FONT_FAMILY, 9),
                                 anchor='w', justify='left', wraplength=254)
        self.lbl_file.pack(fill='x')
        self._muted_labels.append(self.lbl_file)

        # 2) FITUR PEMBULUH
        c_feat = self._make_card(self.left_col, 'FITUR PEMBULUH', pady=6)
        c_feat.pack(fill='x', pady=(0, 6))
        self.tree = ttk.Treeview(c_feat, columns=('nilai',), height=4, show='tree headings')
        self.tree.heading('#0', text='Fitur', anchor='w')
        self.tree.heading('nilai', text='Nilai', anchor='e')
        self.tree.column('#0', width=176, stretch=True)
        self.tree.column('nilai', width=76, anchor='e', stretch=False)
        self.tree.pack(fill='x')

        # 3) HASIL KLASIFIKASI (Output 2)
        c_cls = self._make_card(self.left_col, 'HASIL KLASIFIKASI (Output 2)', pady=6)
        c_cls.pack(fill='x', pady=(0, 6))
        self.lbl_pred = tk.Label(c_cls, text='-', font=(FONT_FAMILY, 11, 'bold'),
                                 padx=10, pady=5, anchor='w')
        self.lbl_pred.pack(fill='x', pady=(0, 4))
        self.lbl_info = tk.Label(c_cls, text='', font=(FONT_FAMILY, 9),
                                 anchor='w', justify='left', wraplength=254)
        self.lbl_info.pack(fill='x')
        self._muted_labels.append(self.lbl_info)

        # 4) METRIK
        c_met = self._make_card(self.left_col, 'METRIK GROUND TRUTH', pady=6)
        c_met.pack(fill='x', pady=(0, 6))
        met_grid = tk.Frame(c_met)
        met_grid.pack(fill='x')
        self._canvas_frames.append(met_grid)
        met_grid.columnconfigure((0, 1), weight=1, uniform='mcol')
        self.metric_labels = {}
        for idx, k in enumerate(('Dice', 'Se', 'Sp', 'Acc')):
            cell = tk.Frame(met_grid)
            cell.grid(row=idx // 2, column=idx % 2, sticky='ew', padx=2, pady=2)
            self._canvas_frames.append(cell)
            lk = tk.Label(cell, text=f'{k}:', font=(FONT_FAMILY, 9, 'bold'), anchor='w')
            lk.pack(side='left')
            lv = tk.Label(cell, text='-', font=(FONT_FAMILY, 9), anchor='e')
            lv.pack(side='right', padx=(4, 6))
            self._muted_labels.append(lk)
            self._fg_labels.append(lv)
            self.metric_labels[k] = lv

        # 5) TEMA (paling bawah kolom kiri)
        c_theme = self._make_card(self.left_col, 'TEMA')
        c_theme.pack(side='bottom', fill='x')
        self.theme_var = tk.StringVar(value=THEMES[self.theme_key]['label'])
        self.cmb_theme = tb.Combobox(
            c_theme,
            textvariable=self.theme_var,
            values=[THEMES[k]['label'] for k in ('Dark', 'Light', 'Burgundy')],
            state='readonly',
            font=(FONT_FAMILY, 9),
        )
        self.cmb_theme.pack(fill='x')
        self.cmb_theme.bind('<<ComboboxSelected>>', self.on_theme_change)

        # --- Area Kanan (grid gambar 3 kolom x 2 baris)
        self.right_area = tk.Frame(self.main_area)
        self.right_area.grid(row=0, column=1, sticky='nsew')
        self.right_area.columnconfigure((0, 1, 2), weight=1, uniform='rcol')
        self.right_area.rowconfigure((0, 1), weight=1, uniform='rrow')

        self.panel_frames = []
        self.panels = []
        titles = [
            'Citra asli',
            'Sesudah preprocessing',
            'Hasil segmentasi (Output 1)',
            'Overlay pada citra asli',
            'Ground truth',
        ]
        self.blank = to_tk(Image.new('RGB', (self.PANEL, self.PANEL), (20, 26, 33)))
        for i, t in enumerate(titles):
            card = self._make_card(self.right_area, t, padx=6, pady=6)
            lab = tk.Label(card, image=self.blank, borderwidth=0, highlightthickness=0)
            lab.pack(expand=True)
            self.panel_frames.append(card)
            self.panels.append(lab)

        for i in range(4):
            self.panel_frames[i].grid(row=i // 3, column=i % 3, padx=4, pady=4, sticky='nsew')
        self.panel_frames[4].grid(row=1, column=1, padx=4, pady=4, sticky='nsew')
        self.panel_frames[4].grid_remove()

        # Kartu Legenda Overlay & Waktu Proses
        self.legend_card = self._make_card(self.right_area, 'KETERANGAN OVERLAY & WAKTU', padx=10, pady=8)
        for color_hex, desc in OVERLAY_LEGEND:
            row = tk.Frame(self.legend_card)
            row.pack(fill='x', pady=3)
            self._canvas_frames.append(row)
            sw = tk.Label(row, text='  ', bg=color_hex, width=2)
            sw.pack(side='left', padx=(0, 8))
            self._swatch_labels.append((sw, color_hex))
            lb = tk.Label(row, text=desc, font=(FONT_FAMILY, 9), anchor='w')
            lb.pack(side='left', fill='x')
            self._fg_labels.append(lb)
        self.lbl_legend_note = tk.Label(
            self.legend_card,
            text=LEGEND_NOTE_NO_GT,
            font=(FONT_FAMILY, 9), anchor='w', justify='left', wraplength=self.PANEL - 16,
        )
        self.lbl_legend_note.pack(fill='x', pady=(8, 10))
        self._muted_labels.append(self.lbl_legend_note)

        self.lbl_time = tk.Label(self.legend_card, text='Waktu proses: -',
                                 font=(FONT_FAMILY, 9, 'bold'), anchor='w')
        self.lbl_time.pack(fill='x', side='bottom', pady=(6, 0))
        self._fg_labels.append(self.lbl_time)

        self.legend_status_frame = tk.Frame(self.legend_card)
        self._canvas_frames.append(self.legend_status_frame)
        lbl_status_hdr = tk.Label(
            self.legend_status_frame,
            text='STATUS',
            font=(FONT_FAMILY, 8, 'bold'), anchor='w',
        )
        lbl_status_hdr.pack(fill='x', pady=(0, 2))
        self._muted_labels.append(lbl_status_hdr)
        self.lbl_status_legend = tk.Label(
            self.legend_status_frame,
            text='Memuat model...',
            font=(FONT_FAMILY, 9), anchor='w', justify='left', wraplength=self.PANEL - 16,
        )
        self.lbl_status_legend.pack(fill='x')
        self._fg_labels.append(self.lbl_status_legend)

        self.legend_card.grid(row=1, column=1, padx=4, pady=4, sticky='nsew')

        # Kartu STATUS (blok kanan bawah saat tanpa ground truth)
        self.status_card = self._make_card(self.right_area, 'STATUS', padx=10, pady=8)
        self.status = tk.Label(
            self.status_card,
            text='Memuat model...',
            font=(FONT_FAMILY, 10), anchor='nw', justify='left', wraplength=self.PANEL - 16,
        )
        self.status.pack(fill='both', expand=True)
        self._fg_labels.append(self.status)
        self.status_card.grid(row=1, column=2, padx=4, pady=4, sticky='nsew')

        # --- Status Bar tipis di bawah
        self.status_sep = tk.Frame(self, height=1)
        self.status_sep.pack(side='bottom', fill='x')
        self.status_bar = tk.Frame(self, padx=12, pady=5)
        self.status_bar.pack(side='bottom', fill='x')
        self.lbl_disclaimer = tk.Label(
            self.status_bar,
            text='Alat bantu penelitian akademik, bukan alat diagnosis medis.',
            font=(FONT_FAMILY, 9), anchor='e',
        )
        self.lbl_disclaimer.pack(side='right')
        self._muted_labels.append(self.lbl_disclaimer)

    # --- tema
    def apply_theme(self, theme_key, save=True):
        if theme_key not in THEMES:
            theme_key = DEFAULT_THEME
        self.theme_key = theme_key
        t = THEMES[theme_key]
        self.theme_var.set(t['label'])

        self.style.theme_use(t['tb_name'])
        self.configure(bg=t['bg'])

        # Override gaya ttk agar kontras tombol aksen, outline, combobox, dan treeview terjaga
        self.style.configure('primary.TButton',
                             font=(FONT_FAMILY, 9, 'bold'),
                             background=t['accent'],
                             foreground=t['accent_fg'],
                             bordercolor=t['accent'],
                             focuscolor=t['accent'],
                             padding=(8, 6))
        self.style.map('primary.TButton',
                       background=[('disabled', t['disabled_bg']),
                                   ('pressed', '!disabled', t['accent_hover']),
                                   ('hover', '!disabled', t['accent_hover'])],
                       foreground=[('disabled', t['disabled_fg']),
                                   ('!disabled', t['accent_fg'])])

        self.style.configure('secondary.Outline.TButton',
                             font=(FONT_FAMILY, 9),
                             background=t['panel'],
                             foreground=t['fg'],
                             bordercolor=t['border'],
                             focuscolor=t['border'],
                             padding=(8, 6))
        self.style.map('secondary.Outline.TButton',
                       background=[('disabled', t['disabled_bg']),
                                   ('pressed', '!disabled', t['panel_hover']),
                                   ('hover', '!disabled', t['panel_hover'])],
                       foreground=[('disabled', t['disabled_fg']),
                                   ('!disabled', t['fg'])],
                       bordercolor=[('disabled', t['disabled_bg']),
                                    ('!disabled', t['border'])])

        self.style.configure('Treeview',
                             font=(FONT_FAMILY, 9),
                             background=t['panel'],
                             fieldbackground=t['panel'],
                             foreground=t['fg'],
                             bordercolor=t['border'],
                             rowheight=23)
        self.style.configure('Treeview.Heading',
                             font=(FONT_FAMILY, 9, 'bold'),
                             background=t['canvas_bg'],
                             foreground=t['fg'],
                             bordercolor=t['border'],
                             padding=(6, 4, 14, 4))
        self.style.configure('Treeview.Cell',
                             padding=(4, 2, 14, 2))
        self.style.map('Treeview',
                       background=[('selected', t['accent'])],
                       foreground=[('selected', t['accent_fg'])])

        self.style.configure('TCombobox',
                             font=(FONT_FAMILY, 9),
                             fieldbackground=t['panel'],
                             background=t['panel'],
                             foreground=t['fg'],
                             arrowcolor=t['fg'],
                             bordercolor=t['border'])
        self.style.map('TCombobox',
                       fieldbackground=[('readonly', t['panel'])],
                       foreground=[('readonly', t['fg'])],
                       selectbackground=[('readonly', t['panel'])],
                       selectforeground=[('readonly', t['fg'])])
        self.option_add('*TCombobox*Listbox.background', t['panel'])
        self.option_add('*TCombobox*Listbox.foreground', t['fg'])
        self.option_add('*TCombobox*Listbox.selectBackground', t['accent'])
        self.option_add('*TCombobox*Listbox.selectForeground', t['accent_fg'])

        for container in (self.main_area, self.left_col, self.right_area):
            container.configure(bg=t['bg'])
        self.status_sep.configure(bg=t['border'])
        self.status_bar.configure(bg=t['panel'])

        for card in self._cards:
            card.configure(bg=t['panel'], highlightbackground=t['border'], highlightcolor=t['border'])
        for frm in self._canvas_frames:
            frm.configure(bg=t['panel'])
        for lbl in self._fg_labels:
            bg = t['panel'] if lbl.master is not self.status_bar else t['panel']
            lbl.configure(bg=bg, fg=t['fg'])
        for lbl in self._muted_labels:
            bg = t['panel'] if lbl.master is not self.status_bar else t['panel']
            lbl.configure(bg=bg, fg=t['muted_fg'])
        for sw, color_hex in self._swatch_labels:
            sw.configure(bg=color_hex)

        self._apply_chip_style()

        rgb_blank = tuple(int(t['canvas_bg'].lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))
        new_blank = to_tk(Image.new('RGB', (self.PANEL, self.PANEL), rgb_blank))
        for i, lab in enumerate(self.panels):
            if i not in self._panel_has_img:
                lab.configure(image=new_blank, bg=t['canvas_bg'])
            else:
                lab.configure(bg=t['canvas_bg'])
        self.blank = new_blank

        if save:
            save_settings(theme_key, self.settings_path)

    def _apply_chip_style(self):
        t = THEMES[self.theme_key]
        if self._chip_state in CHIP_STYLES:
            st = CHIP_STYLES[self._chip_state]
            self.lbl_pred.configure(bg=st['bg'], fg=st['fg'])
        else:
            self.lbl_pred.configure(bg=t['canvas_bg'], fg=t['fg'])

    def on_theme_change(self, _event=None):
        key = THEME_LABEL_TO_KEY.get(self.theme_var.get())
        if key:
            self.apply_theme(key, save=True)

    # --- status
    def set_status(self, text):
        self.status.config(text=text)
        self.lbl_status_legend.config(text=text)

    # --- tata letak sel Ground truth vs Legenda & Status
    def _set_gt_visible(self, visible):
        if visible:
            self.panel_frames[4].grid(row=1, column=1, padx=4, pady=4, sticky='nsew')
            self.legend_card.grid(row=1, column=2, padx=4, pady=4, sticky='nsew')
            self.status_card.grid_remove()
            self.lbl_legend_note.config(text=LEGEND_NOTE_WITH_GT)
            self.legend_status_frame.pack(side='bottom', fill='x', pady=(8, 4), after=self.lbl_time)
        else:
            self.panel_frames[4].grid_remove()
            self.legend_card.grid(row=1, column=1, padx=4, pady=4, sticky='nsew')
            self.status_card.grid(row=1, column=2, padx=4, pady=4, sticky='nsew')
            self.lbl_legend_note.config(text=LEGEND_NOTE_NO_GT)
            self.legend_status_frame.pack_forget()

    # --- pemuatan model
    def load_model(self):
        try:
            self.bundle = load_bundle()
            self.set_status('Model dimuat. Pilih citra fundus.' if self.bundle['ada_model'] else
                            'model_terbaik.joblib tidak ditemukan: hanya segmentasi dan fitur yang ditampilkan.')
        except Exception as e:
            messagebox.showerror('Gagal memuat model', str(e))
            self.set_status('Gagal memuat model.')

    # --- aksi tombol
    def pick_image(self):
        p = filedialog.askopenfilename(title='Pilih citra fundus', filetypes=[('Citra', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff'), ('Semua', '*.*')])
        if not p:
            return
        try:
            with Image.open(p) as im:
                rgb = im.convert('RGB')
        except Exception as e:
            messagebox.showerror('Gagal memuat citra', str(e))
            return

        self.img_path = p; self.gt_path = None; self.result = None
        self.lbl_file.config(text=os.path.basename(p))
        self.show_panel(0, rgb)
        for i in (1, 2, 3, 4):
            self._panel_has_img.discard(i)
            self.panels[i].configure(image=self.blank)
        self._set_gt_visible(False)
        self.btn_gt.config(state='normal')
        self.btn_run.config(state='normal')
        self.btn_save.config(state='disabled')
        self._chip_state = 'neutral'
        self.lbl_pred.config(text='-')
        self._apply_chip_style()
        self.lbl_info.config(text='')
        self.lbl_time.config(text='Waktu proses: -')
        self.fill_features(None)
        self.fill_metrics(None)
        self.set_status('Citra dipilih. Klik "Proses".')

    def pick_gt(self):
        if not self.img_path:
            return
        p = filedialog.askopenfilename(title='Pilih ground truth (opsional)', filetypes=[('Citra', '*.png *.jpg *.jpeg *.bmp *.tif'), ('Semua', '*.*')])
        if not p:
            return
        try:
            gt_im = load_gt_pil(p)
        except Exception as e:
            messagebox.showerror('Gagal memuat ground truth', str(e))
            return
        self.gt_path = p
        self.show_panel(4, gt_im)
        self._set_gt_visible(True)
        self.set_status('Ground truth dipilih: metrik akan dihitung saat diproses.')

    def run(self):
        if self._running or not self.img_path or self.bundle is None:
            return
        self._running = True
        self.btn_pick.config(state='disabled')
        self.btn_gt.config(state='disabled')
        self.btn_run.config(state='disabled')
        self.btn_save.config(state='disabled')
        self.set_status('Memproses... (sekitar 5-10 detik)')

        img_path, bundle, gt_path = self.img_path, self.bundle, self.gt_path

        def work():
            try:
                self.q.put(('ok', analyze(img_path, bundle, gt_path)))
            except Exception as e:
                self.q.put(('err', e))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        if not self.winfo_exists():
            return
        try:
            kind, val = self.q.get_nowait()
        except queue.Empty:
            self._poll_id = self.after(150, self.poll); return
        self._running = False
        self.btn_pick.config(state='normal')
        self.btn_gt.config(state='normal' if self.img_path else 'disabled')
        self.btn_run.config(state='normal' if self.img_path else 'disabled')
        if kind == 'err':
            messagebox.showerror('Gagal memproses', str(val)); self.set_status('Gagal memproses.')
        else:
            self.show_result(val)
        self._poll_id = self.after(150, self.poll)

    # --- tampilan hasil
    def show_panel(self, i, pil):
        im = pil.copy(); im.thumbnail((self.PANEL, self.PANEL))
        ph = to_tk(im)
        self._photos = [x for x in self._photos if x[0] != i] + [(i, ph)]
        self._panel_has_img.add(i)
        self.panels[i].configure(image=ph)

    def fill_features(self, feats):
        self.tree.delete(*self.tree.get_children())
        for k in ['D', 'W', 'Nb', 'T']:
            v = '-' if feats is None else (f'{feats[k]:.4f}' if k in ('D', 'T') else f'{feats[k]:.2f}' if k == 'W' else f'{feats[k]:d}')
            self.tree.insert('', 'end', text=FITUR_NAMA[k], values=(v,))

    def fill_metrics(self, metrik):
        for k, lbl in self.metric_labels.items():
            lbl.config(text='-' if metrik is None else f'{metrik[k]:.3f}')

    def show_result(self, r):
        if not r.get('ok', True):
            self.result = None
            self.show_panel(0, to_pil(r['rgb']))
            for i in (1, 2, 3, 4):
                self._photos = [x for x in self._photos if x[0] != i]
                self._panel_has_img.discard(i)
                self.panels[i].configure(image=self.blank)
            self._set_gt_visible(False)
            self.fill_features(None)
            self.fill_metrics(None)
            self.lbl_time.config(text='Waktu proses: -')
            self._chip_state = 'neutral'
            self.lbl_pred.config(text='Bukan citra fundus')
            self._apply_chip_style()
            self.lbl_info.config(text=r['alasan'])
            self.btn_save.config(state='disabled')
            self.set_status('Citra ditolak: ' + r['alasan'])
            return
        self.result = r
        self.show_panel(0, to_pil(r['rgb']))
        self.show_panel(1, to_pil(r['enh'], gray=True))
        self.show_panel(2, to_pil(r['bin'].astype(np.uint8) * 255))
        self.show_panel(3, to_pil(r['overlay']))
        if r.get('gt') is not None:
            self.show_panel(4, to_pil(r['gt'].astype(np.uint8) * 255))
            self._set_gt_visible(True)
        elif self.gt_path:
            self.show_panel(4, load_gt_pil(self.gt_path))
            self._set_gt_visible(True)
        else:
            self._panel_has_img.discard(4)
            self.panels[4].configure(image=self.blank)
            self._set_gt_visible(False)

        self.fill_features(r['feats'])
        self.fill_metrics(r.get('metrik'))
        self.lbl_time.config(text=f"Waktu proses: {r['seconds']:.1f} detik")

        info = []
        if r['label'] is None:
            self._chip_state = 'neutral'
            self.lbl_pred.config(text='Model belum tersedia')
        else:
            self._chip_state = 'dr' if r['pred'] == 1 else 'normal'
            self.lbl_pred.config(text=r['label'])
            if r['skor'] is not None:
                info.append(f"Keyakinan: {r['skor']:.0%}" if r['skor_jenis'] == 'proba' else f"Skor keputusan SVM: {r['skor']:+.2f} (> 0 berarti DR)")
        self._apply_chip_style()
        self.lbl_info.config(text='\n'.join(info))
        self.btn_save.config(state='normal')
        self.set_status('Selesai.')

    def save(self):
        r = self.result
        if r is None:
            return
        p = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG', '*.png')], initialfile='hasil_segmentasi.png')
        if not p:
            return
        titles = ['Citra asli', 'Sesudah preprocessing', 'Output 1: segmentasi', 'Overlay']
        ims = [to_pil(r['rgb']), to_pil(r['enh'], gray=True), to_pil(r['bin'].astype(np.uint8) * 255), to_pil(r['overlay'])]
        if r.get('gt') is not None:
            titles.append('Ground truth')
            ims.append(to_pil(r['gt'].astype(np.uint8) * 255))
        elif self.gt_path:
            titles.append('Ground truth')
            ims.append(load_gt_pil(self.gt_path))
        w = 512
        ims = [i.convert('RGB').resize((w, w)) for i in ims]
        canvas = Image.new('RGB', (w * len(ims), w + 70), 'white'); d = ImageDraw.Draw(canvas)
        for k, (im, t) in enumerate(zip(ims, titles)):
            canvas.paste(im, (k * w, 30)); d.text((k * w + 8, 8), t, fill='black')
        txt = '  '.join(f"{k}={r['feats'][k]:.3f}" for k in ['D', 'W', 'Nb', 'T']) + (f"   |   Prediksi: {r['label']}" if r['label'] else '')
        d.text((8, w + 40), txt, fill='black')
        canvas.save(p); self.set_status(f'Disimpan: {p}')


if __name__ == '__main__':
    print('Versi Tk:', tk.TkVersion, '| Framework:', FRAMEWORK_NAME)
    App().mainloop()
