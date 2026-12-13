"""Desktop launcher for the existing HUD stream analyzer; no inference in the UI thread."""

import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from valo.local_files import safe_child

CONTEXT_LAYOUT = 'Context · 1080p · 4 FPS'
LAYOUTS = {
    'Standard · 1080p': ROOT/'config/hud_layout_vct_pacific_1080p.json',
    'Strict · 1080p': ROOT/'config/hud_layout_reviewed_1080p.json',
    CONTEXT_LAYOUT: ROOT/'config/hud_layout_vct_pacific_1080p.json',
}
DIGEST_DETECTORS = ('classical', 'heatmap-cpu', 'heatmap-cuda', 'hybrid-cpu', 'hybrid-cuda')


def seconds(text):
    """Accept seconds, MM:SS or HH:MM:SS, including fractional seconds."""
    try:
        parts = text.strip().split(':')
        values = [float(p) for p in parts]
        if not 1 <= len(values) <= 3 or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError
        if len(values) > 1 and (any(v != int(v) for v in values[:-1]) or any(v >= 60 for v in values[1:])):
            raise ValueError
        total = sum(v*60**i for i, v in enumerate(reversed(values)))
        if not math.isfinite(total):
            raise ValueError
        return total
    except ValueError:
        raise ValueError('Enter a non-negative time in seconds, MM:SS or HH:MM:SS.') from None


def command(video, start, duration, fps, layout, preview, folder, minimap_tracking=False, hud_context=False,
            save_cards=False):
    video, layout, folder = Path(video), Path(layout), Path(folder)
    if not video.is_file():
        raise ValueError('Select an existing video file.')
    if not layout.is_file():
        raise ValueError('The selected HUD layout is missing.')
    start, duration = seconds(start), seconds(duration)
    try:
        fps = float(fps)
    except ValueError:
        raise ValueError('Analysis FPS must be a positive number.') from None
    if duration <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Duration and analysis FPS must be greater than zero.')
    if hud_context and fps != 4:
        raise ValueError('The Context profile requires 4 analysis FPS.')
    if folder.exists() and not folder.is_dir():
        raise ValueError('Output location must be a folder.')
    python = Path(sys.executable)
    if python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')
    args = [str(python), '-u', '-m', 'valo.stream_hud', str(video.resolve()),
            '--start', str(start), '--duration', str(duration), '--sample-fps', str(fps),
            '--layout', str(layout.resolve()), '--recognize-hud',
            '--event-log', str(folder/('events.jsonl' if save_cards else 'events.jsonl.gz')),
            '--stop-file', str(folder/'stop.request'),
            '--audio-control', str(folder/'audio.enabled')]
    if hud_context:
        args.append('--hud-context')
    if preview:
        args.append('--show')
    if minimap_tracking:
        args.append('--minimap-tracking')
        if preview:
            args.extend(['--confirm-frames', '2'])
    return args


def digest_command(source, from_log, start, duration, fps, detector, folder):
    source, folder = Path(source).expanduser(), Path(folder).expanduser()
    if not source.is_file():
        raise ValueError('Select an existing recording or tracks log.')
    if folder.exists() and not folder.is_dir():
        raise ValueError('Output location must be a folder.')
    start = seconds(start)
    duration = seconds(duration) if str(duration).strip() else None
    try:
        fps = float(fps)
    except ValueError:
        raise ValueError('Analysis FPS must be a positive number.') from None
    if duration is not None and duration <= 0:
        raise ValueError('Duration must be greater than zero.')
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Analysis FPS must be a positive number.')
    if detector and detector not in DIGEST_DETECTORS:
        raise ValueError('Select a supported player detector.')
    python = Path(sys.executable)
    if python.name.lower() == 'pythonw.exe':
        python = python.with_name('python.exe')
    args = [str(python), '-u', '-m', 'valo.round_digest']
    if from_log:
        args.extend(['--from-log', str(source.resolve())])
    else:
        args.append(str(source.resolve()))
        args.extend(['--start', str(start), '--sample-fps', str(fps)])
        if duration is not None:
            args.extend(['--duration', str(duration)])
        if detector:
            args.extend(['--player-detector', detector])
    args.extend(['--output', str(folder.resolve()), '--stop-file', str(folder/'stop.request')])
    return args


def local_path(selected):
    path = Path(selected)
    if not path.is_absolute() or path.drive.startswith('\\\\'):
        raise ValueError('Choose a local path.')
    return safe_child(path.anchor, path.relative_to(path.anchor))


THEMES = ('Impact', 'Impact Dark')


def draw_brand(canvas):
    """Decorative routes are illustrations, independent of the selected recording."""
    w, h = canvas.winfo_width(), canvas.winfo_height()
    if w < 160 or h < 90:
        return
    canvas.delete('art')

    def line(*points, color, width=1, **options):
        canvas.create_line(*points, fill=color, width=width, tags='art', **options)

    def shape(*points, color):
        canvas.create_polygon(*points, fill=color, tags='art')

    def node(x, y, radius, color, fill=''):
        canvas.create_oval(x-radius, y-radius, x+radius, y+radius, outline=color, fill=fill, width=2, tags='art')

    def cross(x, y, color):
        line(x-5, y, x+5, y, color=color)
        line(x, y-5, x, y+5, color=color)

    warm, black = '#fff6e8', '#111114'
    canvas.create_text(w*.5, 76, text='VALO', font=('Impact', -int(w*.34)), fill=black, tags='art')
    for x in (23, w-23):
        cross(x, 22, black)
        cross(x, h-149, black)
    cy, cx = int(h*.47), int(w*.55)
    radius = min(w*.83, (h-274)/2)
    for angle in range(0, 360, 15):
        a = math.radians(angle)
        dx, dy = math.cos(a), math.sin(a)
        line(cx, cy, cx+radius*dx, cy+radius*dy, color='#dc2c4b')
    for r in (.27, .53, .78, 1):
        node(cx, cy, radius*r, '#b82137')
    shape(cx, cy, w, cy-155, w, cy-60, color='#ff7985')
    line(0, cy, w, cy, color=black)
    line(cx, cy-radius, cx, cy+radius, color=black)
    for angle in range(0, 360, 5):
        r = radius*.78
        a = math.radians(angle)
        dx, dy = math.cos(a), math.sin(a)
        size = 14 if angle % 45 == 0 else 6
        line(cx+r*dx, cy+r*dy, cx+(r-size)*dx, cy+(r-size)*dy, color=black, width=2)
    route = [(-12, cy+radius*.67), (w*.27, cy+radius*.31), (w*.29, cy-radius*.1),
             (w*.57, cy+radius*.07), (w*.82, cy-radius*.42)]
    line(*route, color=black, width=7, arrow='last', arrowshape=(20, 25, 10))
    for x, y in route[1:-1]:
        node(x, y, 8, black, warm)
    node(*route[-1], 17, black)
    for i in range(11):
        x = w*.5 + (i-5)*8
        shape(x-5, h-144, x+1, h-154, x+5, h-154, x-1, h-144, color=black)


class Launcher:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.digest_process = None
        self.reviewing = False
        self.output = None
        self.digest_output = None
        self.closing = False
        self.messages = queue.Queue()
        self.video = tk.StringVar()
        self.start_time = tk.StringVar(value='00:00:00')
        self.duration = tk.StringVar(value='00:01:30')
        self.fps = tk.StringVar(value='4')
        self.layout = tk.StringVar(value=CONTEXT_LAYOUT)
        self.destination = tk.StringVar(value=str(ROOT/'data/output'))
        self.preview = tk.BooleanVar(value=True)
        self.minimap_tracking = tk.BooleanVar(value=True)
        self.save_cards = tk.BooleanVar(value=False)
        self.sound = tk.BooleanVar(value=False)
        self.running_preview = False
        self.status = tk.StringVar(value='Ready')
        self.digest_source_type = tk.StringVar(value='recording')
        self.digest_source = tk.StringVar()
        self.digest_start_time = tk.StringVar(value='00:00:00')
        self.digest_duration = tk.StringVar()
        self.digest_fps = tk.StringVar(value='4')
        self.digest_detector = tk.StringVar(value='classical')
        self.digest_destination = tk.StringVar(value=str(ROOT/'data/output'))
        self.digest_status = tk.StringVar(value='Ready')
        root.title('VALO · HUD Analysis')
        self.style = ttk.Style(root)
        self.style.theme_use('clam')
        self.window = None
        self.set_theme('Impact Dark')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.poll)

    def set_theme(self, theme):
        if self.reviewing or self.process is not None or self.digest_process is not None:
            return
        root = self.root
        initial = self.window is None
        previous = 'HUD recognition is enabled. Each run is saved in a new folder.\n'
        digest_previous = 'Select a recording or saved tracks log to build a round digest.\n'
        if not initial:
            previous = self.log.get('1.0', 'end-1c')
            digest_previous = self.digest_log.get('1.0', 'end-1c')
            self.window.destroy()
        self.theme = theme
        if theme == 'Impact':
            page, field, border = '#f6f1e7', '#fffdf8', '#aba59f'
            ink, muted, accent = '#191819', '#645c59', '#b01739'
            button, hover, disabled = '#e6dfd4', '#d2c8bc', '#ebe5dc'
            primary, over = ink, '#3a3031'
        else:
            page, field, border = '#101013', '#1b1b20', '#514e52'
            ink, muted, accent = '#fff6e8', '#b3b0ae', '#ff647a'
            button, hover, disabled = '#2c2b30', '#494247', '#222226'
            primary, over = '#ff435d', '#ff7890'
        root.configure(background=page)
        style = self.style
        style.configure('.', font=('Segoe UI', 10), background=page, foreground=ink,
                        bordercolor=border, lightcolor=border, darkcolor=border, focuscolor=accent)
        style.configure('Title.TLabel', background=page, font=('Segoe UI Black', 17, 'bold'))
        style.configure('Section.TLabel', foreground=ink, font=('Segoe UI Semibold', 12, 'bold'))
        style.configure('Hint.TLabel', foreground=muted, font=('Segoe UI', 9))
        style.configure('Key.TLabel', foreground=accent, font=('Consolas', 10, 'bold'), background=page)
        style.configure('Shortcut.TLabel', foreground=muted, font=('Segoe UI', 9), background=page)
        for widget in ('TEntry', 'TCombobox'):
            style.configure(widget, padding=7, fieldbackground=field, background=field,
                            insertcolor=ink, arrowcolor=accent, lightcolor=field, darkcolor=field,
                            selectbackground=accent, selectforeground=page)
            style.map(widget, bordercolor=[('focus', accent)], fieldbackground=[('readonly', field)],
                      foreground=[('readonly', ink)], background=[('readonly', field)])
        for option, color in [('background', field), ('foreground', ink), ('selectBackground', accent), ('selectForeground', page)]:
            root.option_add('*TCombobox*Listbox.' + option, color)
        style.configure('TButton', padding=(13, 8), background=button, borderwidth=0,
                        font=('Segoe UI Semibold', 10), focuscolor=ink)
        style.map('TButton', background=[('disabled', disabled), ('pressed', border), ('active', hover)],
                  foreground=[('disabled', muted)])
        style.configure('Accent.TButton', foreground=accent)
        style.configure('Theme.TButton', padding=(10, 5), width=-7, background=page, foreground=muted)
        style.configure('Current.TButton', padding=(10, 5), width=-7, background=button, foreground=accent)
        style.configure('Primary.TButton', background=primary, foreground=page, focuscolor=page, padding=(26, 13),
                        font=('Segoe UI', 11, 'bold'))
        style.map('Primary.TButton', background=[('disabled', disabled), ('pressed', over), ('active', over)])
        style.configure('TCheckbutton', indicatorbackground=field, indicatorforeground=page, indicatormargin=(0, 0, 8, 0))
        style.map('TCheckbutton', background=[('active', page)], foreground=[('active', accent)],
                  indicatorbackground=[('selected', accent), ('active', hover)])
        style.configure('Horizontal.TProgressbar', background=accent, troughcolor=field, bordercolor=field,
                        borderwidth=0, lightcolor=accent, darkcolor=accent)
        style.configure('Vertical.TScrollbar', troughcolor=field, arrowsize=12, background=border,
                        arrowcolor=muted, bordercolor=field)
        style.map('Vertical.TScrollbar', background=[('active', hover)])
        style.configure('TNotebook', background=page, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(15, 8), background=button, foreground=muted)
        style.map('TNotebook.Tab', background=[('selected', field), ('active', hover)],
                  foreground=[('selected', accent), ('active', ink)])

        self.window = ttk.Frame(root)
        self.window.pack(fill='both', expand=True)
        art = tk.Canvas(self.window, background='#ff435d', highlightthickness=0)
        art.pack(side='right', fill='y')
        art.bind('<Configure>', lambda event: draw_brand(art))
        body = ttk.Frame(self.window, padding=(22, 15))
        body.pack(fill='both', expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        header = ttk.Frame(body)
        header.grid(row=0, sticky='ew', pady=(0, 14))
        ttk.Label(header, text='MATCH ANALYSIS', style='Title.TLabel').pack(side='left')
        themes = ttk.Frame(header)
        themes.pack(side='right')
        self.theme_buttons = {}
        for name in THEMES:
            choice = ttk.Button(themes, text=name, command=lambda value=name: self.set_theme(value),
                                style='Current.TButton' if theme == name else 'Theme.TButton')
            choice.pack(side='left')
            self.theme_buttons[name] = choice
        self.report_button = ttk.Button(art, text='Open pattern report  ↗', style='Accent.TButton',
                                        command=self.open_report)
        self.review_button = ttk.Button(art, text='Analyze saved run', command=self.analyze_saved)
        art.configure(width=max(287, math.ceil(self.report_button.winfo_reqwidth() / .84)))
        margin = min(26, 72 - self.report_button.winfo_reqheight())
        self.review_button.place(relx=.08, relwidth=.84, rely=1, y=-79, anchor='sw')
        self.report_button.place(relx=.08, relwidth=.84, rely=1, y=-margin, anchor='sw')

        self.notebook = ttk.Notebook(body)
        self.notebook.grid(row=1, column=0, sticky='nsew')
        hud_page = ttk.Frame(self.notebook, padding=(12, 8))
        hud_page.columnconfigure(0, weight=1)
        hud_page.rowconfigure(2, weight=1)
        digest_page = ttk.Frame(self.notebook, padding=(12, 8))
        digest_page.columnconfigure(0, weight=1)
        digest_page.rowconfigure(10, weight=1)
        self.notebook.add(hud_page, text='HUD analysis')
        self.notebook.add(digest_page, text='Round digest')

        form = ttk.Frame(hud_page)
        form.grid(row=0, sticky='ew')
        form.columnconfigure(0, weight=1)
        recording = ttk.Frame(form, padding=(0, 2, 0, 8))
        recording.grid(row=0, column=0, sticky='nsew')
        recording.columnconfigure(0, weight=1)
        ttk.Label(recording, text='Recording', style='Section.TLabel').grid(row=0, sticky='w')

        def file_row(row, label, variable, browse):
            ttk.Label(recording, text=label).grid(row=row, sticky='w', pady=(10, 4))
            line = ttk.Frame(recording)
            line.grid(row=row+1, sticky='ew')
            line.columnconfigure(0, weight=1)
            ttk.Entry(line, textvariable=variable).grid(row=0, column=0, sticky='ew')
            ttk.Button(line, text='Browse…', command=browse).grid(row=0, column=1, padx=(8, 0))

        file_row(1, 'Video file', self.video, self.browse_video)
        timing = ttk.Frame(recording)
        timing.grid(row=3, sticky='ew', pady=(12, 4))
        for col, (label, variable) in enumerate((('Start time', self.start_time), ('Duration', self.duration), ('Analysis FPS', self.fps))):
            timing.columnconfigure(col, weight=1, uniform='fields')
            ttk.Label(timing, text=label).grid(row=0, column=col, sticky='w')
            ttk.Entry(timing, textvariable=variable, width=10).grid(row=1, column=col, sticky='ew',
                                                                  padx=(0, 12 if col < 2 else 0), pady=(4, 0))
        ttk.Label(recording, text='Enter times as HH:MM:SS or seconds.', style='Hint.TLabel').grid(row=4, sticky='w')
        file_row(5, 'Output folder', self.destination, self.browse_output)

        options = ttk.Frame(form, padding=(0, 6, 0, 6))
        options.grid(row=1, column=0, sticky='nsew')
        options.columnconfigure(0, weight=1)
        ttk.Label(options, text='HUD profile').grid(row=1, sticky='w', pady=(0, 4))
        ttk.Combobox(options, textvariable=self.layout, values=list(LAYOUTS), state='readonly', width=25).grid(row=2, sticky='ew')
        for i, (label, variable) in enumerate((('Debug Preview', self.preview), ('Sound', self.sound),
                                               ('Track minimap objects', self.minimap_tracking),
                                               ('Save HUD cards (PNG)', self.save_cards))):
            row, col = i%2+1, 1+i//2
            options.rowconfigure(row, weight=1)
            ttk.Checkbutton(options, text=label, variable=variable,
                            command=self.toggle_sound if variable is self.sound else None).grid(
                row=row, column=col, sticky='w', padx=(20, 0), pady=(2, 0))

        actions = ttk.Frame(hud_page)
        actions.grid(row=1, sticky='ew', pady=14)
        self.start_button = ttk.Button(actions, text='▶   Start analysis', style='Primary.TButton', command=self.start)
        self.start_button.pack(side='left')
        self.stop_button = ttk.Button(actions, text='Stop and save', command=self.stop, state='disabled')
        self.stop_button.pack(side='left', padx=8)
        self.open_button = ttk.Button(actions, text='Open output folder', command=self.open_output, state='disabled')
        self.open_button.pack(side='right')

        activity = ttk.Frame(hud_page)
        activity.grid(row=2, sticky='nsew')
        activity.columnconfigure(0, weight=1)
        activity.rowconfigure(2, weight=1)
        line = ttk.Frame(activity, padding=(16, 9))
        line.grid(row=0, columnspan=2, sticky='ew')
        ttk.Label(line, text='Activity log', style='Section.TLabel').pack(side='left')
        ttk.Label(line, textvariable=self.status, style='Hint.TLabel', foreground=accent).pack(side='right')
        strip = ttk.Frame(activity, height=12)
        strip.grid(row=1, columnspan=2, sticky='ew')
        self.progress = ttk.Progressbar(strip, mode='indeterminate')
        self.log = tk.Text(activity, height=2, width=1, background=field, foreground=muted, font=('Consolas', 10),
                           relief='flat', highlightthickness=0, padx=14, pady=10, wrap='word', state='disabled')
        self.log.grid(row=2, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(activity, command=self.log.yview)
        scroll.grid(row=2, column=1, sticky='ns')
        self.log.configure(yscrollcommand=scroll.set)
        shortcuts = ttk.Frame(hud_page)
        shortcuts.grid(row=3, sticky='ew', pady=(13, 0))
        for col, (key, label) in enumerate((('L', 'Layers'), ('← →', 'Seek 5s'), ('M', 'Map'), ('T', 'Trails'),
                                            ('G', 'Tracking'), ('F', 'Agents'), ('U', 'Objects'), ('O', 'One-way'),
                                            ('Space', 'Pause'), ('Q', 'Stop'))):
            shortcuts.columnconfigure(col*2+1, weight=int(col < 9))
            ttk.Label(shortcuts, text=key, style='Key.TLabel').grid(row=0, column=col*2, padx=(0, 3))
            ttk.Label(shortcuts, text=label, style='Shortcut.TLabel').grid(row=0, column=col*2+1, sticky='w',
                                                                        padx=(0, 9 if col < 9 else 0))

        ttk.Label(digest_page, text='ROUND DIGEST', style='Section.TLabel').grid(row=0, sticky='w', pady=(2, 8))
        source_modes = ttk.Frame(digest_page)
        source_modes.grid(row=1, sticky='w', pady=(0, 8))
        ttk.Radiobutton(source_modes, text='Recording', variable=self.digest_source_type, value='recording').pack(side='left')
        ttk.Radiobutton(source_modes, text='Saved tracks log', variable=self.digest_source_type, value='log').pack(
            side='left', padx=(18, 0))
        ttk.Label(digest_page, text='Recording or tracks log').grid(row=2, sticky='w', pady=(0, 4))
        source_line = ttk.Frame(digest_page)
        source_line.grid(row=3, sticky='ew')
        source_line.columnconfigure(0, weight=1)
        ttk.Entry(source_line, textvariable=self.digest_source).grid(row=0, column=0, sticky='ew')
        ttk.Button(source_line, text='Browse…', command=self.browse_digest_source).grid(row=0, column=1, padx=(8, 0))

        digest_timing = ttk.Frame(digest_page)
        digest_timing.grid(row=4, sticky='ew', pady=(12, 4))
        for col, (label, variable) in enumerate((('Start time', self.digest_start_time),
                                                  ('Duration · blank = end', self.digest_duration),
                                                  ('Analysis FPS', self.digest_fps))):
            digest_timing.columnconfigure(col, weight=1, uniform='digest_fields')
            ttk.Label(digest_timing, text=label).grid(row=0, column=col, sticky='w')
            ttk.Entry(digest_timing, textvariable=variable, width=10).grid(
                row=1, column=col, sticky='ew', padx=(0, 12 if col < 2 else 0), pady=(4, 0))
        ttk.Label(digest_page, text='Player detector').grid(row=5, sticky='w', pady=(10, 4))
        ttk.Combobox(digest_page, textvariable=self.digest_detector,
                     values=DIGEST_DETECTORS,
                     state='readonly', width=25).grid(row=6, sticky='w')
        ttk.Label(digest_page, text='Output folder').grid(row=7, sticky='w', pady=(12, 4))
        digest_output_line = ttk.Frame(digest_page)
        digest_output_line.grid(row=8, sticky='ew')
        digest_output_line.columnconfigure(0, weight=1)
        ttk.Entry(digest_output_line, textvariable=self.digest_destination).grid(row=0, column=0, sticky='ew')
        ttk.Button(digest_output_line, text='Browse…', command=self.browse_digest_output).grid(
            row=0, column=1, padx=(8, 0))

        digest_actions = ttk.Frame(digest_page)
        digest_actions.grid(row=9, sticky='ew', pady=14)
        self.digest_start_button = ttk.Button(digest_actions, text='▶   Build round digest', style='Primary.TButton',
                                              command=self.start_digest)
        self.digest_start_button.pack(side='left')
        self.digest_stop_button = ttk.Button(digest_actions, text='Stop and save', command=self.stop_digest,
                                             state='disabled')
        self.digest_stop_button.pack(side='left', padx=8)
        self.digest_open_button = ttk.Button(digest_actions, text='Open output folder',
                                             command=self.open_digest_output, state='disabled')
        self.digest_open_button.pack(side='right')

        digest_activity = ttk.Frame(digest_page)
        digest_activity.grid(row=10, sticky='nsew')
        digest_activity.columnconfigure(0, weight=1)
        digest_activity.rowconfigure(2, weight=1)
        digest_line = ttk.Frame(digest_activity, padding=(16, 9))
        digest_line.grid(row=0, columnspan=2, sticky='ew')
        ttk.Label(digest_line, text='Round digest log', style='Section.TLabel').pack(side='left')
        ttk.Label(digest_line, textvariable=self.digest_status, style='Hint.TLabel', foreground=accent).pack(side='right')
        digest_strip = ttk.Frame(digest_activity, height=12)
        digest_strip.grid(row=1, columnspan=2, sticky='ew')
        self.digest_progress = ttk.Progressbar(digest_strip, mode='indeterminate')
        self.digest_log = tk.Text(digest_activity, height=2, width=1, background=field, foreground=muted,
                                  font=('Consolas', 10), relief='flat', highlightthickness=0,
                                  padx=14, pady=10, wrap='word', state='disabled')
        self.digest_log.grid(row=2, column=0, sticky='nsew')
        digest_scroll = ttk.Scrollbar(digest_activity, command=self.digest_log.yview)
        digest_scroll.grid(row=2, column=1, sticky='ns')
        self.digest_log.configure(yscrollcommand=digest_scroll.set)

        self.append(previous)
        self.append_digest(digest_previous)
        if self.output:
            self.open_button.configure(state='normal')
        if self.digest_output:
            self.digest_open_button.configure(state='normal')
        root.update_idletasks()
        root.minsize(max(800, root.winfo_reqwidth()), root.winfo_reqheight())
        width = 1060 if initial else root.winfo_width()
        height = min(750, root.winfo_screenheight()-80) if initial else root.winfo_height()
        root.geometry(f'{max(width, root.winfo_reqwidth())}x{max(height, root.winfo_reqheight())}')

    def open_report(self, selected=None):
        if selected is None:
            selected = filedialog.askopenfilename(parent=self.root, title='Open a saved pattern report',
                                                  initialdir=ROOT/'data/output', filetypes=[('HTML reports', '*.html *.htm')])
        if not selected:
            return
        try:
            report = local_path(selected)
            if report.suffix.lower() not in ('.html', '.htm'):
                raise ValueError('Choose a local HTML report.')
            if not report.is_file():
                raise ValueError('The selected report is unavailable.')
            if not webbrowser.open_new_tab(report.as_uri()):
                raise OSError('Could not open the default browser.')
        except (ValueError, OSError, webbrowser.Error) as error:
            messagebox.showerror('Cannot open pattern report', str(error), parent=self.root)

    def analyze_saved(self):
        if self.process is not None or self.reviewing:
            return
        selected = filedialog.askdirectory(parent=self.root, initialdir=ROOT/'data/output', mustexist=True,
                                            title='Choose a completed run containing events.jsonl.gz')
        if not selected:
            return
        try:
            run = local_path(selected)
            if not safe_child(run, 'events.jsonl.gz').is_file():
                raise ValueError('Select a completed run folder with events.jsonl.gz.')
        except (ValueError, OSError) as error:
            messagebox.showerror('Cannot analyze saved run', str(error), parent=self.root)
            return
        self.reviewing = True
        self.update_busy()
        self.status.set('Analyzing saved run…')
        self.append(f'\nAnalyzing saved run: {run}\n')
        threading.Thread(target=self.build_report, args=(run,), daemon=True).start()

    def build_report(self, run):
        try:
            from scripts.match_review import review_run
            report = review_run(run)
            report = safe_child(run, report.relative_to(run))
            if report.name != 'index.html' or not report.is_file():
                raise ValueError('The analysis did not produce an HTML report.')
        except Exception as error:
            self.messages.put(('review_error', str(error)))
        else:
            self.messages.put(('report', report))

    def update_busy(self):
        hud_busy = self.process is not None or self.reviewing
        digest_busy = self.digest_process is not None
        any_busy = hud_busy or digest_busy
        for button in (self.start_button, self.review_button):
            button.configure(state='disabled' if hud_busy else 'normal')
        self.digest_start_button.configure(state='disabled' if digest_busy else 'normal')
        for button in self.theme_buttons.values():
            button.configure(state='disabled' if any_busy else 'normal')
        if hud_busy:
            self.progress.place(relwidth=1, relheight=1)
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.place_forget()
        if digest_busy:
            self.digest_progress.place(relwidth=1, relheight=1)
            self.digest_progress.start(12)
        else:
            self.digest_progress.stop()
            self.digest_progress.place_forget()

    def browse_video(self):
        path = filedialog.askopenfilename(parent=self.root, title='Select a video',
                                         filetypes=[('Video files', '*.mp4 *.mkv *.mov *.avi *.webm'), ('All files', '*.*')])
        if path:
            self.video.set(path)

    def browse_output(self):
        path = filedialog.askdirectory(parent=self.root, title='Choose output folder', initialdir=self.destination.get())
        if path:
            self.destination.set(path)

    def browse_digest_source(self):
        if self.digest_source_type.get() == 'log':
            filetypes = [('Tracks logs', '*.jsonl *.jsonl.gz'), ('All files', '*.*')]
            title = 'Select a saved tracks log'
        else:
            filetypes = [('Video files', '*.mp4 *.mkv *.mov *.avi *.webm'), ('All files', '*.*')]
            title = 'Select a recording'
        path = filedialog.askopenfilename(parent=self.root, title=title, filetypes=filetypes)
        if path:
            self.digest_source.set(path)

    def browse_digest_output(self):
        path = filedialog.askdirectory(parent=self.root, title='Choose round digest output folder',
                                       initialdir=self.digest_destination.get())
        if path:
            self.digest_destination.set(path)

    def append(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', text)
        if int(self.log.index('end-1c').split('.')[0]) > 2500:
            self.log.delete('1.0', '501.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def append_digest(self, text):
        self.digest_log.configure(state='normal')
        self.digest_log.insert('end', text)
        if int(self.digest_log.index('end-1c').split('.')[0]) > 2500:
            self.digest_log.delete('1.0', '501.0')
        self.digest_log.see('end')
        self.digest_log.configure(state='disabled')

    def start(self):
        if self.process is not None or self.reviewing:
            return
        try:
            if not self.destination.get().strip():
                raise ValueError('Choose an output folder.')
            folder = Path(self.destination.get()).expanduser().resolve()/datetime.now().strftime('hud_%Y%m%d_%H%M%S_%f')
            args = command(self.video.get(), self.start_time.get(), self.duration.get(), self.fps.get(),
                           LAYOUTS[self.layout.get()], self.preview.get(), folder,
                           minimap_tracking=self.minimap_tracking.get(), hud_context=self.layout.get() == CONTEXT_LAYOUT,
                           save_cards=self.save_cards.get())
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'launch.json').write_text(json.dumps({'command': args, 'sound': self.sound.get()}, indent=2), encoding='utf-8')
            if self.preview.get() and self.sound.get():
                (folder/'audio.enabled').touch()
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            process = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       encoding='utf-8', errors='replace', env=env,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        except (ValueError, OSError) as error:
            messagebox.showerror('Cannot start analysis', str(error), parent=self.root)
            return
        self.process, self.output = process, folder
        self.running_preview = self.preview.get()
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')
        self.append(f'Output: {folder}\n\n')
        self.status.set('Running · Only sound can change during playback' if self.running_preview
                        else 'Running · Settings apply to the next run')
        self.update_busy()
        self.stop_button.configure(state='normal')
        self.open_button.configure(state='normal')
        threading.Thread(target=self.read_output, args=(process, folder), daemon=True).start()

    def start_digest(self):
        if self.digest_process is not None:
            return
        try:
            if not self.digest_destination.get().strip():
                raise ValueError('Choose an output folder.')
            folder = Path(self.digest_destination.get()).expanduser().resolve()/datetime.now().strftime(
                'round_digest_%Y%m%d_%H%M%S_%f')
            args = digest_command(self.digest_source.get(), self.digest_source_type.get() == 'log',
                                  self.digest_start_time.get(), self.digest_duration.get(), self.digest_fps.get(),
                                  self.digest_detector.get(), folder)
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'launch.json').write_text(json.dumps({'command': args}, indent=2), encoding='utf-8')
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            process = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       encoding='utf-8', errors='replace', env=env,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        except (ValueError, OSError) as error:
            messagebox.showerror('Cannot start round digest', str(error), parent=self.root)
            return
        self.digest_process, self.digest_output = process, folder
        self.digest_log.configure(state='normal')
        self.digest_log.delete('1.0', 'end')
        self.digest_log.configure(state='disabled')
        self.append_digest(f'Output: {folder}\n\n')
        self.digest_status.set('Running · Stop saves the partial digest')
        self.update_busy()
        self.digest_stop_button.configure(state='normal')
        self.digest_open_button.configure(state='normal')
        threading.Thread(target=self.read_digest_output, args=(process, folder), daemon=True).start()

    def read_output(self, process, folder):
        try:
            with (folder/'console.log').open('w', encoding='utf-8') as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    self.messages.put(('line', line))
        except OSError as error:
            self.messages.put(('line', f'Cannot write console log: {error}\n'))
            # Keep draining the pipe so a full pipe cannot block export or shutdown.
            for line in process.stdout:
                self.messages.put(('line', line))
        finally:
            process.stdout.close()
            self.messages.put(('done', process.wait()))

    def read_digest_output(self, process, folder):
        try:
            with (folder/'console.log').open('w', encoding='utf-8') as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    self.messages.put(('digest_line', line))
        except OSError as error:
            self.messages.put(('digest_line', f'Cannot write console log: {error}\n'))
            for line in process.stdout:
                self.messages.put(('digest_line', line))
        finally:
            process.stdout.close()
            self.messages.put(('digest_done', process.wait()))

    def poll(self):
        for _ in range(200):
            try:
                kind, value = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == 'line':
                self.append(value)
            elif kind == 'digest_line':
                self.append_digest(value)
            elif kind in ('report', 'review_error'):
                self.reviewing = False
                self.update_busy()
                if self.closing:
                    if self.close_when_idle():
                        return
                    continue
                if kind == 'report':
                    self.output = value.parent
                    self.open_button.configure(state='normal')
                    self.status.set('Completed · pattern report saved')
                    self.append(f'Pattern report: {value}\n')
                    self.open_report(value)
                else:
                    self.status.set('Failed · could not analyze saved run')
                    self.append(f'Report failed: {value}\n')
                    messagebox.showerror('Cannot analyze saved run', value, parent=self.root)
            elif kind == 'done':
                stopped = (self.output/'stop.request').exists()
                self.append(f'\nProcess exited with code {value}. Output: {self.output}\n')
                self.status.set(('Stopped' if stopped else 'Completed')+' · output saved' if value == 0
                                else f'Failed · exit code {value} · see the log above')
                self.process = None
                self.update_busy()
                self.stop_button.configure(state='disabled')
                if self.close_when_idle():
                    return
            elif kind == 'digest_done':
                stopped = (self.digest_output/'stop.request').exists()
                self.append_digest(f'\nProcess exited with code {value}. Output: {self.digest_output}\n')
                self.digest_status.set(('Stopped' if stopped else 'Completed')+' · digest saved' if value == 0
                                       else f'Failed · exit code {value} · see the log above')
                self.digest_process = None
                self.update_busy()
                self.digest_stop_button.configure(state='disabled')
                if self.close_when_idle():
                    return
        self.root.after(100, self.poll)

    def stop(self):
        if self.process is not None:
            try:
                (self.output/'stop.request').touch()
            except OSError as error:
                messagebox.showerror('Cannot request stop', str(error), parent=self.root)
                return False
            self.status.set('Stopping · waiting for analysis and JSON export…')
            self.stop_button.configure(state='disabled')
        return True

    def stop_digest(self):
        if self.digest_process is not None:
            try:
                (self.digest_output/'stop.request').touch()
            except OSError as error:
                messagebox.showerror('Cannot request digest stop', str(error), parent=self.root)
                return False
            self.digest_status.set('Stopping · saving the partial digest…')
            self.digest_stop_button.configure(state='disabled')
        return True

    def open_output(self):
        if self.output is None or not self.output.is_dir():
            messagebox.showerror('Cannot open output folder', 'Output folder is unavailable.', parent=self.root)
            return
        try:
            os.startfile(self.output)
        except OSError as error:
            messagebox.showerror('Cannot open output folder', str(error), parent=self.root)

    def open_digest_output(self):
        if self.digest_output is None or not self.digest_output.is_dir():
            messagebox.showerror('Cannot open output folder', 'Round digest output is unavailable.', parent=self.root)
            return
        try:
            os.startfile(self.digest_output)
        except OSError as error:
            messagebox.showerror('Cannot open output folder', str(error), parent=self.root)

    def toggle_sound(self):
        if self.process is not None and self.running_preview:
            try:
                path = self.output/'audio.enabled'
                if self.sound.get():
                    path.touch()
                else:
                    path.unlink(missing_ok=True)
            except OSError as error:
                messagebox.showerror('Cannot change preview sound', str(error), parent=self.root)

    def close(self):
        if self.reviewing or self.process is not None or self.digest_process is not None:
            self.closing = True
            if self.reviewing:
                self.status.set('Finishing report before closing…')
            if self.process is not None and not self.stop():
                self.closing = False
                return
            if self.digest_process is not None and not self.stop_digest():
                self.closing = False
        else:
            self.root.destroy()

    def close_when_idle(self):
        if self.closing and not self.reviewing and self.process is None and self.digest_process is None:
            self.root.destroy()
            return True
        return False


if __name__ == '__main__':
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
