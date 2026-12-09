#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
headturn_posner  -  gaze-cueing (Posner-style) task with a Tobii Pro Nano
=========================================================================
Code version of  headturn_task_eyetracking1.psyexp  (PsychoPy 2026.2.5),
with the data-saving and eye-tracker problems of the Builder file fixed.

TRIAL TIMELINE  (identical to the Builder file)
    0.0 - 0.3 s   neutral face            (cueimg/Neutral.png)
    0.3 - 5.0 s   gaze-cue face           (looking left or right)
    1.0 - 5.0 s   target object (black circle) at the left/right position
                  (opacity 0 = invisible on "no object" trials)

MAIN MEASURES  (columns in _trials.csv)
    first_lookback_latency_s : time from the first look at the target area (left/right
                               target ROI) to the next look at the cue (face)
    n_lookbacks              : number of times gaze went from a target area back to the cue
    (see MIN_VISIT_DUR / MAX_VISIT_GAP in the settings for what counts as a "look")

OUTPUT  (folder ./data/, one set of files per run)
    <id>_<exp>_<date>_trials.csv    ONE ROW PER TRIAL: condition info, stimulus
                                    onset times, ROI dwell times / number of looks /
                                    first-look latency  (open this one in Excel)
    <id>_<exp>_<date>_samples.csv   ONE ROW PER EYE-TRACKER SAMPLE (60 Hz): gaze x/y
                                    of each eye, validity, pupil size, ROI label
    <id>_<exp>_<date>_meta.json     settings + calibration/validation results
    <id>_<exp>_<date>.hdf5          raw ioHub data file (needs the 'tables' package)
    <id>_<exp>_<date>.log           PsychoPy log

Run it from PsychoPy Coder (green "Run" button) or:  python headturn_posner_tobii.py
Keep the script in the same folder as the  cueimg/  folder.
"""

import csv
import json
import os
import random
import sys
import types
from datetime import datetime

import numpy as np
import psychopy
from psychopy import core, data, event, gui, iohub, logging, monitors, visual
from psychopy.hardware.eyetracker import EyetrackerCalibration

# =============================================================================
# 1. SETTINGS  -  edit this section only
# =============================================================================
EXP_NAME = 'headturn_posner'

# --- eye tracker ------------------------------------------------------------
SIMULATE = False            # True = no tracker needed; gaze follows the MOUSE
                            # (middle button = blink). Use for testing only.
SAMPLING_RATE = 60          # Tobii Pro Nano runs at 60 Hz
DO_CALIBRATION = True       # 5-point calibration, then validation
DO_VALIDATION = True

# --- screen -----------------------------------------------------------------
# !! Enter the REAL values for the participant monitor. The Builder file used
# !! 'testMonitor' (default 52.7 cm / 57 cm / 1024x768) which is almost
# !! certainly wrong for your screen.
MONITOR_NAME = 'tobiiMonitor'
SCREEN_WIDTH_CM = 53.0      # physical width of the visible image
SCREEN_DISTANCE_CM = 60.0   # eye-to-screen distance
SCREEN_RES = (1920, 1080)   # native resolution of the participant monitor
SCREEN_NUM = 0              # 0 = main monitor (= "Screen 1" in Builder), 1 = second monitor
                            # Use the monitor the Tobii Pro Nano is mounted on.
                            # (falls back to 0 automatically if that screen doesn't exist)

# --- trial structure (same as Builder) ---------------------------------------
N_REPS = 6                  # repetitions of the 6 conditions (= 36 trials)
NEUTRAL_START, NEUTRAL_END = 0.0, 0.3
CUE_START, CUE_END = 0.3, 5.0
TARGET_START, TARGET_END = 1.0, 5.0
TRIAL_DUR = 5.0
STIM_SIZE = (0.5, 0.5)      # face images (height units)
TARGET_SIZE = (0.2, 0.2)    # target circle

# --- regions of interest (height units, same positions/sizes as Builder) ------
# NOTE: the Builder file used a TRIANGLE for the gaze-cue ROI, which cuts off
# the top corners of the face image. A rectangle the size of the image is used
# here. Set 'shape' back to 'triangle' ONLY if you really want that (not
# supported by this script: it would need a custom test).
ROI_MARGIN = 0.0            # extra tolerance added around every ROI (e.g. 0.03)
ROIS = {
    'gazecue_roi':     dict(shape='rect',   pos=(0.0, 0.0),  size=STIM_SIZE),
    'lefttarget_roi':  dict(shape='circle', pos=(-0.5, 0.0), size=TARGET_SIZE),
    'righttarget_roi': dict(shape='circle', pos=(0.5, 0.0),  size=TARGET_SIZE),
}
EPOCHS = {                  # time windows (s from trial onset) used for summaries
    'whole':       (0.0, TRIAL_DUR),
    'pre_target':  (0.0, TARGET_START),
    'with_target': (TARGET_START, TRIAL_DUR),
}
MAX_SAMPLE_GAP = 0.1        # s; a gap between samples longer than this is not
                            # counted as looking time

# --- look-back measures (target -> cue) ---------------------------------------
# A "visit" is an uninterrupted stay in the cue ROI (face) or in either target ROI
# (left+right count as ONE "target" area). Samples outside every ROI and invalid
# samples (blinks) do not end a visit.
MIN_VISIT_DUR = 0.10        # s of gaze inside the ROI needed to count as a look
                            # (filters out samples that just cross a ROI on the way
                            # from one place to another, e.g. left target -> right target)
MAX_VISIT_GAP = 0.50        # s; if gaze is out of the ROI for longer than this, coming
                            # back is counted as a NEW look

# --- piloting aids (switch OFF for real data collection) ---------------------
SHOW_ROI_OUTLINES = False   # draw the ROIs (Builder had debug=True = always on!)
SHOW_GAZE_DOT = False       # draw a dot at the current gaze position
DEBUG_KEYS = False          # True = print every key press in the console (for troubleshooting)

# --- calibration target look -------------------------------------------------
CAL_OUTER_RADIUS = 0.02     # Builder default was 0.01 (very small)
CAL_INNER_RADIUS = 0.007    # Builder default was 0.0035

# --- conditions (copied from the Builder loop; Conditions.xlsx not needed) ---
CONDITIONS = [
    dict(condition='eyes_head_obj',    gaze_side='left',  gaze_img='cueimg/Eyes&Head_Left.png',  obj_present=1, obj_location=-0.5),
    dict(condition='eyes_head_obj',    gaze_side='right', gaze_img='cueimg/Eyes&Head_Right.png', obj_present=1, obj_location=0.5),
    dict(condition='eyes_only',        gaze_side='left',  gaze_img='cueimg/EyesOnly_Left.png',   obj_present=1, obj_location=-0.5),
    dict(condition='eyes_only',        gaze_side='right', gaze_img='cueimg/EyesOnly_Right.png',  obj_present=1, obj_location=0.5),
    dict(condition='eyes_head_no_obj', gaze_side='left',  gaze_img='cueimg/Eyes&Head_Left.png',  obj_present=0, obj_location=-0.5),
    dict(condition='eyes_head_no_obj', gaze_side='right', gaze_img='cueimg/Eyes&Head_Right.png', obj_present=0, obj_location=0.5),
]
NEUTRAL_IMG = 'cueimg/Neutral.png'

# background colour used during the trials and the final screen (PsychoPy rgb: -1..1)
TRIAL_BG_COLOR = (1, 1, 1)  # white. The welcome/calibration screens stay grey.

# samples per second you should actually get (the mouse simulator runs at 50 Hz, the Nano at 60 Hz)
EXPECTED_RATE = 50 if SIMULATE else SAMPLING_RATE

FRAME_TOLERANCE = 0.001

# =============================================================================
# 2. HELPER FUNCTIONS  (pure Python, no hardware)
# =============================================================================


def build_trial_list(conditions, n_reps, seed=None):
    """Same randomisation as Builder's loopType 'random': every repetition is
    a fresh random permutation of all conditions."""
    rng = random.Random(seed)
    trials = []
    for rep in range(n_reps):
        order = list(range(len(conditions)))
        rng.shuffle(order)
        for idx in order:
            t = dict(conditions[idx])
            t['rep'] = rep + 1
            trials.append(t)
    return trials


def _finite(v):
    try:
        return v is not None and np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def parse_sample(ev):
    """Convert one ioHub eye-sample event (dict) to a flat dict.

    Tobii samples are BINOCULAR (left_/right_ fields, status 0 = both eyes valid,
    2 = right invalid, 20 = left invalid, 22 = both invalid).
    The mouse simulator produces MONOCULAR samples (gaze_x / gaze_y).
    Returns None for events that are not eye samples.
    """
    nan = float('nan')
    if 'left_gaze_x' in ev:                                   # binocular (Tobii)
        status = int(ev.get('status', 0))
        lv = status not in (20, 22) and _finite(ev['left_gaze_x']) and _finite(ev['left_gaze_y'])
        rv = status not in (2, 22) and _finite(ev['right_gaze_x']) and _finite(ev['right_gaze_y'])
        lx, ly = (float(ev['left_gaze_x']), float(ev['left_gaze_y'])) if lv else (nan, nan)
        rx, ry = (float(ev['right_gaze_x']), float(ev['right_gaze_y'])) if rv else (nan, nan)
        lp = float(ev['left_pupil_measure1']) if lv and _finite(ev.get('left_pupil_measure1')) else nan
        rp = float(ev['right_pupil_measure1']) if rv and _finite(ev.get('right_pupil_measure1')) else nan
    elif 'gaze_x' in ev:                                      # monocular (simulator)
        status = int(ev.get('status', 0))
        ok = status == 0 and _finite(ev['gaze_x']) and _finite(ev['gaze_y'])
        lv = rv = ok
        lx = rx = float(ev['gaze_x']) if ok else nan
        ly = ry = float(ev['gaze_y']) if ok else nan
        lp = rp = float(ev['pupil_measure1']) if ok and _finite(ev.get('pupil_measure1')) else nan
    else:
        return None

    valid = lv or rv
    if lv and rv:
        gx, gy = (lx + rx) / 2.0, (ly + ry) / 2.0
    elif lv:
        gx, gy = lx, ly
    elif rv:
        gx, gy = rx, ry
    else:
        gx = gy = nan
    return dict(t_global=float(ev['time']), device_time=float(ev.get('device_time', nan)),
                delay=float(ev.get('delay', nan)), status=status,
                lx=lx, ly=ly, lv=lv, rx=rx, ry=ry, rv=rv,
                gx=gx, gy=gy, valid=valid, lpupil=lp, rpupil=rp)


def roi_label(gx, gy, valid):
    """Which ROI contains the gaze point?  'invalid' / 'none' / ROI name."""
    if not valid:
        return 'invalid'
    for name, r in ROIS.items():
        cx, cy = r['pos']
        hw = r['size'][0] / 2.0 + ROI_MARGIN
        hh = r['size'][1] / 2.0 + ROI_MARGIN
        dx, dy = gx - cx, gy - cy
        if r['shape'] == 'circle':
            inside = (dx / hw) ** 2 + (dy / hh) ** 2 <= 1.0
        else:                                              # 'rect'
            inside = abs(dx) <= hw and abs(dy) <= hh
        if inside:
            return name
    return 'none'


def phase_label(t):
    if t < 0:
        return 'pre_trial'
    if t >= TRIAL_DUR:
        return 'post_trial'
    if TARGET_START <= t < TARGET_END:
        return 'cue+target'
    if CUE_START <= t < CUE_END:
        return 'cue'
    return 'neutral'


def analyse_trial(samples, trial):
    """Per-trial summary from the raw samples (each with 't' = s since trial
    onset and 'roi'). Returns a flat dict with simple scalar values only."""
    out = {}
    s = [x for x in samples if 0.0 <= x['t'] < TRIAL_DUR]
    n = len(s)
    out['n_samples'] = n
    out['n_expected_samples'] = int(round(TRIAL_DUR * EXPECTED_RATE))
    out['n_valid_samples'] = int(sum(x['valid'] for x in s))
    out['prop_valid'] = (out['n_valid_samples'] / n) if n else None

    names = list(ROIS.keys())
    if n < 2:
        for roi in names:
            for ep in EPOCHS:
                out['%s_%s_dwell_s' % (roi, ep)] = None
                out['%s_%s_n_looks' % (roi, ep)] = None
        for k in ('first_target_roi', 'first_target_latency_s', 'first_target_look_cued_side',
                  'cued_side_dwell_with_target_s', 'uncued_side_dwell_with_target_s'):
            out[k] = None
        return out

    t = np.array([x['t'] for x in s])
    lab = np.array([x['roi'] for x in s])
    dt = np.diff(t, append=t[-1] + np.median(np.diff(t)))
    dt = np.clip(dt, 0.0, MAX_SAMPLE_GAP)

    for ep, (a, b) in EPOCHS.items():
        in_ep = (t >= a) & (t < b)
        for roi in names:
            m = (lab == roi) & in_ep
            out['%s_%s_dwell_s' % (roi, ep)] = float(dt[m].sum())
            mm = (lab == roi)[in_ep]                       # runs inside the epoch only
            starts = mm & ~np.concatenate(([False], mm[:-1]))
            out['%s_%s_n_looks' % (roi, ep)] = int(starts.sum())

    # first look at a target ROI after the target appeared
    out['first_target_roi'] = ''
    out['first_target_latency_s'] = None
    out['first_target_look_cued_side'] = None
    after = t >= TARGET_START
    is_target = np.isin(lab, ['lefttarget_roi', 'righttarget_roi']) & after
    if is_target.any():
        i = int(np.argmax(is_target))
        out['first_target_roi'] = str(lab[i])
        out['first_target_latency_s'] = float(t[i] - TARGET_START)
        out['first_target_look_cued_side'] = int(lab[i] == '%starget_roi' % trial['gaze_side'])

    cued = '%starget_roi' % trial['gaze_side']
    uncued = '%starget_roi' % ('right' if trial['gaze_side'] == 'left' else 'left')
    out['cued_side_dwell_with_target_s'] = out['%s_with_target_dwell_s' % cued]
    out['uncued_side_dwell_with_target_s'] = out['%s_with_target_dwell_s' % uncued]
    return out


ROI_CLASS = {'gazecue_roi': 'cue', 'lefttarget_roi': 'target', 'righttarget_roi': 'target'}


def build_visits(t, lab):
    """Turn per-sample ROI labels into a list of visits.

    t, lab : sample times (s from trial onset) and ROI labels, in time order.
    Returns a list of dicts: cls ('cue'/'target'), start, end, last, dur (s inside the ROI).
    """
    t = np.asarray(t, dtype=float)
    if len(t) == 0:
        return []
    dts = np.clip(np.diff(t, append=t[-1] + (np.median(np.diff(t)) if len(t) > 1 else 1.0 / 60)),
                  0.0, MAX_SAMPLE_GAP)
    visits = []
    for ti, li, di in zip(t, lab, dts):
        c = ROI_CLASS.get(li)
        if c is None:                       # 'none' / 'invalid': skip, does not end a visit
            continue
        if visits and visits[-1]['cls'] == c and ti - visits[-1]['last'] <= MAX_VISIT_GAP:
            v = visits[-1]
            v['last'], v['end'], v['dur'] = ti, ti + di, v['dur'] + di
        else:
            visits.append(dict(cls=c, start=ti, last=ti, end=ti + di, dur=di))
    kept = [v for v in visits if v['dur'] >= MIN_VISIT_DUR]      # drop brief crossings
    merged = []
    for v in kept:                                               # re-join neighbours of the same kind
        if merged and merged[-1]['cls'] == v['cls'] and v['start'] - merged[-1]['last'] <= MAX_VISIT_GAP:
            m = merged[-1]
            m['last'], m['end'], m['dur'] = v['last'], v['end'], m['dur'] + v['dur']
        else:
            merged.append(dict(v))
    return merged


def analyse_lookbacks(samples, t_target_on, t_end):
    """Look-back measures for one trial.

    samples      : list of dicts with 't' (s from trial onset), 'roi'
    t_target_on  : time the target (or empty target position) appears
    t_end        : end of the trial

    FIRST TARGET LOOK = first visit to either target area that is still going on
    after the target onset (and lasts >= MIN_VISIT_DUR after it). Its onset is
    clipped to the target onset, so gaze that was already on the spot when the
    target appeared counts from that moment (flagged 'anticipatory').
    FIRST LOOK-BACK LATENCY = time from the onset of the first target look to the
    onset of the next look at the cue (face).
    LOOK-BACKS = number of times gaze went target -> cue after the first target look.
    """
    out = dict(first_target_look_onset_s=None, first_target_look_anticipatory=None,
               first_target_look_dur_s=None, first_lookback_latency_s=None,
               first_lookback_returned=None, n_target_looks=0, n_lookbacks=0)
    s = [x for x in samples if 0.0 <= x['t'] < t_end]
    if len(s) < 2:
        return out
    visits = build_visits([x['t'] for x in s], [x['roi'] for x in s])

    first_idx = None
    for i, v in enumerate(visits):
        if v['cls'] == 'target' and v['end'] - max(v['start'], t_target_on) >= MIN_VISIT_DUR:
            first_idx = i
            break
    if first_idx is None:                       # never looked at the target area
        return out

    v0 = visits[first_idx]
    look_on = max(v0['start'], t_target_on)
    out['first_target_look_onset_s'] = look_on
    out['first_target_look_anticipatory'] = int(v0['start'] < t_target_on)
    out['first_target_look_dur_s'] = v0['end'] - look_on

    # first return to the cue after the first target look
    back = next((v for v in visits[first_idx + 1:] if v['cls'] == 'cue'), None)
    out['first_lookback_returned'] = int(back is not None)
    if back is not None:
        out['first_lookback_latency_s'] = back['start'] - look_on

    # count target looks and target -> cue transitions
    came_from_target = False
    for v in visits[first_idx:]:
        if v['cls'] == 'target':
            out['n_target_looks'] += 1
            came_from_target = True
        elif came_from_target:
            out['n_lookbacks'] += 1
            came_from_target = False
    return out


def fmt(v, nd=5):
    """CSV-friendly value: floats rounded, None/NaN -> empty cell."""
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return '' if not np.isfinite(v) else round(float(v), nd)
    return v


def n_screens():
    try:
        import pyglet
        try:
            return len(pyglet.display.get_display().get_screens())
        except AttributeError:
            return len(pyglet.canvas.get_display().get_screens())
    except Exception:
        return 1


# =============================================================================
# 3. COLUMN LAYOUT OF THE OUTPUT FILES
# =============================================================================
TRIAL_COLS = (
    ['participant', 'session', 'date', 'trial_n', 'rep', 'condition', 'gaze_side',
     'gaze_img', 'obj_present', 'obj_location', 'target_side',
     'trial_onset_global_s', 'neutral_onset_s', 'gaze_cue_onset_s', 'target_onset_s',
     'trial_end_s', 'trial_ok', 'trial_note', 'n_samples', 'n_expected_samples', 'n_valid_samples', 'prop_valid']
    + ['%s_%s_%s' % (roi, ep, k) for roi in ROIS for ep in EPOCHS for k in ('dwell_s', 'n_looks')]
    + ['first_target_roi', 'first_target_latency_s', 'first_target_look_cued_side',
       'cued_side_dwell_with_target_s', 'uncued_side_dwell_with_target_s',
       # --- look-back measures (target -> cue) ---
       'first_target_look_onset_s', 'first_target_look_anticipatory', 'first_target_look_dur_s',
       'first_lookback_latency_s', 'first_lookback_returned', 'n_target_looks', 'n_lookbacks']
)
SAMPLE_COLS = ['participant', 'session', 'trial_n', 'condition', 'gaze_side', 'obj_present',
               'time_global_s', 'time_in_trial_s', 'phase',
               'left_x', 'left_y', 'left_valid', 'right_x', 'right_y', 'right_valid',
               'gaze_x', 'gaze_y', 'valid', 'left_pupil_mm', 'right_pupil_mm',
               'roi', 'tracker_status', 'device_time_s', 'delay_s']


# =============================================================================
# 4. MAIN EXPERIMENT
# =============================================================================
def main():
    this_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(this_dir)                       # so 'cueimg/...' paths resolve

    # ---- participant dialog ------------------------------------------------
    exp_info = {'participant': '', 'session': '001'}
    dlg = gui.DlgFromDict(exp_info, title=EXP_NAME, sortKeys=False)
    if not dlg.OK:
        core.quit()
    if not str(exp_info['participant']).strip():
        gui.warnDlg('Please enter a participant ID', 'Missing participant ID')
        core.quit()
    exp_info['participant'] = str(exp_info['participant']).strip().replace(' ', '_')
    exp_info['date'] = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    exp_info['expName'] = EXP_NAME
    exp_info['psychopyVersion'] = psychopy.__version__

    data_dir = os.path.join(this_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    stub = '%s_%s_%s' % (exp_info['participant'], EXP_NAME, exp_info['date'])
    stub_path = os.path.join(data_dir, stub)

    # ---- fail early if a stimulus file is missing --------------------------
    needed = {NEUTRAL_IMG} | {c['gaze_img'] for c in CONDITIONS}
    missing = [f for f in sorted(needed) if not os.path.isfile(os.path.join(this_dir, f))]
    if missing:
        gui.warnDlg('These image files were not found next to the script:\n\n' + '\n'.join(missing),
                    'Missing stimuli')
        core.quit()

    logging.LogFile(stub_path + '.log', level=logging.INFO)
    logging.console.setLevel(logging.WARNING)

    # ---- window ------------------------------------------------------------
    screen = SCREEN_NUM if SCREEN_NUM < n_screens() else 0
    mon = monitors.Monitor(MONITOR_NAME, width=SCREEN_WIDTH_CM, distance=SCREEN_DISTANCE_CM)
    mon.setSizePix(SCREEN_RES)
    win = visual.Window(size=SCREEN_RES, fullscr=True, screen=screen, winType='pyglet',
                        monitor=mon, color=[0, 0, 0], colorSpace='rgb', units='height',
                        blendMode='avg', useFBO=True, allowStencil=False, checkTiming=False)
    win.mouseVisible = False
    frame_rate = win.getActualFrameRate()
    exp_info['frameRate'] = frame_rate

    # ---- ioHub + eye tracker ----------------------------------------------
    if SIMULATE:
        io_config = {'eyetracker.hw.mouse.EyeTracker': {
            'name': 'tracker',
            'controls': {'move': [], 'blink': ('MIDDLE_BUTTON',), 'saccade_threshold': 0.5}}}
    else:
        # device key for the current psychopy-eyetracker-tobii plugin
        io_config = {'eyetracker.tobii.EyeTracker': {
            'name': 'tracker',
            'runtime_settings': {'sampling_rate': SAMPLING_RATE, 'track_eyes': 'BINOCULAR'}}}

    # experiment_code / session_code / datastore_name make ioHub write the raw
    # HDF5 file (Builder did NOT, because "Save hdf5 file" was unticked).
    io_server = iohub.launchHubServer(window=win, experiment_code=EXP_NAME,
                                      session_code=stub, datastore_name=stub_path, **io_config)
    tracker = io_server.getDevice('tracker')
    keyboard = io_server.getDevice('keyboard')     # ioHub keyboard (PsychoPy alert 4550)

    global_clock = core.Clock()
    io_server.syncClock(global_clock)              # eye samples now share this clock
    logging.setDefaultClock(global_clock)
    tracker.enableEventReporting()

    # ---- output files (opened now, written trial by trial) -----------------
    f_trials = open(stub_path + '_trials.csv', 'w', newline='', encoding='utf-8')
    f_samples = open(stub_path + '_samples.csv', 'w', newline='', encoding='utf-8')
    w_trials = csv.DictWriter(f_trials, fieldnames=TRIAL_COLS, extrasaction='ignore')
    w_samples = csv.DictWriter(f_samples, fieldnames=SAMPLE_COLS, extrasaction='ignore')
    w_trials.writeheader()
    w_samples.writeheader()

    meta = dict(exp_info=exp_info, simulate=SIMULATE, sampling_rate_hz=SAMPLING_RATE,
                screen=dict(res=SCREEN_RES, width_cm=SCREEN_WIDTH_CM, distance_cm=SCREEN_DISTANCE_CM,
                            screen_index=screen, measured_frame_rate=frame_rate),
                rois={k: dict(v, size=list(v['size']), pos=list(v['pos'])) for k, v in ROIS.items()},
                roi_margin=ROI_MARGIN, epochs=EPOCHS, validation=None,
                trials_completed=0, aborted=False, start=datetime.now().isoformat())

    # ---- stimuli -----------------------------------------------------------
    neutral = visual.ImageStim(win, image=NEUTRAL_IMG, pos=(0, 0), size=STIM_SIZE, name='neutral')
    gaze_cue = visual.ImageStim(win, image=CONDITIONS[0]['gaze_img'], pos=(0, 0),
                                size=STIM_SIZE, name='gaze_cue')
    target_obj = visual.ShapeStim(win, vertices='circle', size=TARGET_SIZE, pos=(0, 0),
                                  fillColor=(-1, -1, -1), lineColor=(-1, -1, -1),
                                  colorSpace='rgb', name='target_obj')
    roi_outlines = []
    if SHOW_ROI_OUTLINES:
        for r in ROIS.values():
            size = (r['size'][0] + 2 * ROI_MARGIN, r['size'][1] + 2 * ROI_MARGIN)
            cls = visual.Circle if r['shape'] == 'circle' else visual.Rect
            kw = dict(radius=size[0] / 2.0) if r['shape'] == 'circle' else dict(width=size[0], height=size[1])
            roi_outlines.append(cls(win, pos=r['pos'], lineColor='red', fillColor=None, lineWidth=2, **kw))
    gaze_dot = visual.Circle(win, radius=0.01, fillColor='yellow', lineColor=None)

    def get_pressed():
        """Key names pressed since the last call. Listens to BOTH the ioHub
        keyboard (global) AND the window's own keyboard events, so a key press
        is detected even if one of the two does not receive it."""
        names = []
        try:
            names += [e.key for e in keyboard.getKeys(etype=keyboard.KEY_PRESS)]
        except Exception:
            pass
        try:
            names += list(event.getKeys())
        except Exception:
            pass
        names = ['space' if n == ' ' else n for n in names]
        if DEBUG_KEYS and names:
            print('key pressed:', names)
        return names

    def clear_keys():
        try:
            keyboard.clearEvents()
        except Exception:
            pass
        event.clearEvents()

    def show_text(text, keys=('space',), wait=True):
        stim = visual.TextStim(win, text=text, height=0.05, wrapWidth=1.4,
                               color=(-1, -1, -1), colorSpace='rgb')
        stim.draw()
        win.flip()
        if not wait:
            return None
        clear_keys()
        while True:                      # keep flipping so the window stays responsive
            for name in get_pressed():
                if name == 'escape':
                    raise KeyboardInterrupt
                if name in keys:
                    return name
            stim.draw()
            win.flip()

    def check_escape():
        if 'escape' in get_pressed():
            raise KeyboardInterrupt

    def gaze_now():
        pos = tracker.getPosition()
        if isinstance(pos, (list, tuple, np.ndarray)) and len(pos) == 2:
            return float(pos[0]), float(pos[1])
        return None

    # ======================================================================
    try:
        # ---- calibration + validation (were DISABLED in the Builder file) ---
        if not SIMULATE and DO_CALIBRATION:
            while True:
                target = visual.TargetStim(win, name='calibrationTarget', radius=CAL_OUTER_RADIUS,
                                           fillColor='', borderColor='black', lineWidth=2.0,
                                           innerRadius=CAL_INNER_RADIUS, innerFillColor='green',
                                           innerBorderColor='black', innerLineWidth=2.0,
                                           colorSpace='rgb', units=None)
                calibration = EyetrackerCalibration(
                    win, tracker, target, units=None, colorSpace='rgb', progressMode='time',
                    targetDur=1.5, expandScale=1.5, targetLayout='FIVE_POINTS', randomisePos=True,
                    textColor=(-1, -1, -1), movementAnimation=True, targetDelay=1.0)
                calibration.run()
                keyboard.clearEvents()

                if DO_VALIDATION:
                    vtarget = visual.TargetStim(win, name='validationTarget', radius=CAL_OUTER_RADIUS,
                                                fillColor='', borderColor='black', lineWidth=2.0,
                                                innerRadius=CAL_INNER_RADIUS, innerFillColor='green',
                                                innerBorderColor='black', innerLineWidth=2.0,
                                                colorSpace='rgb', units=None)
                    validation = iohub.ValidationProcedure(
                        win, target=vtarget, gaze_cursor='green', positions='FIVE_POINTS',
                        randomize_positions=True, expand_scale=1.5, target_duration=1.5,
                        enable_position_animation=True, target_delay=1.0, progress_on_key=None,
                        text_color='auto', show_results_screen=True, save_results_screen=False,
                        color_space='rgb', unit_type=None)
                    validation.run()
                    keyboard.clearEvents()
                    try:
                        res = validation.getValidationResults()
                        meta['validation'] = {k: (float(res[k]) if k.endswith('_error') else
                                                  (bool(res[k]) if k == 'passed' else str(res[k])))
                                              for k in ('mean_error', 'min_error', 'max_error',
                                                        'passed', 'reporting_unit_type') if k in res}
                    except Exception as err:                      # results are a bonus
                        logging.warning('Could not read validation results: %s' % err)

                key = show_text('Calibration finished.\n\n'
                                'Press SPACE to continue\n'
                                'or R to calibrate again', keys=('space', 'r'))
                if key != 'r':
                    break

        # ---- welcome screen ------------------------------------------------
        # (the Builder text contained the literal characters "&#10;" instead of line breaks)
        show_text('Welcome to the Experiment!\n\n\nPress Space to Continue')

        # ---- start recording (stays on for the whole task) -----------------
        tracker.setRecordingState(True)
        tracker.enableEventReporting()
        core.wait(0.2)

        win.color = TRIAL_BG_COLOR                  # white background for trials + end screen
        win.flip()

        # ---- trial loop ----------------------------------------------------
        trials = build_trial_list(CONDITIONS, N_REPS)
        n_trials = len(trials)

        for trial_n, trial in enumerate(trials, start=1):
            gaze_cue.setImage(trial['gaze_img'])
            target_obj.setOpacity(float(trial['obj_present']))
            target_obj.setPos((trial['obj_location'], 0))

            tracker.getEvents()                         # drop samples from before this trial
            stamps = types.SimpleNamespace(trial_onset=None, neutral=None, gaze_cue=None,
                                           target=None, trial_end=None)
            samples = []

            def collect():
                for ev in tracker.getEvents(asType='dict'):
                    s = parse_sample(ev)
                    if s is not None:
                        samples.append(s)

            trial_clock = core.Clock()      # restarted at the real first flip (see below)
            first = True
            shown = dict(neutral=False, gaze_cue=False, target=False)
            try:
                tracker.sendMessage('TRIAL_%d_START cond=%s side=%s' % (trial_n, trial['condition'],
                                                                        trial['gaze_side']))
            except Exception:
                pass

            while True:
                # first frame is t = 0 by definition; later frames are timed from the
                # clock that was restarted on the real first flip
                t_flip = 0.0 if first else win.getFutureFlipTime(clock=trial_clock)
                if t_flip > TRIAL_DUR - FRAME_TOLERANCE:
                    break
                check_escape()

                if NEUTRAL_START - FRAME_TOLERANCE <= t_flip < NEUTRAL_END - FRAME_TOLERANCE:
                    neutral.draw()
                    if not shown['neutral']:
                        win.timeOnFlip(stamps, 'neutral')
                        shown['neutral'] = True
                if CUE_START - FRAME_TOLERANCE <= t_flip < CUE_END - FRAME_TOLERANCE:
                    gaze_cue.draw()
                    if not shown['gaze_cue']:
                        win.timeOnFlip(stamps, 'gaze_cue')
                        shown['gaze_cue'] = True
                if TARGET_START - FRAME_TOLERANCE <= t_flip < TARGET_END - FRAME_TOLERANCE:
                    target_obj.draw()
                    if not shown['target']:
                        win.timeOnFlip(stamps, 'target')
                        shown['target'] = True
                for o in roi_outlines:
                    o.draw()
                if SHOW_GAZE_DOT:
                    g = gaze_now()
                    if g is not None:
                        gaze_dot.pos = g
                        gaze_dot.draw()

                if first:
                    win.timeOnFlip(stamps, 'trial_onset')
                    win.callOnFlip(trial_clock.reset)       # t = 0 at the first flip
                    first = False
                win.flip()
                collect()

            win.timeOnFlip(stamps, 'trial_end')
            win.flip()                                  # blank screen between trials
            core.wait(0.05)
            collect()
            try:
                tracker.sendMessage('TRIAL_%d_END' % trial_n)
            except Exception:
                pass

            # ---- turn raw samples into rows + summary ---------------------
            onset = stamps.trial_onset
            for s in samples:
                s['t'] = s['t_global'] - onset
                s['roi'] = roi_label(s['gx'], s['gy'], s['valid'])
            base = dict(participant=exp_info['participant'], session=exp_info['session'],
                        date=exp_info['date'], trial_n=trial_n)
            for s in samples:
                w_samples.writerow({
                    **base, 'condition': trial['condition'], 'gaze_side': trial['gaze_side'],
                    'obj_present': trial['obj_present'],
                    'time_global_s': fmt(s['t_global'], 5), 'time_in_trial_s': fmt(s['t'], 5),
                    'phase': phase_label(s['t']),
                    'left_x': fmt(s['lx']), 'left_y': fmt(s['ly']), 'left_valid': int(s['lv']),
                    'right_x': fmt(s['rx']), 'right_y': fmt(s['ry']), 'right_valid': int(s['rv']),
                    'gaze_x': fmt(s['gx']), 'gaze_y': fmt(s['gy']), 'valid': int(s['valid']),
                    'left_pupil_mm': fmt(s['lpupil'], 3), 'right_pupil_mm': fmt(s['rpupil'], 3),
                    'roi': s['roi'], 'tracker_status': s['status'],
                    'device_time_s': fmt(s['device_time'], 5), 'delay_s': fmt(s['delay'], 5)})

            summary = analyse_trial(samples, trial)
            t_tgt = TARGET_START if stamps.target is None else stamps.target - onset
            summary.update(analyse_lookbacks(samples, t_tgt, TRIAL_DUR))
            problems = []
            if stamps.gaze_cue is None or stamps.target is None:
                problems.append('cue and/or target never displayed')
            if stamps.trial_end is None or not (TRIAL_DUR - 0.1 <= stamps.trial_end - onset <= TRIAL_DUR + 0.1):
                problems.append('trial length %s s (expected %.1f)' % (
                    'n/a' if stamps.trial_end is None else '%.2f' % (stamps.trial_end - onset), TRIAL_DUR))
            row = {**base, 'rep': trial['rep'], 'condition': trial['condition'],
                   'gaze_side': trial['gaze_side'], 'gaze_img': trial['gaze_img'],
                   'obj_present': trial['obj_present'], 'obj_location': trial['obj_location'],
                   'target_side': 'left' if trial['obj_location'] < 0 else 'right',
                   'trial_onset_global_s': onset,
                   'neutral_onset_s': None if stamps.neutral is None else stamps.neutral - onset,
                   'gaze_cue_onset_s': None if stamps.gaze_cue is None else stamps.gaze_cue - onset,
                   'target_onset_s': None if stamps.target is None else stamps.target - onset,
                   'trial_end_s': None if stamps.trial_end is None else stamps.trial_end - onset,
                   'trial_ok': int(not problems), 'trial_note': '; '.join(problems),
                   **summary}
            w_trials.writerow({k: fmt(v) for k, v in row.items()})
            f_trials.flush()                            # data are safe on disk after every trial
            f_samples.flush()
            meta['trials_completed'] = trial_n

        try:
            tracker.setRecordingState(False)        # trials are over: stop recording
        except Exception:
            pass
        try:
            show_text('All done. Thank you!\n\n\nPress Space Bar to Exit')
        except KeyboardInterrupt:                   # ESC here is also a normal exit
            pass

    except KeyboardInterrupt:
        meta['aborted'] = True
        print('Experiment stopped with ESC - data collected so far have been saved.')
    except Exception:
        meta['aborted'] = True
        raise
    finally:
        meta['end'] = datetime.now().isoformat()
        try:
            tracker.setRecordingState(False)
        except Exception:
            pass
        for f in (f_trials, f_samples):
            try:
                f.close()
            except Exception:
                pass
        with open(stub_path + '_meta.json', 'w', encoding='utf-8') as fm:
            json.dump(meta, fm, indent=2, default=str)
        try:
            io_server.quit()                            # closes + writes the .hdf5 file
        except Exception:
            pass
        win.close()
        print('Data saved in: %s' % data_dir)
        core.quit()


if __name__ == '__main__':
    main()
