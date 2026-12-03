"""FastAPI wrapper for verified Method 4 and historical HDF5 replay.
Run one Uvicorn worker. Prepared history and file manifests are held in memory until server restart or re-preparation.
"""
from pathlib import Path
from copy import deepcopy
from threading import Lock, Event, Thread
import time
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from method4 import predict_method4
from stream_inference import load_artifacts, infer_row
from online_features import OnlineFeatures
from replay import ReplayEvent
from gearphm.config import EXCLUDE_RUNS, MIN_FILE_SAMPLES, FILE_SECONDS
from gearphm.io_hdf5 import _run_dirs, read_lf_file

app = FastAPI(title="Gear Tooth Health Assessment API", version="1.4.0")
root = Path(__file__).resolve().parents[1]
bundle, config = load_artifacts(root / "models/v1.0.0")

@app.get('/health')
def health():
    return dict(status='healthy', model_version=config['version'], method=4,
                device='Jetson Orin Nano', features=len(bundle['features']))

@app.post('/predict')
def predict():
    with np.load(root / 'test_data/method4_reference.npz', allow_pickle=False) as ref:
        X, exp, run = ref['X'], ref['exp'], ref['run']
    start = time.perf_counter()
    result = predict_method4(X, exp, run, bundle, config)
    latency = (time.perf_counter() - start) * 1000
    return dict(model_version=config['version'], latency_ms=round(latency, 3),
        number_of_runs=len(X), results=[dict(gear=str(exp[i]), run=int(run[i]),
        gpr_prediction=float(result['regular'][i]), spall_votes=float(result['votes'][i]),
        jump_size=float(result['jump'][i]), secondary_spall=bool(result['second'][i]),
        prediction=float(result['predictions'][i])) for i in range(len(X))])

class PrepareRequest(BaseModel):
    exp: Literal['D', 'E', 'G'] = 'D'
    start_run: int = Field(default=4, ge=1)


class ReplayRequest(PrepareRequest):
    speed: float = Field(default=3000, ge=0, le=3600)
    max_files: int | None = Field(default=None, ge=1)


lock = Lock()
stop = Event()
records = []
prepared = None  # one immutable-by-convention snapshot per server
state = dict(status='idle', exp=None, files=0, run=None, file_number=0,
             completed_runs=0, predictions=0, skipped=0, error=None,
             session=0, commissioning=True, start_run=4, preparing_history=False,
             history_files=0, history_runs=0, indexed_files=0, indexed_runs=0,
             prepare_phase=None, prepared_exp=None, prepared_start_run=None,
             prepared_files=0)


def active():
    return state['status'] in ('preparing', 'running', 'stopping')


def make_event(exp, run, number, total, manifest, *, trigger):
    timestamp, path = manifest[number - 1]
    data, meta = read_lf_file(path)
    if (meta['n_samples'] < MIN_FILE_SAMPLES or pd.isna(meta['t_file'])
            or pd.Timestamp(meta['t_file']) != timestamp):
        raise RuntimeError(f'Prepared input changed: {path.name}. Prepare again.')
    return ReplayEvent(exp=exp, run=run, path=path, timestamp=timestamp,
                       file_number=number, total_files=total,
                       trigger=trigger, run_end=number == len(manifest),
                       data=data, meta={**meta, 'exp': exp, 'run': run})


def prepare_worker(req, dirs):
    global prepared
    try:
        features = OnlineFeatures(3)
        if list(features.features) != list(bundle['features']):
            raise ValueError('Feature schema differs from trained model')
        visible = []
        previous_timestamp = None
        history_files = 0
        history_runs = 0
        for run, directory in dirs:
            if stop.is_set():
                break
            if (req.exp, run) in EXCLUDE_RUNS:
                continue
            with lock:
                state.update(prepare_phase='indexing', run=run)
            manifest = []
            # Same eligibility and ordering rules as replay.replay_files.
            for path in sorted(directory.glob('*.hdf5')):
                if stop.is_set():
                    break
                data, meta = read_lf_file(path)
                if meta['n_samples'] >= MIN_FILE_SAMPLES and not pd.isna(meta['t_file']):
                    manifest.append((pd.Timestamp(meta['t_file']), path))
                del data
                with lock:
                    state['indexed_files'] += 1
            if stop.is_set():
                break
            manifest.sort(key=lambda item: (item[0], item[1].name))
            if manifest and previous_timestamp is not None and manifest[0][0] < previous_timestamp:
                raise ValueError('Run folders are not in chronological order; inspect timestamps')
            if manifest:
                previous_timestamp = manifest[-1][0]
            with lock:
                state['indexed_runs'] += 1
            if run >= req.start_run:
                if manifest:
                    visible.append((run, tuple(manifest)))
                continue
            with lock:
                state['prepare_phase'] = 'history'
            for number in range(1, len(manifest) + 1):
                if stop.is_set():
                    break
                event = make_event(req.exp, run, number, history_files + 1,
                                   manifest, trigger=False)
                update = features.consume(event)
                history_files += 1
                if update is not None and update.completed is not None:
                    history_runs += 1
                with lock:
                    state.update(history_files=history_files, history_runs=history_runs)
        with lock:
            if stop.is_set():
                state.update(status='stopped', preparing_history=False, prepare_phase=None)
                return
            if not visible or visible[0][0] != req.start_run:
                raise ValueError('Selected start run has no eligible files')
            if req.start_run > 1 and history_runs == 0:
                raise ValueError('No earlier completed runs available for a healthy reference')
            # No visible-run feature data or predictions have been computed.
            prepared = dict(exp=req.exp, start_run=req.start_run, features=features,
                            manifest=tuple(visible), history_files=history_files,
                            history_runs=history_runs)
            state.update(status='ready', run=None, preparing_history=False,
                         prepare_phase=None, commissioning=history_runs == 0,
                         prepared_exp=req.exp, prepared_start_run=req.start_run,
                         prepared_files=sum(len(m) for _, m in visible))
    except Exception as exc:
        with lock:
            state.update(status='error', error=str(exc), preparing_history=False, prepare_phase=None)


@app.post('/stream/prepare')
def prepare_replay(req: PrepareRequest):
    global prepared
    with lock:
        if active():
            raise HTTPException(409, 'Stop the current operation first')
        dirs = _run_dirs(req.exp)
        if not dirs:
            raise HTTPException(404, f'No extracted run folders for Gear {req.exp}')
        if req.start_run not in {r for r, _ in dirs}:
            raise HTTPException(400, f'Run {req.start_run} does not exist for Gear {req.exp}')
        stop.clear()
        prepared = None
        records.clear()
        state.update(status='preparing', exp=req.exp, start_run=req.start_run,
                     files=0, run=None, file_number=0, completed_runs=0,
                     predictions=0, skipped=0, error=None, session=state['session']+1,
                     commissioning=True, preparing_history=True, history_files=0,
                     history_runs=0, indexed_files=0, indexed_runs=0,
                     prepare_phase='indexing', prepared_exp=None,
                     prepared_start_run=None, prepared_files=0)
        Thread(target=prepare_worker, args=(req, dirs), daemon=True).start()
        return dict(state)


def worker(req, snapshot):
    try:
        features = deepcopy(snapshot['features'])
        visible_files = 0
        for run, manifest in snapshot['manifest']:
            for number in range(1, len(manifest) + 1):
                if stop.is_set():
                    break
                if req.max_files is not None and visible_files >= req.max_files:
                    break
                if visible_files and req.speed > 0 and stop.wait(FILE_SECONDS / req.speed):
                    break
                event = make_event(req.exp, run, number,
                                   snapshot['history_files'] + visible_files + 1,
                                   manifest, trigger=number % 3 == 0)
                visible_files += 1
                t0 = time.perf_counter()
                update = features.consume(event)
                feature_ms = (time.perf_counter() - t0) * 1000
                batch = []
                complete = False
                if update is not None:
                    rows = dict(update.rows)
                    if update.completed is not None:
                        rows['completed'] = update.completed
                        complete = True
                    batch = [infer_row(update, row, mode, bundle, config, feature_ms)
                             for mode, row in rows.items()]
                    event_ms = round((time.perf_counter() - t0) * 1000, 3)
                    for row in batch:
                        row['event_ms'] = event_ms
                with lock:
                    records.extend(batch)
                    state.update(files=visible_files, run=event.run, file_number=event.file_number)
                    state['completed_runs'] += int(complete)
                    state['commissioning'] = (state['history_runs'] + state['completed_runs']) == 0
                    state['predictions'] += sum(r['status'] == 'ok' for r in batch)
                    state['skipped'] += sum(r['status'] == 'skipped' for r in batch)
            if stop.is_set() or (req.max_files is not None and visible_files >= req.max_files):
                break
        with lock:
            state.update(status='stopped' if stop.is_set() else 'completed')
    except Exception as exc:
        with lock:
            state.update(status='error', error=str(exc))


@app.post('/stream/start')
def start_replay(req: ReplayRequest):
    with lock:
        if active():
            raise HTTPException(409, 'Stop the current operation first')
        if prepared is None or (prepared['exp'], prepared['start_run']) != (req.exp, req.start_run):
            raise HTTPException(409, 'Prepare the selected gear and start run first')
        stop.clear()
        records.clear()
        state.update(status='running', exp=req.exp, files=0, run=None, file_number=0,
                     completed_runs=0, predictions=0, skipped=0, error=None,
                     session=state['session']+1, commissioning=prepared['history_runs']==0,
                     start_run=req.start_run, preparing_history=False,
                     history_files=prepared['history_files'], history_runs=prepared['history_runs'])
        Thread(target=worker, args=(req, prepared), daemon=True).start()
        return dict(state)


@app.get('/stream/status')
def stream_status():
    with lock:
        return dict(state)


@app.get('/stream/results')
def stream_results(after: int = 0):
    if after < 0:
        raise HTTPException(400, 'after must be nonnegative')
    with lock:
        return dict(session=state['session'], next=len(records), results=records[after:])


@app.post('/stream/stop')
def stop_replay():
    with lock:
        if state['status'] in ('running', 'preparing'):
            stop.set()
            state['status'] = 'stopping'
        return dict(state)


@app.get('/', include_in_schema=False)
def dashboard():
    path = Path(__file__).with_name('dashboard.html')
    if not path.is_file():
        raise HTTPException(404, 'dashboard.html not found beside api.py')
    return FileResponse(path, media_type='text/html')
