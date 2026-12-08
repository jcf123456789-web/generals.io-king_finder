"""Local-only ONNX Runtime live inference server for the Generals.io King Finder browser extension.

Zero PyTorch dependency: runs purely on NumPy + ONNX Runtime (CPU) with ~12 ms (1x) / ~52 ms (4x D4 TTA) latency.
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import sys
from threading import Lock
from time import monotonic

import numpy as np
import onnxruntime as ort

SERVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVER_DIR.parent
sys.path.insert(0, str(SERVER_DIR))

from online_inputs import OnlineInputs  # noqa: E402

D4_FAST4 = ((0, 0), (1, 1), (2, 0), (3, 1))
DEFAULT_TEMPERATURE = 1.10
AUTO_TTA_MAX_EVENTS = 96
MAX_HISTORY_BATCH = 16


class LiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def validate_observation(view):
    h, w, tick = (view.get(key) for key in ('height', 'width', 'tick'))
    if any(type(value) is not int for value in (h, w, tick)) or not (1 <= h <= 23 and 1 <= w <= 23 and 0 <= tick <= 50000):
        raise ValueError('不支持的地图尺寸或 tick。')
    tiles = view.get('tiles')
    if view.get('player') != 0 or not isinstance(tiles, list) or len(tiles) != h * w:
        raise ValueError('视角或棋盘不完整。')
    for cell in tiles:
        if cell.get('visible') is False:
            if cell.get('type') not in ('fog', 'obstacle') or cell.get('owner') is not None or cell.get('army') is not None:
                raise ValueError('迷雾格包含额外信息。')
        elif (
            cell.get('visible') is not True
            or cell.get('type') not in ('plain', 'city', 'general', 'mountain')
            or cell.get('owner') not in (-1, 0, 1)
            or type(cell.get('army')) is not int
            or not 0 <= cell['army'] <= 10**8
        ):
            raise ValueError('可见格不完整。')
    scores = view.get('scores', [])
    if not isinstance(scores, list) or [s.get('player') for s in scores] != [0, 1]:
        raise ValueError('需要双方计分板。')
    for score in scores:
        if any(type(score.get(key)) is not int for key in ('army', 'land')) or not (0 <= score['land'] <= h * w and 0 <= score['army'] <= 10**8):
            raise ValueError('计分板数值不完整。')


def resolve_default_model():
    env_model = os.environ.get('GENERALS_ONNX_MODEL')
    if env_model:
        return Path(env_model)
    return REPO_ROOT / 'models' / 'best_routeA_fogobs_v2_ema.onnx'


def d4_transform_xy(x, y, h, w, k, f):
    k, f = k % 4, f % 2
    if k == 0:
        h1, w1, y1, x1 = h, w, y, x
    elif k == 1:
        h1, w1, y1, x1 = w, h, (w - 1) - x, y
    elif k == 2:
        h1, w1, y1, x1 = h, w, (h - 1) - y, (w - 1) - x
    else:
        h1, w1, y1, x1 = w, h, x, (h - 1) - y
    x2 = (w1 - 1) - x1 if f == 1 else x1
    return x2, y1, h1, w1


def d4_transform_grid(arr, k, f):
    k, f = k % 4, f % 2
    out = arr if k == 0 else np.rot90(arr, k=k, axes=(1, 2))
    if f == 1:
        out = out[:, :, ::-1, ...]
    return np.ascontiguousarray(out)


def d4_inverse_prob(prob, k, f):
    k, f = k % 4, f % 2
    out = prob[:, ::-1] if f == 1 else prob
    inv_k = (4 - k) % 4
    if inv_k:
        out = np.rot90(out, k=inv_k, axes=(0, 1))
    return np.ascontiguousarray(out)


def d4_transform_batch(batch, k, f):
    if k == 0 and f == 0:
        return batch
    maps_np = batch['maps']
    h, w = maps_np.shape[1], maps_np.shape[2]
    maps_t = d4_transform_grid(maps_np, k, f)
    glob_t = batch['global'].copy()
    if k in (1, 3):
        glob_t[:, 5], glob_t[:, 6] = glob_t[:, 6].copy(), glob_t[:, 5].copy()
    meta_np = batch['meta'].copy()
    local_np = batch['local']
    valid_np = batch['local_valid']
    if len(meta_np):
        nx, ny, _, _ = d4_transform_xy(meta_np[:, 2].copy(), meta_np[:, 3].copy(), h, w, k, f)
        meta_np[:, 2] = nx
        meta_np[:, 3] = ny
        local_t = d4_transform_grid(local_np, k, f)
        valid_t = d4_transform_grid(valid_np, k, f)
    else:
        local_t, valid_t = local_np, valid_np
    return {
        'maps': maps_t,
        'global': glob_t,
        'meta': meta_np,
        'local': local_t,
        'local_valid': valid_t,
        'query_ticks': batch['query_ticks'],
    }


def _softmax_2d(logits_1d, h, w, temperature):
    x = logits_1d.astype(np.float32, copy=False)
    if temperature != 1.0:
        x = x / np.float32(temperature)
    m = np.max(x)
    ex = np.exp(x - m)
    ex = np.where(np.isfinite(x), ex, 0.0)
    return (ex / ex.sum()).reshape(h, w).astype(np.float32, copy=False)


class LivePredictor:
    def __init__(self, model_path: Path, model_name='Route A FogObs v2 EMA', default_temperature=DEFAULT_TEMPERATURE, fog_obstacle=True, threads=2):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f'找不到 ONNX 模型文件: {model_path}')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.ort_session = ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
        self.model_path = str(model_path.resolve())
        self.model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.model_name = model_name
        self.step = 22920
        self.epoch = 3
        self.backend = 'onnxruntime'
        self.use_fog_obstacle = bool(fog_obstacle)
        self.default_temperature = float(default_temperature)
        self.streams = {}

    def _infer_single(self, batch, temperature):
        maps = batch['maps']
        h, w = maps.shape[1], maps.shape[2]
        glob = batch['global']
        meta = batch['meta']
        local = batch['local']
        valid = batch['local_valid']
        qtick = batch['query_ticks'].astype(np.int64, copy=False)
        if len(meta) == 0:
            meta = np.array([[int(qtick[0]) + 1, 0, 0, 0]], dtype=np.int64)
            local = np.tile(np.array([1.0, 0.0, -1.0, -1.0], np.float32), (1, 5, 5, 1))
            valid = np.zeros((1, 5, 5), dtype=bool)
        logits = self.ort_session.run(
            ['logits'],
            {'maps': maps, 'global_feat': glob, 'meta': meta, 'local': local, 'local_valid': valid, 'query_tick': qtick},
        )[0][0]
        return _softmax_2d(logits, h, w, temperature)

    def update(self, stream_id, view, infer_mode='auto', history=()):
        if not isinstance(history, (list, tuple)) or len(history) > MAX_HISTORY_BATCH:
            raise ValueError(f'每次最多补传 {MAX_HISTORY_BATCH} 帧历史。')
        frames = [*history, view]
        for frame in frames:
            validate_observation(frame)
        identity = tuple(view[key] for key in ('height', 'width', 'player'))
        if any(tuple(frame[key] for key in ('height', 'width', 'player')) != identity for frame in frames):
            raise ValueError('历史与当前局面不属于同一视角。')
        if any(a['tick'] >= b['tick'] for a, b in zip(frames, frames[1:])):
            raise ValueError('历史帧必须按 tick 严格递增。')
        if infer_mode not in ('auto', 'cal1x', 'raw1x', 'tta4'):
            infer_mode = 'auto'

        now = monotonic()
        self.streams = {key: value for key, value in self.streams.items() if now - value['updated'] < 900}
        if stream_id not in self.streams:
            if len(self.streams) >= 8:
                del self.streams[min(self.streams, key=lambda key: self.streams[key]['updated'])]
            self.streams[stream_id] = {
                'input': OnlineInputs(allow_gaps=True, infer_actions=True, fog_obstacle=self.use_fog_obstacle),
                'updated': now,
                'result': None,
                'mode': infer_mode,
            }
        stream = self.streams[stream_id]
        inputs = stream['input']
        stream['updated'] = now
        last_tick = inputs.ticks[-1] if inputs.ticks else -1
        if view['tick'] < last_tick:
            raise ValueError('实时对局帧早于已处理帧。')
        if stream['result'] is not None and view['tick'] == stream['result']['tick'] and stream.get('mode') == infer_mode:
            return stream['result']

        for frame in frames:
            if frame['tick'] > last_tick:
                inputs.append(frame)

        board = inputs.maps[-1]
        h, w = board.shape[:2]
        known = np.argwhere((board[..., 1] > 0) & (board[..., 2] == 7))
        used_tta = 1
        used_temp = 1.0
        if len(known):
            probs = np.zeros((h, w), np.float32)
            probs[tuple(known[0])] = 1.0
        elif (board[..., 1] == 0).any():
            batch = inputs.batch_numpy(latest_only=True)
            for key in ('meta', 'local', 'local_valid'):
                batch[key] = batch[key][-1024:]
            n_ev = len(batch['meta'])
            if infer_mode == 'raw1x':
                folds, used_temp = ((0, 0),), 1.0
            elif infer_mode == 'cal1x':
                folds, used_temp = ((0, 0),), self.default_temperature
            elif infer_mode == 'tta4':
                folds, used_temp = D4_FAST4, 1.0
            else:
                if n_ev <= AUTO_TTA_MAX_EVENTS:
                    folds, used_temp = D4_FAST4, self.default_temperature
                else:
                    folds, used_temp = ((0, 0),), self.default_temperature
            used_tta = len(folds)
            if used_tta == 1:
                probs = self._infer_single(batch, used_temp)
            else:
                acc = np.zeros((h, w), np.float64)
                for k, f in folds:
                    tb = d4_transform_batch(batch, k, f)
                    pf = self._infer_single(tb, used_temp)
                    acc += d4_inverse_prob(pf, k, f)
                probs = (acc / used_tta).astype(np.float32)
        else:
            probs = None

        if probs is not None and (not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1.0, atol=1e-4)):
            raise ValueError('当前没有隐藏王位候选格。')

        entropy = None
        if probs is not None:
            nz = probs[probs > 1e-12]
            entropy = float(-(nz * np.log2(nz)).sum()) if len(nz) else 0.0

        result = {
            'tick': view['tick'],
            'height': h,
            'width': w,
            'probabilities': None if probs is None else probs.ravel().tolist(),
            'known': bool(len(known)),
            'model_step': self.step,
            'model_name': self.model_name,
            'infer_tta': used_tta,
            'infer_temperature': used_temp,
            'entropy_bits': entropy,
            'history_events': len(inputs.meta[-1024:]),
            'inferred_moves': dict(inputs.action_counts),
            'last_actions': inputs.last_actions,
            'skipped_ticks': inputs.skipped_ticks,
        }
        stream['result'] = result
        stream['mode'] = infer_mode
        inputs.maps[:] = inputs.maps[-1:]
        inputs.globals[:] = inputs.globals[-1:]
        inputs.ticks[:] = inputs.ticks[-1:]
        for entries in (inputs.meta, inputs.local, inputs.valid):
            del entries[:-1024]
        return result


def main():
    parser = argparse.ArgumentParser(description='Generals.io King Finder Local ONNX Server')
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--model', type=Path, default=resolve_default_model())
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--temperature', type=float, default=DEFAULT_TEMPERATURE)
    args = parser.parse_args()

    predictor = LivePredictor(args.model, default_temperature=args.temperature, threads=args.threads)
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            body = json.dumps(data, ensure_ascii=True, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                self.send_json(200, {
                    'model_step': predictor.step,
                    'model_name': predictor.model_name,
                    'epoch': predictor.epoch,
                    'checkpoint': Path(predictor.model_path).name,
                    'backend': predictor.backend,
                    'fog_obstacle': predictor.use_fog_obstacle,
                    'default_temperature': predictor.default_temperature,
                    'sha256': predictor.model_sha256,
                    'history_batch': MAX_HISTORY_BATCH,
                })
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in ('/predict', '/replay'):
                self.send_error(404)
                return
            origin = self.headers.get('Origin', '')
            if (origin and not re.fullmatch(r'chrome-extension://[a-p]{32}', origin)) or self.headers.get_content_type() != 'application/json':
                self.send_json(415, {'error': '请使用实时找王浏览器扩展。'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= (MAX_HISTORY_BATCH + 1) * 96 * 1024:
                    raise ValueError('局面数据太大或为空。')
                self.connection.settimeout(8)
                request = json.loads(self.rfile.read(length))
                if self.path == '/replay':
                    raise ValueError('轻量独立版暂未内置离线回放服务器，请在 1v1 实时对局中使用。')
                stream_id = request['stream']
                if not re.fullmatch(r'[a-f0-9-]{36}', stream_id):
                    raise ValueError('视角会话编号不合法。')
                with lock:
                    result = predictor.update(
                        stream_id,
                        request['view'],
                        infer_mode=request.get('mode', 'auto'),
                        history=request.get('history', ()),
                    )
            except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
                self.send_json(422, {'error': str(error)})
                return
            self.send_json(200, result)

        def log_message(self, *args):
            pass

    server = LiveHTTPServer(('127.0.0.1', args.port), Handler)
    print(
        f'{predictor.model_name} (backend={predictor.backend}, fog_obs={predictor.use_fog_obstacle}, '
        f'T={predictor.default_temperature}) ready at http://127.0.0.1:{args.port} [{predictor.model_path}]',
        flush=True,
    )
    server.serve_forever()


if __name__ == '__main__':
    main()
