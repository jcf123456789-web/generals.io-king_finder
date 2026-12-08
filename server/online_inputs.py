"""Causal live observations -> Map/Event/Global NumPy inputs (zero PyTorch dependency).

No labels, full board state, map seed, or opponent actions are accepted.
"""
from __future__ import annotations

import numpy as np


def natural_income(tile, tick):
    if tile['owner'] not in (0, 1):
        return 0
    return int(tick % 50 == 0) + int(tick % 2 == 0 and tile['type'] in ('general', 'city'))


def observed_differences(previous, current):
    tick = current['tick']
    if tick != previous['tick'] + 1:
        return {}
    return {
        i: new['army'] - natural_income(new, tick) - old['army']
        for i, (old, new) in enumerate(zip(previous['tiles'], current['tiles']))
        if old['visible'] and new['visible'] and old['type'] != 'mountain' and new['type'] != 'mountain'
    }


def infer_visible_moves(previous, current, differences, known_own=None):
    """Recover unique adjacent friendly transfers or neutral captures from two observations."""
    width, height, player = (current[k] for k in ('width', 'height', 'player'))
    before, after = previous['tiles'], current['tiles']
    blocked = {known_own['from'], known_own['to']} if known_own and known_own.get('kind') == 'move' else set()
    matches = {0: [], 1: []}
    for source, delta in differences.items():
        side = before[source]['owner']
        army = before[source]['army']
        if source in blocked or side not in (0, 1) or after[source]['owner'] != side or delta >= 0 or army < 2:
            continue
        moved = -delta
        split = [half for half, amount in [(False, army - 1), (True, army // 2)] if amount == moved]
        if not split:
            continue
        y, x = divmod(source, width)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            r, c = y + dy, x + dx
            if not (0 <= r < height and 0 <= c < width):
                continue
            target = r * width + c
            if target in blocked or target not in differences or after[target]['owner'] != side:
                continue
            old_owner = before[target]['owner']
            if old_owner not in (side, -1):
                continue
            charge = 2 * before[target]['army'] if old_owner == -1 else 0
            if differences[target] + charge == moved:
                matches[side].append({
                    'kind': 'move',
                    'from': source,
                    'to': target,
                    'army': moved,
                    'half': split[0] if len(split) == 1 else None,
                })
    own, en = (matches[p][0] if len(matches[p]) == 1 else None for p in (player, 1 - player))
    if own and en and {own['from'], own['to']} & {en['from'], en['to']}:
        return None, None
    return own, en


class OnlineInputs:
    def __init__(self, *, allow_gaps=False, infer_actions=False, fog_obstacle=True):
        self.allow_gaps = allow_gaps
        self.infer_actions = infer_actions
        self.fog_obstacle = bool(fog_obstacle)
        self.ticks = []
        self.previous = None
        self.maps, self.globals, self.meta, self.local, self.valid = [], [], [], [], []
        self.last_actions = {'own': None, 'enemy': None}
        self.action_counts = {'own': 0, 'enemy': 0}
        self.skipped_ticks = 0

    def append(self, view, own_previous_action=None):
        h, w, player, tick = (view[k] for k in ('height', 'width', 'player', 'tick'))
        if not (1 <= h <= 23 and 1 <= w <= 23) or len(view['tiles']) != h * w:
            raise ValueError('Invalid live board dimensions')
        if self.allow_gaps and self.ticks and tick <= self.ticks[-1]:
            raise ValueError('Live ticks must increase')
        if not self.allow_gaps and tick != len(self.maps):
            raise ValueError(f'Expected contiguous tick {len(self.maps)}, got {tick}')
        if self.previous and any(view[k] != self.previous[k] for k in ('height', 'width', 'player')):
            raise ValueError('A live stream cannot change viewpoint or board size')

        m = np.tile(np.array([1, 0, -1, -1], np.float32), (h, w, 1))
        if self.maps:
            m[..., :3] = self.maps[-1][..., :3]
            m[..., 1] = np.minimum(m[..., 1], 1)

        for i, t in enumerate(view['tiles']):
            r, c = divmod(i, w)
            if not t['visible']:
                if self.fog_obstacle and m[r, c, 1] == 0:
                    m[r, c, 0] = 1.0 if t.get('type') == 'obstacle' else 0.0
                continue
            if t['type'] == 'mountain':
                code = -1
            elif t['type'] == 'general':
                code = 0 if t['owner'] == player else 7
            elif t['type'] == 'city':
                code = 5 if t['owner'] == player else 6 if t['owner'] == 1 - player else 4
            else:
                code = 1 if t['owner'] == player else 2 if t['owner'] == 1 - player else 3
            m[r, c] = [int(code in (-1, 0, 1, 5)), 2, code, t['army'] if code >= 0 else -1]

        own = next(s for s in view['scores'] if s['player'] == player)
        enemy = next(s for s in view['scores'] if s['player'] == 1 - player)
        g = np.array([
            tick / 500,
            own['land'] / 529,
            np.log1p(own['army'] / 529),
            enemy['land'] / 529,
            np.log1p(enemy['army'] / 529),
            h / 23,
            w / 23,
        ], np.float32)

        self.maps.append(m)
        self.globals.append(g)
        self.ticks.append(tick)
        self.last_actions = {'own': None, 'enemy': None}
        if self.previous:
            self.skipped_ticks += max(0, tick - self.previous['tick'] - 1)

        if self.previous and tick == self.previous['tick'] + 1:
            differences = observed_differences(self.previous, view)
            enemy_action = None
            if self.infer_actions:
                inferred_own, enemy_action = infer_visible_moves(self.previous, view, differences, own_previous_action)
                own_previous_action = own_previous_action or inferred_own
                self.last_actions = {'own': own_previous_action, 'enemy': enemy_action}
                for side, action in self.last_actions.items():
                    self.action_counts[side] += int(bool(action and action['kind'] == 'move'))
            excluded = set()
            if own_previous_action and own_previous_action['kind'] == 'move':
                source, target = own_previous_action['from'], own_previous_action['to']
                if not (0 <= source < h * w and 0 <= target < h * w):
                    raise ValueError('Own action outside map')
                excluded.update((source, target))
                center = target if view['tiles'][target]['owner'] == player else source
                self._event(tick, 0, center, m)
            if enemy_action:
                self._event(tick, 1, enemy_action['to'], m)
            else:
                changes = []
                for i, delta in differences.items():
                    old, new = self.previous['tiles'][i], view['tiles'][i]
                    if i in excluded:
                        continue
                    if self.infer_actions and 1 - player not in (old['owner'], new['owner']):
                        continue
                    if old['owner'] != new['owner'] or delta != 0:
                        changes.append((int(old['owner'] != new['owner']), abs(delta), -i, i))
                if changes:
                    self._event(tick, 1, max(changes)[-1], m)

        self.previous = view
        return m

    def _event(self, tick, kind, index, m):
        h, w = m.shape[:2]
        y, x = divmod(index, w)
        yy, xx = np.mgrid[y - 2:y + 3, x - 2:x + 3]
        valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        local = np.where(valid[..., None], m[yy.clip(0, h - 1), xx.clip(0, w - 1)], np.array([1, 0, -1, -1], np.float32))
        self.meta.append([tick, kind, x, y])
        self.local.append(local)
        self.valid.append(valid)

    def batch_numpy(self, *, latest_only=False):
        n = len(self.meta)
        start = -1 if latest_only else 0
        out = {
            'maps': np.stack(self.maps[start:]).astype(np.float32, copy=False),
            'global': np.stack(self.globals[start:]).astype(np.float32, copy=False),
            'meta': np.asarray(self.meta, np.int64).reshape(n, 4),
            'local': np.asarray(self.local, np.float32).reshape(n, 5, 5, 4),
            'local_valid': np.asarray(self.valid, bool).reshape(n, 5, 5),
            'query_ticks': np.asarray(self.ticks[start:], np.int64),
        }
        return out
