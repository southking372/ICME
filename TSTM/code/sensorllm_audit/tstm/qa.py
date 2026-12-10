"""Programmatic single-channel trend QA; numerical truth is never paraphrased by an LLM.

Adjacent-sample sign segmentation is explicit here: the paper describes trends but
does not fully specify a numerical stable threshold. Default epsilon=0 preserves
all observed changes; nonzero tolerance is an optional, logged adaptation.
Missing intervals are excluded rather than labelled stable or interpolated.
"""
import json
from pathlib import Path
import numpy as np
from .data import instance_normalize


def trend_segments(values, start=0.0, sample_rate=10.0, epsilon=0.0):
    x = np.asarray(values, dtype=float).ravel()
    if sample_rate <= 0 or epsilon < 0:
        raise ValueError('invalid sample rate or epsilon')
    valid = np.isfinite(x[:-1]) & np.isfinite(x[1:])
    delta = np.diff(x)
    signs = np.where(delta > epsilon, 1, np.where(delta < -epsilon, -1, 0))
    segments = []
    for i, sign in enumerate(signs):
        if not valid[i]:
            continue
        name = {-1: 'decreasing', 0: 'stable', 1: 'increasing'}[int(sign)]
        a, b = start + i / sample_rate, start + (i + 1) / sample_rate
        if segments and segments[-1]['trend'] == name and abs(segments[-1]['end'] - a) < 1e-8:
            segments[-1]['end'] = b
        else:
            segments.append({'start': a, 'end': b, 'trend': name})
    return segments


def _choose(templates, key, default, rng, **kwargs):
    variants = templates.get(key, [default]) if templates else [default]
    return variants[int(rng.integers(len(variants)))].format(**kwargs)


def make_qa(values, channel, start=0.0, sample_rate=10.0, rng=None,
            templates=None, task='analysis', epsilon=0.0):
    rng = np.random.default_rng(42) if rng is None else rng
    x = np.asarray(values).ravel()
    segments = trend_segments(x, start, sample_rate, epsilon)
    if not segments:
        return None
    end = start + (len(x) - 1) / sample_rate
    context = dict(channel=channel.replace('_', ' '), start=f'{start:.2f} seconds',
                   end=f'{end:.2f} seconds', sample_rate=f'{sample_rate:g}', n_points=len(x))
    question = _choose(templates, 'trend_questions' if task == 'analysis' else 'summary_questions',
                       'Describe the trend changes in {channel} from {start} to {end}.'
                       if task == 'analysis' else
                       'Summarize the trend distribution in {channel} from {start} to {end}.',
                       rng, **context)
    counts = {t: sum(s['trend'] == t for s in segments) for t in ('increasing', 'decreasing', 'stable')}
    durations = {t: sum(s['end'] - s['start'] for s in segments if s['trend'] == t) for t in counts}
    trend_types = sum(count > 0 for count in counts.values())
    changes = sum(abs(previous['end'] - current['start']) < 1e-8
                  and previous['trend'] != current['trend']
                  for previous, current in zip(segments, segments[1:]))
    # Overall is endpoint change, only defined when both endpoints are observed.
    overall = 'unavailable'
    if np.isfinite(x[0]) and np.isfinite(x[-1]):
        overall = 'increasing' if x[-1] - x[0] > epsilon else 'decreasing' if x[-1] - x[0] < -epsilon else 'stable'
    if task == 'analysis':
        answer = ' '.join(_choose(templates, 'trend_segments',
                         '{start}-{end}: {trend}.', rng,
                         start=f"{s['start']:.2f} seconds", end=f"{s['end']:.2f} seconds", trend=s['trend']) for s in segments)
        answer += ' ' + ' '.join(_choose(templates, 'trend_counts',
                                         '{trend}: {count} intervals.', rng, trend=t, count=counts[t]) for t in counts)
    elif task == 'summary':
        answer = _choose(templates, 'summary_intro', 'Summary for {channel}:', rng, **context)
        answer += f' There are {trend_types} trend types and {changes} trend changes.'
        answer += ' ' + ' '.join(_choose(templates, 'trend_counts', '{trend}: {count} intervals.',
                                          rng, trend=t, count=counts[t]) for t in counts)
        answer += ' ' + ' '.join(_choose(templates, 'summary_durations', '{trend}: {duration}.',
                                          rng, trend=t, duration=f'{durations[t]:.2f} seconds') for t in counts)
        answer += ' ' + _choose(templates, 'summary_overall', 'Overall trend: {trend}.', rng, trend=overall)
    else:
        raise ValueError('unknown QA task')
    if not np.isfinite(x).all():
        answer += ' Missing observations are excluded; trends across gaps are unknown.'
    return {'question': question, 'answer': answer, 'segments': segments,
            'counts': counts, 'durations': durations, 'overall': overall, 'task': task,
            'trend_types': trend_types, 'trend_changes': changes}


def iter_alignment(clips, seed=42, min_points=5, max_points=50, templates=None,
                   epsilon=0.0):
    """Two QA types per random nonoverlapping segment, no test-split filtering implicit.

    Training must pass only train clips. This also permits deterministic val QA.
    Segments with missing observations are skipped to prevent invented trends.
    """
    if not 2 <= min_points <= max_points:
        raise ValueError('require 2 <= min_points <= max_points')
    if templates is None:
        path = Path(__file__).with_name('templates.json')
        templates = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
    rng = np.random.default_rng(seed)
    for clip in clips:
        for channel_index in range(clip['values'].shape[1]):
            start = 0
            while len(clip['values']) - start >= min_points:
                length = int(rng.integers(min_points, min(max_points, len(clip['values']) - start) + 1))
                stop = start + length
                values = clip['values'][start:stop, channel_index:channel_index + 1]
                valid = clip['valid'][start:stop, channel_index:channel_index + 1] & np.isfinite(values)
                if valid.all():
                    normalized, _, _ = instance_normalize(values, valid)
                    channel = clip.get('channels', [f'channel_{i}' for i in range(clip['values'].shape[1])])[channel_index]
                    for task in ('analysis', 'summary'):
                        qa = make_qa(normalized, channel, start / 10, rng=rng,
                                     templates=templates, task=task, epsilon=epsilon)
                        if qa:
                            yield {**qa, 'values': values, 'valid': valid,
                                   'channel_indices': [channel_index], 'clip_id': clip['id'],
                                   'start': start / 10, 'end': (stop - 1) / 10}
                start = stop
