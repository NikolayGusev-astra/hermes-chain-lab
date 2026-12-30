"""Offline KV accounting for Chain Lab paired event logs. No prompt text exported."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


STAGES = ('tool', 'main', 'summary', 'merge', 'quiz')


def metrics(rows):
    prompt = cached = known = 0
    for row in rows:
        p, c = row['prompt'], row.get('cached')
        if type(p) is not int or p < 0:
            raise ValueError('invalid prompt token count')
        prompt += p
        if c is None:
            continue
        if type(c) is not int or not 0 <= c <= p:
            raise ValueError('invalid cached token count')
        cached += c
        known += 1
    complete = known == len(rows) and known > 0
    return dict(requests=len(rows), known=known, prompt=prompt,
                cached=cached if complete else None,
                fresh=prompt - cached if complete else None,
                reuse_pct=100 * cached / prompt if complete and prompt else None)


def report(events, dispatch=None):
    arms = defaultdict(list)
    seen = set()
    for row in events:
        uid = row['uid']
        if not uid or uid in seen or row['stage'] not in STAGES:
            raise ValueError('missing or duplicate uid, or unknown stage')
        seen.add(uid)
        arms[row['arm']].append(row)
    if not arms:
        raise ValueError('empty event log')
    result = {}
    for arm, rows in arms.items():
        work = [r for r in rows if r['stage'] != 'quiz']
        totals = metrics(work)
        rounds = {r['n'] for r in work}
        complete = all({r['n'] for r in work if r['stage'] == stage} == rounds
                       for stage in ('main', 'tool', 'summary'))
        totals['rounds'] = len(rounds)
        totals['fresh_per_round'] = (totals['fresh'] / len(rounds)
                                     if complete and rounds and totals['fresh'] is not None else None)
        result[arm] = {'all': metrics(rows), 'work': totals}
        for stage in STAGES:
            result[arm][stage] = metrics([r for r in rows if r['stage'] == stage])
    if dispatch is not None:
        sent = {}
        for r in dispatch:
            if not r['uid'] or r['uid'] in sent or r['stage'] not in STAGES:
                raise ValueError('invalid dispatch')
            sent[r['uid']] = (r['arm'], r['n'], r['stage'])
        for arm, rows in arms.items():
            for r in rows:
                if sent.pop(r['uid'], None) != (arm, r['n'], r['stage']):
                    raise ValueError('event does not match dispatch')
            for key, group in result[arm].items():
                missing = sum(a == arm and (key in ('all', stage) or
                              (key == 'work' and stage != 'quiz'))
                              for a, _, stage in sent.values())
                group['missing_responses'] = missing
                if missing and key == 'work':
                    group['fresh_per_round'] = None
        if any(a not in arms for a, _, _ in sent.values()):
            raise ValueError('arm without responses')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events', type=Path)
    args = parser.parse_args()
    path = args.events.with_name('dispatch.jsonl')
    dispatch = map(json.loads, path.read_text().splitlines()) if path.exists() else None
    with args.events.open(encoding='utf-8') as stream:
        print(json.dumps(report(map(json.loads, stream), dispatch), indent=2))
