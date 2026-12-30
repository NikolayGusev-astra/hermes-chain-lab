"""Paired prefix-reuse probe. Transport is injected; no credentials on disk."""
import json
import time
import uuid


def measure(client, model, session, messages):
    timestamp = time.time()
    start = time.monotonic()
    first = None
    usage = {}
    finish = None
    parts = []
    done = False
    headers = {'X-Mux-Session': session, 'X-Mux-Client': 'chain-' + uuid.uuid4().hex}
    body = dict(model=model, messages=messages, temperature=0, stream=True,
                stream_options={'include_usage': True})
    with client.stream('POST', 'chat/completions', headers=headers, json=body) as response:
        response.raise_for_status()
        ids = {k: v for k, v in response.headers.items()
               if k.lower() in ('x-mux-request-id', 'x-request-id', 'x-mux-backend', 'x-mux-backend-id')}
        for line in response.iter_lines():
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                done = True
                break
            row = json.loads(payload)
            if 'error' in row:
                raise RuntimeError('stream error')
            if row.get('id'):
                ids.setdefault('completion', row['id'])
            usage = row.get('usage') or usage
            for choice in row.get('choices') or []:
                text = choice.get('delta', {}).get('content') or ''
                if text and first is None:
                    first = time.monotonic() - start
                parts.append(text)
                finish = choice.get('finish_reason') or finish
    prompt = usage.get('prompt_tokens')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if cached is None:
        cached = usage.get('prompt_cache_hit_tokens')
    if cached is not None and not 0 <= cached <= prompt:
        raise ValueError('inconsistent cached token count')
    return dict(ids=ids, start=timestamp, session=session, client=headers['X-Mux-Client'],
                server_ttft=usage.get('time_to_first_token'), prefill=usage.get('prompt_eval_duration'), finish=finish, done=done, prompt=prompt, cached=cached,
                output=usage.get('completion_tokens'), answer=''.join(parts).strip(),
                first_ms=round(first*1000, 2) if first is not None else None,
                wall_ms=round((time.monotonic()-start)*1000, 2))


def fixture(policy, rows, seed):
    """Two comparable merge candidates; hold the compression ratio constant."""
    import random
    import re
    from chain_lab.engine import ChainLab
    from chain_lab.merge import _frame, SEPARATOR, merge_chain, tokens, parse_lineage

    class Extract(ChainLab):
        def _call_summary_llm(self, messages, *args, **kwargs):
            return '\n'.join(re.findall(r'DECISION [^\n]+', messages[-1]['content']))

    rng = random.Random(seed)
    frames = []
    for i, depth in enumerate([0, 1, 1, 2, 0, 0]):
        logs = [f'check {i}-{n} replica {rng.randrange(20)} rows {rng.randrange(100000, 999999)} '
                f'latency {rng.randrange(100,999)} ms state verified' for n in range(rows)]
        logs.insert(rows//2, f'DECISION route R{i} port {rng.randrange(1000,9999)}')
        frames.append(_frame(depth, '\n'.join(logs)))
    hot = SEPARATOR.join(frames)
    latest = 'DECISION confirmed release, use the previously recorded R4 port.'
    engine = Extract(model='', quiet_mode=True)
    engine.chain_merge_policy = policy
    # Trigger at the first append over the watermark, not during the warm-up.
    engine.context_length = tokens(hot) * 100 // 33 + 1
    post = merge_chain(engine, hot, latest)
    parts = parse_lineage(post)
    if len(parts) != 6 or re.findall('DECISION route [^\n]+', hot) != re.findall('DECISION route [^\n]+', post):
        raise ValueError('missing or lossy replacement')
    return hot, post, tuple(d for d, *_ in parts)


def run_pair(client, model, rows, seed, sink):
    import re
    for policy in (('oldest', 'cache_aware') if seed % 2 == 0 else ('cache_aware', 'oldest')):
        warm, post, depths = fixture(policy, rows, seed)
        session = 'chain-' + uuid.uuid4().hex
        for stage, chain, route in [('warm', warm, 'R1'), ('post', post, 'R4')]:
            expected = re.search(f'DECISION route {route} port ([0-9]+)', chain)[1]
            messages = [dict(role='system', content=session + ' Report only the requested numeric port.'),
                        dict(role='user', content=chain + f'\nWhich port is assigned to {route}?')]
            row = measure(client, model, session, messages)
            row.update(policy=policy, stage=stage, seed=seed, depths=depths, model=model,
                       correct=row['answer'] == expected)
            sink.write(json.dumps(row) + '\n')
            sink.flush()
            if not row['done'] or row['finish'] != 'stop' or row['cached'] is None:
                raise RuntimeError('missing completion or cache evidence')

def replay(policy):
    from chain_lab.engine import ChainLab
    from chain_lab.merge import merge_chain, parse_lineage
    from benchmarks.run import corpus, structural, score, WINDOW
    from os.path import commonprefix

    class Extract(ChainLab):
        def _call_summary_llm(self, messages, *args, **kwargs):
            return structural(messages)

    summaries, facts = corpus()
    engine = Extract(model='', quiet_mode=True)
    engine.context_length = WINDOW
    engine.chain_merge_policy = policy
    chain = summaries[0]
    decisions = []
    for i, latest in enumerate(summaries[1:], 2):
        post = merge_chain(engine, chain, latest)
        blocks = parse_lineage(post)
        if len(blocks) <= len(parse_lineage(chain)):
            decisions.append((i, len(commonprefix([chain, post])), len(post)))
        chain = post
    return dict(policy=policy, merges=decisions, retained=score(chain, facts)['retained'],
                max_depth=max(b[0] for b in parse_lineage(chain)), final_chars=len(chain))
