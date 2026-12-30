"""Compare checkpoint merges, without generating the source summaries."""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 16384
FACT = re.compile(r'\bF[0-9]{3}=[a-f0-9]{4}\b')
STALE = tuple(f'F{i}=0000' for i in range(101, 106))
STRATEGIES = ('sequential', 'v0.1.0', '2048')


def corpus():
    facts = [f'F{i:03}=' + hashlib.sha256(str(i).encode()).hexdigest()[:4] for i in range(1, 251)]
    summaries = []
    for i in range(0, len(facts), 5):
        summaries.append('\n'.join(
            f'Confirmed routing decision {fact}. The mapping was checked against the staging configuration '
            'and approved for the next deployment. Keep the exact identifier and assigned value together '
            'for rollback. No other changes were made to this route during the review.'
            for fact in facts[i:i+5]))
    summaries[1] += '\nInitial assignments: ' + ' '.join(STALE)
    summaries[20] = 'These decisions supersede the initial assignments.\n' + summaries[20]
    return summaries, facts


def score(text, facts):
    observed = set(FACT.findall(text))
    missing = [fact for fact in facts if fact not in observed]
    return dict(retained=len(facts)-len(missing), missing=missing,
                stale=sorted(observed.intersection(STALE)),
                unexpected=sorted(observed.difference(facts, STALE)))


def timings(samples):
    ordered = sorted(samples)
    def percentile(p):
        return ordered[math.ceil(p * len(ordered) / 100) - 1] if ordered else None
    return dict(p50=percentile(50), p95=percentile(95), sum=sum(samples))


def structural(messages):
    return ' '.join(FACT.findall(messages[-1]['content']))


def live_client(base, model):
    url = urlsplit(base)
    local = url.hostname in ('localhost', '127.0.0.1', '::1')
    if (not url.hostname or url.username is not None or url.query or url.fragment
            or not (url.scheme == 'https' or (local and url.scheme == 'http'))):
        raise ValueError('Use HTTPS or loopback HTTP without credentials, query or fragment')
    transport = HTTPSConnection if url.scheme == 'https' else HTTPConnection
    headers = {'Content-Type': 'application/json'}
    if key := os.environ.get('CHAIN_BENCH_API_KEY'):
        headers['Authorization'] = 'Bearer ' + key

    def complete(messages):
        body = json.dumps(dict(model=model, messages=messages, temperature=0))
        conn = transport(url.hostname, url.port, timeout=180)
        try:
            conn.request('POST', url.path.rstrip('/') + '/chat/completions', body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError('Live request failed')
            choice = json.loads(response.read())['choices'][0]
            text = choice['message']['content']
            if choice.get('finish_reason') != 'stop' or not text or not text.strip():
                raise RuntimeError('Incomplete response')
            return text.strip()
        finally:
            conn.close()
    return complete


@contextmanager
def legacy(path):
    # Load a distinct package: relative imports must not resolve to the candidate.
    with tempfile.TemporaryDirectory() as tmp:
        if path is None:
            archive = subprocess.check_output(['git', 'archive', 'v0.1.0', 'chain_lab'], cwd=ROOT)
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(tmp, filter='data')
            path = Path(tmp) / 'chain_lab'
        name = '_benchmark_legacy'
        spec = importlib.util.spec_from_file_location(name, path / '__init__.py')
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
            if hasattr(package.merge, 'parse_chain'):
                raise ValueError('Expected v0.1.0, not the current tree')
            yield package
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name + '.'):
                    del sys.modules[key]


def benchmark(strategy, package, complete, summaries, facts):
    from agent.model_metadata import estimate_tokens_rough

    calls, appends = [], []
    failed = False
    attempts = 0

    class Instrumented(package.engine.ChainLab):
        def _call_summary_llm(self, messages, *args, **kwargs):
            nonlocal failed, attempts
            attempts += 1
            start = time.perf_counter_ns()
            try:
                return complete(messages)
            except Exception:
                failed = True
                raise RuntimeError('Completion failed') from None
            finally:
                calls.append((time.perf_counter_ns() - start) / 1e6)

    engine = Instrumented(model='', quiet_mode=True)
    engine.context_length = WINDOW
    merge = package.merge
    text = summaries[0]
    depths = [0]
    blocks = 1
    merges = 0
    for latest in summaries[1:]:
        start = time.perf_counter_ns()
        if strategy == 'sequential':
            messages = [dict(role='system', content='Merge both checkpoints into one concise record. Preserve exact decisions. Return only the body.'),
                        dict(role='user', content=text + merge.SEPARATOR + latest)]
            text = engine._call_summary_llm(messages, time.monotonic(), frozenset())
        else:
            text = merge.merge_chain(engine, text, latest)
        appends.append((time.perf_counter_ns() - start) / 1e6)
        if failed or attempts != len(calls) or not text.strip():
            raise RuntimeError('Merge completion failed')
        depths.append(0)
        if strategy == 'sequential':
            depths = [d + 1 for d in depths]
            merges += 1
        elif strategy == 'v0.1.0':
            # Legacy collapses one prefix and leaves the suffix untouched.
            count = len(text.split(merge.SEPARATOR))
            if count < blocks + 1:
                cut = len(depths) - (count - 1)
                depths[:cut] = [d + 1 for d in depths[:cut]]
                merges += 1
            blocks = count
        else:
            parts = merge.parse_lineage(text)
            # At most one group is replaced per append, regardless of its size.
            if len(parts) < blocks + 1:
                merges += 1
            blocks = len(parts)
            if (sum(n for _, _, _, n in parts) != len(depths)
                    or any(n < 1 or not 0 <= d < n.bit_length() for d, _, _, n in parts)):
                raise RuntimeError('Invalid tree covering source summaries')
            depths = [d for d, _, _, n in parts for _ in range(n)]
    if not calls or merges > len(calls):
        raise RuntimeError('Benchmark did not observe the expected merge calls')
    return dict(strategy=strategy, calls=len(calls), merges=merges, blocks=blocks,
                call_ms=timings(calls), append_ms=timings(appends), final_tokens_estimate=estimate_tokens_rough(text),
                depth_by_fact=[d for d in depths for _ in range(5)], max_depth=max(depths),
                mean_depth=sum(depths)/len(depths), **score(text, facts))


def main(argv=None):
    import chain_lab
    from contextlib import ExitStack

    if Path(chain_lab.__file__).resolve().parent != ROOT / 'chain_lab':
        raise RuntimeError('Expected chain_lab from this checkout')

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--strategy', choices=STRATEGIES, action='append', help='Repeat to select strategies (default all)')
    parser.add_argument('--legacy-path', type=Path, help='Trusted v0.1.0 chain_lab directory instead of git tag')
    parser.add_argument('--live', action='store_true', help='Send requests, potentially billable')
    parser.add_argument('--base-url')
    parser.add_argument('--model')
    args = parser.parse_args(argv)
    if args.live and not (args.base_url and args.model):
        parser.error('--live requires --base-url and --model')
    if not args.live and (args.base_url or args.model):
        parser.error('Network options require --live')
    strategies = dict.fromkeys(args.strategy or STRATEGIES)
    if '2048' in strategies and not hasattr(chain_lab.merge, 'parse_lineage'):
        parser.error('2048 requires the current tree with parse_lineage')
    summaries, facts = corpus()
    with ExitStack() as stack:
        packages = dict.fromkeys(strategies, chain_lab)
        if 'v0.1.0' in strategies:
            packages['v0.1.0'] = stack.enter_context(legacy(args.legacy_path))
        complete = live_client(args.base_url, args.model) if args.live else structural
        results = [benchmark(name, pkg, complete, summaries, facts) for name, pkg in packages.items()]
    print(json.dumps(dict(mode='live' if args.live else 'structural', model=args.model,
                          window=WINDOW, summaries=len(summaries), facts=len(facts), results=results)))


if __name__ == '__main__':
    main()