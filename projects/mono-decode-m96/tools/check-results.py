#!/usr/bin/env python3
"""Independently recompute the bundled historical service and TP4 FFN metrics, CPU only."""
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def close(a, b):
    if not math.isfinite(a) or not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f'Metric mismatch: {a} != {b}')


def percentile(xs, q):
    xs = sorted(xs)
    at = (len(xs) - 1) * q / 100
    lo, hi = math.floor(at), math.ceil(at)
    return xs[lo] + (xs[hi] - xs[lo]) * (at - lo)


def compute():
    expected = json.loads((ROOT/'results/expected-metrics.json').read_text())
    records = json.loads((ROOT/'results/requests.json').read_text())['records']
    records = {record['record_id']: record for record in records}
    rows = []
    for arm in expected['arms']:
        formal, ttfts, tpots = [], [], []
        seeds = []
        for ident in arm['record_ids']:
            raw = records[ident]['data']
            c = int(raw['max_concurrency'])
            assert c == arm['concurrency'] and str(raw['job_id']) == arm['job_id']
            assert raw['source_digest'] == arm['source_digest']
            n = min(256, max(8, 2*c)) if raw['phase'] == 'warmup' else min(512, max(32, 4*c))
            assert raw['num_prompts'] == raw['completed'] == n and raw['failed'] == 0
            assert all(len(raw[k]) == n for k in ('ttfts','latencies','output_lens','input_lens','errors'))
            assert set(raw['input_lens']) == {8192} and set(raw['output_lens']) == {1024}
            assert not any(raw['errors']) and raw['total_output_tokens'] == n*1024
            ttf = [value*1000 for value in raw['ttfts']]
            tpo = [(lat-first)*1000/(tokens-1) for lat,first,tokens in zip(raw['latencies'],raw['ttfts'],raw['output_lens'])]
            assert all(math.isfinite(x) and x >= 0 for x in ttf+tpo)
            close(raw['output_throughput'], n*1024/raw['duration'])
            close(raw['mean_ttft_ms'], mean(ttf)); close(raw['mean_tpot_ms'], mean(tpo))
            for name, values in [('ttft',ttf),('tpot',tpo)]:
                for q in (90,99): close(raw[f'p{q}_{name}_ms'], percentile(values,q))
            seeds.append(int(raw['seed']))
            if raw['phase'] == 'measured':
                formal.append(raw); ttfts.extend(ttf); tpots.extend(tpo)
        assert len(formal) == 3 and [int(r['round']) for r in formal] == [1,2,3]
        assert len({r['protocol'] for r in formal}) == 1
        assert seeds == list(range(seeds[0],seeds[0]+4))
        values = {k:mean(r[k] for r in formal) for k in ('output_throughput','mean_ttft_ms','mean_tpot_ms')}
        values.update({f'p{q}_{name}_ms':percentile(v,q) for q in (90,99) for name,v in [('ttft',ttfts),('tpot',tpots)]})
        for key, value in values.items(): close(value, arm[key])
        rows.append({k:arm[k] for k in ('job_id','concurrency','arm','variant','source_digest')} | values)
    comparisons = []
    for job,c in [('3870',80),('3873',80),('3873',96),('3877',96)]:
        a,b = [r for r in rows if r['job_id']==job and r['concurrency']==c]
        comparisons.append({'job_id':job,'concurrency':c,'candidate':b['variant'],
                            'output_throughput_change_percent':100*(b['output_throughput']/a['output_throughput']-1)})
    ffn_records = json.loads((ROOT/'results/ffn-records.json').read_text())['records']
    ffn = {}
    for key, expected_values in expected['matched_FFN'].items():
        label,m = key.split('/M'); m=int(m)
        ranks = sorted([r for r in ffn_records if r['label']==label and r['M']==m],key=lambda r:r['rank'])
        assert [r['rank'] for r in ranks] == [0,1,2,3]
        windows = ranks[0]['windows']
        assert len(windows)==10 and all(r['windows']==windows for r in ranks)
        for r in ranks:
            assert r['timing_epoch_after']-r['timing_epoch_before']==500
            assert r['epoch_after_100']-r['epoch_before_100']==100
            assert r['checkpoints']==[50,100] and r['timeline'] is False
        samples=[]
        for window in windows:
            assert len(window['rank_us'])==4
            value=max(window['rank_us']); close(value,window['tp_max_us']);samples.append(value)
        values={'samples_us':samples,'mean_us':mean(samples),'median_us':median(samples),'P90_us':sorted(samples)[8]}
        for metric in ('mean_us','median_us','P90_us'):close(values[metric],expected_values[metric])
        ffn[key]=values
    for m in (80,96):
        for rank in range(4):
            matched=[r for r in ffn_records if r['M']==m and r['rank']==rank]
            assert all(r['inputs']==matched[0]['inputs'] and r['weights']==matched[0]['weights'] and r['outputs_sha256']==matched[0]['outputs_sha256'] for r in matched)
    reductions={}
    for a,b,m in [('SERIAL288','SDL288',80),('SERIAL288','SDL288',96),('SDL288','SDL304',96)]:
        key=f'{b}_vs_{a}/M{m}'
        reductions[key]=100*(1-ffn[f'{b}/M{m}']['median_us']/ffn[f'{a}/M{m}']['median_us'])
        close(reductions[key],expected['matched_FFN_median_latency_reduction_percent'][key])
    return {'status':'passed_bundled_statistics','GPU_launched':False,'service_arms':rows,
            'formal_rounds':len(rows)*3,'warmups':len(rows),'comparisons':comparisons,
            'FFN':ffn,'FFN_median_latency_reduction_percent':reductions}


if __name__ == '__main__':
    result=compute()
    print(json.dumps(result,indent=2))
