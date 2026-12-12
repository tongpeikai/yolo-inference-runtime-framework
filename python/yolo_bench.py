#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dependency-light synthetic benchmark for the reference YOLO postprocessor."""
import argparse, csv, json, math, platform, statistics, time
from pathlib import Path

def iou(a, b):
    ix, iy = max(0.0, min(a[2], b[2])-max(a[0], b[0])), max(0.0, min(a[3], b[3])-max(a[1], b[1]))
    inter = ix*iy; aa=max(0.0,a[2]-a[0])*max(0.0,a[3]-a[1]); bb=max(0.0,b[2]-b[0])*max(0.0,b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb-inter > 0 else 0.0

def postprocess(rows, classes=3, conf=0.25, iou_threshold=0.45):
    candidates=[]
    for r in rows:
        if len(r) != 5+classes or not all(math.isfinite(v) for v in r): continue
        cls=max(range(classes), key=lambda c:r[5+c]); score=r[4]*r[5+cls]
        x,y,w,h=r[:4]
        if score < conf or w <= 0 or h <= 0: continue
        box=[x-w/2,y-h/2,x+w/2,y+h/2,score,cls]
        if max(abs(v) for v in box[:4]) > 1e6: continue
        candidates.append(box)
    candidates.sort(key=lambda z:z[4], reverse=True); result=[]
    for item in candidates:
        if not any(item[5]==old[5] and iou(item,old)>iou_threshold for old in result): result.append(item)
    return result

def run(args):
    results=[]
    for batch in args.batches:
        for boxes in args.boxes:
            rows=[[float((n*17)%100),float((n*11)%100),20.0,18.0,0.8,0.9,0.05,0.05] for n in range(boxes)]
            for _ in range(args.warmup): postprocess(rows)
            samples=[]
            for _ in range(args.iterations):
                t=time.perf_counter(); count=sum(len(postprocess(rows)) for _ in range(batch)); samples.append((time.perf_counter()-t)*1000)
            samples.sort(); pct=lambda p:samples[min(len(samples)-1, int(p*(len(samples)-1)))]
            results.append({'backend':'python-reference','batch':batch,'boxes':boxes,'warmup':args.warmup,'iterations':args.iterations,'detections':count,'fps':1000.0/statistics.mean(samples),'latency_ms':statistics.mean(samples),'p50_ms':pct(.50),'p95_ms':pct(.95),'p99_ms':pct(.99),'gpu_verified':False})
    out=Path(args.out); out.parent.mkdir(parents=True, exist_ok=True); (out.with_suffix('.json')).write_text(json.dumps({'system':platform.platform(),'results':results},indent=2),encoding='utf-8')
    with (out.with_suffix('.csv')).open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
    md=['# Synthetic benchmark','', '| backend | batch | boxes | FPS | mean ms | P50 | P95 | P99 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    md += [f"| {r['backend']} | {r['batch']} | {r['boxes']} | {r['fps']:.2f} | {r['latency_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['p99_ms']:.3f} |" for r in results]
    (out.with_suffix('.md')).write_text('\n'.join(md)+'\n',encoding='utf-8'); print(json.dumps(results,indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--batches',default='1,4'); p.add_argument('--boxes',default='100,1000'); p.add_argument('--warmup',type=int,default=3); p.add_argument('--iterations',type=int,default=20); p.add_argument('--out',default='reports/synthetic'); a=p.parse_args(); a.batches=[int(x) for x in a.batches.split(',')]; a.boxes=[int(x) for x in a.boxes.split(',')]; run(a)
