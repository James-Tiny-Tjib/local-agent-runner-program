"""Print per-request metrics. Run in same timezone as nvidia-smi."""
import csv, json, sys
from pathlib import Path
from datetime import datetime
from statistics import median
w=csv.writer(sys.stdout)
w.writerow('batch case gpu threads run wall_s load_s prompt_n cached_n prompt_ms output_n decode_s tok_s cores mem_MiB anon_MiB major_faults swap_in_pages swap_out_pages throttle_us gpu_samples gpu_pct sm_MHz vram_MHz gpu_MiB watts temp_C'.split())
for path in sorted(Path(__file__).parent.glob('*/runs.jsonl')):
    samples=[]
    with (path.parent/'gpu.csv').open() as f:
        for row in csv.reader(f):
            try:
                stamp=datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').timestamp()
                samples.append((stamp,list(map(float,row[1:]))))
            except (IndexError,ValueError):
                continue
    for x in map(json.loads,path.read_text().splitlines()):
        a,b,r,o=x['before'],x['after'],x['result'],x['request']['options']
        wall=b['t']-a['t']
        decode=r['eval_duration']/1e9
        subset=[v for t,v in samples if b['t']-decode<=t<=b['t']]
        vals=[path.parent.name,x['case'],o['num_gpu'],o.get('num_thread','auto'),x['run'],wall,
              r['load_duration']/1e9,r['prompt_eval_count'],r.get('prompt_eval_cached_count',0),
              r['prompt_eval_duration']/1e6,r['eval_count'],decode,x['tps'],
              (b['usage_usec']-a['usage_usec'])/1e6/wall,b['mem']/2**20,b['anon']/2**20,
              *(b[k]-a[k] for k in ['pgmajfault','pswpin','pswpout','throttled_usec']),
              len(subset),*([median(col) for col in zip(*subset)] if subset else ['']*6)]
        w.writerow([round(v,4) if isinstance(v,float) else v for v in vals])
