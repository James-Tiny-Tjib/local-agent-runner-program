"""Run from project root. Arguments are GPU_layers:threads[:tokens[:warm_repeats]]."""
import datetime as dt, json, pathlib, subprocess, sys, time, urllib.request
P = pathlib.Path
out = P(__file__).resolve().parent / time.strftime('%Y%m%d-%H%M%S')
out.mkdir()
print(out, flush=True)
model = 'hf.co/unsloth/Qwen3-14B-GGUF:Q2_K'
def cmd(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
def api(path, body=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request('http://127.0.0.1:11434/api/'+path,data,{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=420) as f:
        return json.load(f)
def save(name,obj):
    with (out/name).open('a') as f:
        print(json.dumps(obj),file=f)
cid=cmd('docker','compose','ps','-q','ollama')
info=json.loads(cmd('docker','inspect',cid))[0]
pid=info['State']['Pid']
cg=P('/sys/fs/cgroup'+P(f'/proc/{pid}/cgroup').read_text().strip().split('::')[1])
def read(key):
    return (cg/key).read_text().strip()
tag=next(m for m in api('tags')['models'] if m['name']==model)
assert tag['details']['quantization_level']=='Q2_K'
save('host.jsonl',dict(cpu=cmd('lscpu'),kernel=cmd('uname','-a'),gpu=cmd('nvidia-smi'),
     version=api('version'),tag=tag,image=info['Image'],limits={k:info['HostConfig'][k] for k in
     'CpuQuota CpuPeriod NanoCpus CpusetCpus CpuShares Memory MemorySwap'.split()},
     cgroup={k:read(k) for k in 'cpu.max cpuset.cpus.effective memory.max memory.swap.max'.split()},
     env=[s for s in info['Config']['Env'] if s.split('=')[0] in
     'OLLAMA_NUM_PARALLEL OLLAMA_MAX_LOADED_MODELS OLLAMA_CONTEXT_LENGTH OLLAMA_LLM_LIBRARY OLLAMA_FLASH_ATTENTION'.split()]))
def scheduling():
    # Cumulative per-thread CPU time, run-queue delay and timeslices in the WSL guest.
    data={}
    for pid in read('cgroup.procs').split():
        base=P('/proc')/pid
        try:
            if not (base/'comm').read_text().startswith('llama-server'):
                continue
            for task in (base/'task').iterdir():
                data[task.name]=list(map(int,(task/'schedstat').read_text().split()))
        except OSError:
            continue
    return data

def snapshot():
    def stats(s,keys):
        return {k:int(v) for k,v in map(str.split,s.splitlines()) if k in keys.split()}
    return dict(t=time.time(),mem=int(read('memory.current')),swap=int(read('memory.swap.current')),
        **stats(read('cpu.stat'),'usage_usec throttled_usec'),**stats(read('memory.stat'),'anon file pgmajfault'),
        **stats(P('/proc/vmstat').read_text(),'pswpin pswpout'))
gpu=(out/'gpu.csv').open('x')
monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,clocks.sm,clocks.mem,memory.used,power.draw,temperature.gpu','--format=csv,nounits','-lms','200'],stdout=gpu)
try:
    for i,arg in enumerate(sys.argv[1:] or ['30:16','30:4','0:4','41:4','30:8','30:1','30:12']):
        fields=list(map(int,arg.split(':')))
        layers,threads,n,reps=fields+[16,2][len(fields)-2:]
        if any(m['name']!=model for m in api('ps')['models']):
            raise RuntimeError('Another model is active')
        api('generate',dict(model=model,keep_alive=0))
        since=dt.datetime.now(dt.timezone.utc).isoformat()
        opts=dict(num_gpu=layers,num_ctx=4096,temperature=0,seed=42,num_predict=n)
        if threads: opts['num_thread']=threads
        body=dict(model=model,options=opts,think=False,stream=False,keep_alive='5m',
            messages=[dict(role='user',content='Explain binary search in three sentences.')])
        for r in range(reps+1):
            if r: save("scheduler.jsonl",dict(case=i,run=r,start=scheduling()))
            before=snapshot()
            result=api('chat',body)
            after=snapshot()
            if r: save("scheduler.jsonl",dict(case=i,run=r,end=scheduling()))
            result.pop('message',None)
            speed=round(result['eval_count']*1e9/result['eval_duration'],3)
            save('runs.jsonl',dict(case=i,run=r,request=body,before=before,after=after,result=result,tps=speed,ps=api('ps')))
            print(arg,r,speed,round((after['usage_usec']-before['usage_usec'])/1e6/(after['t']-before['t']),2),'cores',flush=True)
            logs=cmd('docker','logs','--since',since,cid)
            (out/f'{i}-{r}.log').write_text('\n'.join(l for l in logs.splitlines() if any(k in l for k in
              ['starting llama-server','load_backend','system_info','offload','buffer size','splits =','threadpool','eval time','flash_attn','CUDA0 (RTX','graphs reused','level=WARN'])))
finally:
    monitor.terminate()
    monitor.wait()
    gpu.close()
