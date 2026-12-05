"""Resumable strict verification using the ORIGINAL mathematical kernels.
Only dispatch is corrected. No ordinary floating-point eigensolver acceptance.
Usage: python batch_spectral.py --root ../verification_database --workers 2
Resume: run the same command. Retry unresolved: add --retry-nonpass.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,json,time,hashlib,argparse,traceback,multiprocessing as mp,shutil
from pathlib import Path
from collections import Counter,OrderedDict
if not __debug__:
    raise RuntimeError('Do not use python -O: the original verifier requires assertions.')


def runtime_fingerprints(root):
    """Identify all published runtime files before accepting a resume log."""
    root = Path(root)
    manifest = json.loads((root/'SHA256.json').read_text(encoding='utf-8'))
    names = ['verify.py', 'verified_fourier.py', 'SHA256.json']
    names += ['Actual_Optimized_Verifier/'+name for name in (
        'batch_spectral.py', 'batched_border.py', 'batched_border_sparse.py',
        'archive_source.py', 'agent_results.py')]
    fingerprints = {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                    for name in names}
    for name in names:
        if name != 'SHA256.json':
            assert fingerprints[name] == manifest[name], 'Published file changed: '+name
    return fingerprints

def worker(conn,root,memory_gib,temp,cache_mib,batch_rows,archive_root=None,archive_index=None):
    if os.name=='posix' and memory_gib:
        import resource
        limit=int(memory_gib*1024**3)
        resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    os.environ['SIGNMATRIX_VERIFY_TEMP']=temp
    sys.path.insert(0,root)
    import verify
    verify.ROOT=Path(root)
    source=None
    if archive_root:
        from archive_source import ArchiveSource
        source=ArchiveSource(archive_root,archive_index)
        # Preserve locate(n)'s canonical layout, including the dense fallback.
        verify.ROOT=Path(temp)/'certificate_root'
    # Exact memoization: identical array bytes and moduli reuse the original result.
    # All consumers in verify.py read, but never modify, the returned transform.
    transforms=OrderedDict();cache_bytes=0;capacity=int(cache_mib*1024**2)
    original_dft=verify.group_dft
    def cached_dft(rows,moduli):
        nonlocal cache_bytes
        key=(rows.dtype.str,rows.shape,tuple(moduli),rows.tobytes())
        if key in transforms:
            value=transforms.pop(key);transforms[key]=value;return value[0],value[1]
        z,error=original_dft(rows,moduli)
        size=len(key[-1])+z.nbytes+256
        if size<=capacity:
            while transforms and cache_bytes+size>capacity:
                _,old=transforms.popitem(last=False);cache_bytes-=old[2]
            z.setflags(write=False);transforms[key]=(z,error,size);cache_bytes+=size
        return z,error
    if capacity:verify.group_dft=cached_dft
    if batch_rows:
        import batched_border
        import batched_border_sparse
        def checked_border(record):
            if record['matrix']['d'] == 1:
                try:
                    return batched_border_sparse.streamed_border_check(record,verify,batch_rows)
                except ArithmeticError:
                    pass
            return batched_border.streamed_border_check(record,verify,batch_rows)
        verify.streamed_border_check=checked_border
    while True:
        task=conn.recv()
        if task is None:break
        n,relative,expected=task;start=time.monotonic()
        result={'n':n,'path':relative,'sha256':expected,'execution_variant':{'batch_rows':batch_rows,'cache_mib':cache_mib,'archive_mode':source is not None}}
        r=None;raw=None
        try:
            path=verify.ROOT/relative
            if source is not None:
                raw=source.read(relative)
                actual=hashlib.sha256(raw).hexdigest()
                assert actual==expected,'File hash mismatch'
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(raw)
                del raw
            else:
                with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            assert actual==expected,'File hash mismatch'
            r=verify.read_record(path);assert r['n']==n
            kind=r['matrix'].get('kind')
            if source is not None:
                assert r['schema']=='signmatrix.bordered.public.v1' or kind=='sign_matrix_rows','Archive mode requires an embedded matrix'
            if kind in ('sign_matrix_rows','sign_matrix_text_file','packed_sign_matrix_file'):
                bound=verify.residual_check(r,path)
            else:bound=verify.spectral_check(r)
            D,L,U=[int(bound[k]) for k in ('Delta','ell','u')]
            assert D>0 and 0<L<=U<=4*L
            d,l,u=[int(r['gram_bound'][k]) for k in ('Delta','ell','u')]
            result.update(status='pass',bound=bound,stored_bound=r['gram_bound'],
                stored_interval_proved_by_enclosure=(L*d>=l*D and U*d<=u*D))
        except MemoryError as e:result.update(status='memory_limit',error=str(e))
        except ArithmeticError as e:result.update(status='inconclusive',error=str(e))
        except Exception as e:result.update(status='error',error=repr(e),traceback=traceback.format_exc())
        finally:
            if source is not None:
                path.unlink(missing_ok=True)
            r=None;raw=None
        result['seconds']=time.monotonic()-start
        conn.send(result)

def atomic_json(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).parent/'spectral_batch')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--timeout',type=float,default=600)
    p.add_argument('--memory-gib',type=float,default=3);p.add_argument('--retry-nonpass',action='store_true')
    p.add_argument('--cache-mib',type=float,default=32,help='Exact DFT memoization; 0 disables it')
    p.add_argument('--batch-rows',type=int,default=64,help='Batch rows through original verified DFT; 0 uses original scalar loop')
    p.add_argument('--cost-inventory',type=Path,help='Prioritize by estimated work from inventory.csv; all orders remain queued')
    p.add_argument('--exclude-inflight',type=int,nargs='*',default=[])
    p.add_argument('--orders',type=int,nargs='*');p.add_argument('--max-jobs',type=int,default=0)
    p.add_argument('--orders-file',type=Path,help='One order per line; avoids command-length limits')
    p.add_argument('--archive-root',type=Path,help='Read certificate ZIPs on demand; optional standalone residual JSONs are also supported')
    a=p.parse_args();root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    assert a.workers>0 and a.timeout>=0 and a.memory_gib>=0
    manifest=json.loads((root/'SHA256.json').read_text())
    archive_index=None
    if a.archive_root:
        from archive_source import build_index
        a.archive_root=a.archive_root.resolve()
        archive_index=out/'archive_sources.json'
        atomic_json(archive_index,build_index(a.archive_root,manifest))
    fingerprints=runtime_fingerprints(root)
    signature=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
    cfg=out/'configuration.json'
    if cfg.exists():assert json.loads(cfg.read_text())['signature']==signature,'Inputs changed; use a new output directory'
    else:atomic_json(cfg,dict(signature=signature,fingerprints=fingerprints,dispatch='release compatibility update; spectral kernels unchanged'))
    tasks=sorted((int(Path(k).stem.split('_')[1]),k,v) for k,v in manifest.items() if '/all_orders_json/' in k)
    all_orders={t[0] for t in tasks};latest={};logpath=out/'results.jsonl'
    if logpath.exists():
        # A killed write can leave an incomplete final line; remove only that suffix.
        with logpath.open('rb+') as f:
            f.seek(0,2);end=f.tell()
            if end:
                f.seek(end-1)
                if f.read(1)!=b'\n':
                    cursor=end
                    while cursor:
                        size=min(cursor,65536);cursor-=size;f.seek(cursor);chunk=f.read(size)
                        cut=chunk.rfind(b'\n')
                        if cut>=0:f.truncate(cursor+cut+1);break
                    else:f.truncate(0)
        with logpath.open() as f:
            for line in f:
                if not line.endswith('\n'):continue
                r=json.loads(line);assert r['signature']==signature
                if r['status']=='pass' or latest.get(r['n'],{}).get('status')!='pass':latest[r['n']]=r
    selected=set(a.orders) if a.orders is not None else all_orders
    if a.orders_file:
        assert a.orders is None
        selected={int(s) for s in a.orders_file.read_text().splitlines() if s.strip()}
    assert selected<=all_orders
    remaining=[t for t in tasks if t[0] in selected and t[0] not in a.exclude_inflight and
               (t[0] not in latest or (a.retry_nonpass and latest[t[0]]['status']!='pass'))]
    if a.cost_inventory:
        import csv,math
        with a.cost_inventory.open(newline='') as f:catalog={int(r['n']):r for r in csv.DictReader(f)}
        def cost(task):
            n=task[0];r=catalog.get(n,{})
            if r.get('b') and r.get('q'):
                b,q=int(r['b']),int(r['q']);return b*b*q*(b+math.log2(max(2,q))),n
            return n**3,n
        remaining.sort(key=cost)
    if a.max_jobs:remaining=remaining[:a.max_jobs]
    ctx=mp.get_context('spawn');slots=[];start=time.monotonic();last_save=0;index=0
    def fresh(i):
        temp=out/f'temp_worker_{i}';temp.mkdir(exist_ok=True)
        parent,child=ctx.Pipe();proc=ctx.Process(target=worker,args=(child,str(root),a.memory_gib,str(temp),a.cache_mib,a.batch_rows,str(a.archive_root) if a.archive_root else None,str(archive_index) if archive_index else None))
        proc.start();child.close();return dict(i=i,process=proc,conn=parent,temp=temp,task=None,since=0,jobs=0)
    def close(slot):
        proc=slot['process']
        if proc.is_alive():proc.terminate();proc.join(5)
        if proc.is_alive():proc.kill();proc.join()
        else:proc.join()
        slot['conn'].close();shutil.rmtree(slot['temp'],ignore_errors=True)
    def snapshot(final=False):
        # Rewrite the complete checkpoint atomically. Do not keep an append file
        # descriptor open across workspace synchronization/replacement events.
        checkpoint=logpath.with_suffix('.checkpoint.tmp')
        with checkpoint.open('w',encoding='utf-8') as f:
            for n in sorted(latest):
                f.write(json.dumps(latest[n],ensure_ascii=False)+'\n')
            f.flush();os.fsync(f.fileno())
        checkpoint.replace(logpath)
        counts=Counter(r['status'] for r in latest.values())
        active=[dict(n=s['task'][0],elapsed_seconds=round(time.monotonic()-s['since'],1)) for s in slots if s['task']]
        obj=dict(total_certificates=len(tasks),attempted_distinct=len(latest),counts=dict(counts),
            not_yet_verified=len(all_orders-{n for n,r in latest.items() if r['status']=='pass'}),
            active=active,queue_remaining=len(remaining)-index,external_inflight=a.exclude_inflight,
            this_invocation_finished=final,elapsed_seconds=round(time.monotonic()-start,1),
            scope='Strict mathematical kernel results; pass proves kappa<=2. Stored endpoint implication is separately recorded.')
        atomic_json(out/'progress.json',obj)
        print(json.dumps(obj,ensure_ascii=False),flush=True)
    try:
        slots=[fresh(i) for i in range(a.workers)]
        while True:
            for pos,slot in enumerate(slots):
                result=None
                if slot['task']:
                    if slot['conn'].poll():
                        try:result=slot['conn'].recv()
                        except (EOFError,ConnectionError):result=dict(n=slot['task'][0],status='worker_exit',error='Worker connection closed')
                    elif not slot['process'].is_alive():result=dict(n=slot['task'][0],status='worker_exit',exit_code=slot['process'].exitcode)
                    elif a.timeout and time.monotonic()-slot['since']>a.timeout:result=dict(n=slot['task'][0],status='timeout',seconds=a.timeout)
                if result is not None:
                    result['signature']=signature
                    with logpath.open('a',encoding='utf-8') as log:
                        log.write(json.dumps(result,ensure_ascii=False)+'\n')
                    latest[result['n']]=result
                    slot['task']=None;slot['jobs']+=1
                    if result['status'] in ('timeout','worker_exit','memory_limit') or slot['jobs']>=100:
                        close(slot);slot=fresh(slot['i']);slots[pos]=slot
                if slot['task'] is None and index<len(remaining):
                    task=remaining[index];index+=1;slot['task']=task;slot['since']=time.monotonic();slot['conn'].send(task)
            now=time.monotonic()
            if now-last_save>=30:
                snapshot();last_save=now
            if index==len(remaining) and all(s['task'] is None for s in slots):break
            time.sleep(0.1)
        snapshot(final=True)
    finally:
        for s in slots:close(s)

if __name__=='__main__':main()
