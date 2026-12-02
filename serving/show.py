import json, sys
for l in open(f'runs/{sys.argv[1]}/records.jsonl'):
    r=json.loads(l); st=r['stage']
    if st in('start','loaded','arm_tokens'): continue
    if st=='arm':
        print('ARM %-18s tok/s %6.0f  tok/round %.2f  ms/round %.3f  prof %s ident %s/%s prefill_ms %.0f' % (r['arm']['name'], r['tok_s'], r['tok_per_round'], r['ms_per_round'], {k:round(v,3) for k,v in r['profile'].items()}, r.get('identical'), r.get('of'), r['prefill_ms_mean']))
        if r.get('near_tie_gaps'): print('     gaps', [(g['at'], round(g['gap'],3)) for g in r['near_tie_gaps']])
        print('     groups', {g:(round(v['tok_s']), round(v['tok_per_round'],2)) for g,v in r['by_group'].items()})
    elif st=='marm':
        a=r['arm']; print('MARM %-14s U %2d %s tree %s/%s/%s relax %s | agg %6.0f tok/s  per-user %5.0f  tok/round/user %.2f  ms/round %.3f (graph %.3f) | all %6.0f wall+refill %6.0f | prefill %.0f ms jobs %d len %.0f eos %d cap_s %s' % (
            a['name'], r['U'], a['fmt'], a.get('total','-'), a.get('depth','-'), a.get('tk','-'), a.get('relax'), r['steady_tok_s'], r['per_user_tok_s'], r['tok_per_round_user'], r['ms_per_round'], r['round_ms_graph'],
            r['all_tok_s'], r['wall_tok_s_with_refills'], r['prefill_ms_mean'], r['jobs'], r['job_len_mean'], r['eos_stops'], r['capture_s']))
        for rk in ('ref','ref2'):
            if rk in r: x=r[rk]; fd=sorted(x['first_diff']); print('     vs %-12s identical %d/%d  same-token frac %.3f  first-diff median %d min %d' % (x['name'], x['identical'], x['of'], x['same_token_frac'], fd[len(fd)//2], fd[0]))
        if 'repeat_identical' in r: print('     repeats of the same prompt identical: %d/%d' % tuple(r['repeat_identical']))
        if 'own_quality' in r: print('     own', {k:round(v,4) for k,v in r['own_quality'].items()})
    elif st=='arm_error': print('ERR', r['arm']['name'], r['error'][:300]); print(r['tb'][-900:])
    elif st=='kprof':
        print('KPROF', r['arm'], r['part'], 'kernel_ms', r.get('kernel_ms'), 'launches', r.get('launches'), r.get('error',''))
        for k,n,ms in r.get('top',[])[:int(sys.argv[2]) if len(sys.argv)>2 else 14]: print('      %7.4f ms  x%-6s %s' % (ms, n, k))
    elif st=='samples':
        for k,v in r['texts'].items(): print(k, '|', v[0]['text'][:200].replace('\n',' '))
    elif st=='done': print('done peak', r['peak_gb'], 't', r['t'])
    else: print(st, json.dumps({k:v for k,v in r.items() if k not in('stage','tb')})[:1000])
