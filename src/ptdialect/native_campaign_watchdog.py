"""Owned process-tree watchdog, including native children that create new sessions."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import time

from .io import write_json


def snapshot():
    result = subprocess.run(['ps','-axo','pid=,ppid=,pgid=,rss=,stat=,lstart='],
                            check=True,capture_output=True,text=True,timeout=2.)
    rows = {}
    for line in result.stdout.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        pid,parent,group,rss,state,born = fields
        rows[int(pid)] = {'pid':int(pid),'parent':int(parent),'group':int(group),
                          'rss_bytes':int(rss)*1024,'born':born,'state':state}
    return rows


def owned(rows, root_pid, known):
    """Include descendants and surviving previously observed children; exclude reused PIDs."""
    result = {pid:node for pid,node in rows.items() if pid in known and known[pid]['born']==node['born']}
    if root_pid in rows and (root_pid not in known or rows[root_pid]['born']==known[root_pid]['born']):
        result[root_pid] = rows[root_pid]
    changed = True
    while changed:
        changed = False
        for pid,node in rows.items():
            if node['parent'] in result and pid not in result:
                result[pid] = node; changed = True
    return result


def _living(node):
    return not node.get('state', '').startswith(('Z', 'X'))


def _depth(pid, known):
    seen, value = set(), 0
    while pid in known and pid not in seen:
        seen.add(pid); pid = known[pid]['parent']; value += 1
    return value


def cleanup(known, *, timeout_seconds=5., root_pid=None):
    """Bounded fresh-identity cleanup; permission races are evidence, never ignored.

    Recheck the complete process table before *every* signal. A group is signaled
    only when every live member is a currently observed owned PID/birth pair.
    Never signal from stale metadata after a failed snapshot or reused PID.
    """
    known = dict(known)
    started = time.monotonic()
    result = dict(groups_signalled=[], pids_signalled=[], signal_errors=[],
                  verification_errors=[], surviving_owned_pids=[], zombie_owned_pids=[],
                  complete=False, snapshot_verified=False)
    def refresh():
        rows = snapshot()
        current = owned(rows, root_pid, known)
        known.update(current)
        return rows, current
    while True:
        try:
            rows, current = refresh()
            live = {pid:node for pid,node in current.items() if _living(node)}
            result.update(snapshot_verified=True, surviving_owned_pids=sorted(live),
                          zombie_owned_pids=sorted(pid for pid,node in current.items() if not _living(node)))
        except Exception as exc:
            result['verification_errors'].append(dict(type=type(exc).__name__, message=str(exc)))
            result['snapshot_verified']=False
            break  # No stale-PID best-effort signals when identity cannot be verified.
        if not live:
            result['complete']=True
            break
        if time.monotonic()-started >= timeout_seconds:
            break
        groups = sorted({node['group'] for node in live.values()} - {os.getpgrp()},
            key=lambda group:max(_depth(pid,known) for pid,node in live.items() if node['group']==group), reverse=True)
        targets=[('group',group) for group in groups]
        targets += [('pid',pid) for pid,node in sorted(live.items(),key=lambda item:_depth(item[0],known),reverse=True)
                    if node['group']==os.getpgrp() and pid!=os.getpid()]
        for kind,target in targets:
            try:
                latest, owned_now=refresh()
            except Exception as exc:
                result['verification_errors'].append(dict(type=type(exc).__name__,message=str(exc)))
                continue
            if kind=='group':
                members={pid:node for pid,node in latest.items() if node['group']==target and _living(node)}
                if not members:continue
                if target==os.getpgrp() or any(pid not in owned_now for pid in members):
                    result['signal_errors'].append(dict(kind=kind,target=target,error='unsafe_group_membership',
                        live_owned_after=sorted(pid for pid in members if pid in owned_now)))
                    continue
            else:
                if target not in owned_now or not _living(owned_now[target]) or target==os.getpid():continue
            try:
                if kind=='group':os.killpg(target,signal.SIGKILL)
                else:os.kill(target,signal.SIGKILL)
                field='groups_signalled' if kind=='group' else 'pids_signalled'
                if target not in result[field]:result[field].append(target)
            except OSError as exc:
                error=dict(kind=kind,target=target,error=type(exc).__name__,errno=exc.errno,message=str(exc))
                # EPERM can race with another successful tree signal or process
                # death. Only a fresh birth/state check can decide the outcome.
                try:
                    _,after=refresh()
                    error['live_owned_after']=sorted(pid for pid,node in after.items()
                        if _living(node) and (node['group']==target if kind=='group' else pid==target))
                    error['outcome']='still_live' if error['live_owned_after'] else 'gone_or_zombie'
                except Exception as check:
                    error['outcome']='unverified'
                    error['verification_error']=type(check).__name__
                result['signal_errors'].append(error)
        time.sleep(min(.1,max(0.,timeout_seconds-(time.monotonic()-started))))
    result['wall_seconds']=time.monotonic()-started
    result['known']=known
    return result


def live_recorded(record):
    known = {int(pid):node for pid,node in record.get('known',{}).items()}
    rows = snapshot()
    return [pid for pid,node in rows.items() if pid in known and known[pid]['born']==node['born'] and _living(node)]


def run(command, stdout, stderr, *, environment, timeout_seconds, rss_limit_bytes, checkpoint):
    process = subprocess.Popen(command,stdout=stdout,stderr=stderr,env=environment,start_new_session=True)
    started, peak, status, known = time.monotonic(),0,'completed',{}
    monitor_error=None; interrupted=None; cleanup_result=None
    try:
        while True:
            rows = snapshot(); current = owned(rows,process.pid,known)
            known.update(current)
            rss = sum(node['rss_bytes'] for node in current.values()); peak=max(peak,rss)
            write_json(checkpoint,{'root_pid':process.pid,'known':known,'observed_peak_tree_rss_bytes':peak,
                                   'wall_seconds':time.monotonic()-started})
            code = process.poll()
            if code is not None:
                if any(pid!=process.pid and _living(node) for pid,node in current.items()):
                    status='failed_surviving_descendants'
                break
            if time.monotonic()-started > timeout_seconds:
                status='timed_out';break
            if rss > rss_limit_bytes:
                status='memory_limit_exceeded';break
            time.sleep(.2)
    except BaseException as exc:
        monitor_error=dict(type=type(exc).__name__,message=str(exc))
        status='failed_tree_monitor'
        if isinstance(exc,(KeyboardInterrupt,SystemExit)):interrupted=exc
    # No blind killpg in finally: process.poll() and a stale group number cannot
    # establish live ownership. cleanup handles all signals and their races.
    cleanup_result=cleanup(known,root_pid=process.pid if process.poll() is None else None)
    known=cleanup_result.pop('known')
    try:
        code=process.wait(timeout=1.)
    except subprocess.TimeoutExpired:
        code=None
    if not cleanup_result['complete'] or code is None:
        status='failed_cleanup_incomplete'
    elif status=='completed' and code!=0:
        status='failed'
    result={'status':status,'process_exit_code':code,'wall_seconds':time.monotonic()-started,
            'observed_peak_tree_rss_bytes':peak,'owned_groups_killed':cleanup_result['groups_signalled'],
            'cleanup':cleanup_result,'monitor_error_type':monitor_error['type'] if monitor_error else None,
            'monitor_error':monitor_error,'processes_observed':len(known),
            'surviving_owned_pids':cleanup_result['surviving_owned_pids'],
            'memory_scope':'sampled RSS sum of observed owned descendants across nested sessions; not isolated GPU memory or an OS hard cap',
            'limitations':'0.2s sampling can miss transient peaks; process birth uses ps lstart resolution; successful cleanup means verified no live owned PID/birth pairs, not permission errors ignored or OS-enforced resource isolation'}
    try:write_json(checkpoint,dict(root_pid=process.pid,known=known,result=result))
    except OSError as exc:
        result['checkpoint_error']=dict(type=type(exc).__name__,message=str(exc))
        if result['status']=='completed':result['status']='failed_checkpoint'
    if interrupted is not None:raise interrupted
    return result
