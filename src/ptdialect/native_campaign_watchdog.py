"""Owned process-tree watchdog, including native children that create new sessions."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import time

from .io import write_json


def snapshot():
    result = subprocess.run(['ps','-axo','pid=,ppid=,pgid=,rss=,stat=,lstart='],check=True,capture_output=True,text=True)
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


def cleanup(known):
    try:
        live = {pid:node for pid,node in snapshot().items() if pid in known and known[pid]['born']==node['born']}
    except Exception:
        live = known  # Monitoring failure: best-effort cleanup of previously observed owned groups.
    groups = {node['group'] for node in live.values()} - {os.getpgrp()}
    def depth(pid):
        seen=set();value=0
        while pid in known and pid not in seen:
            seen.add(pid);pid=known[pid]['parent'];value+=1
        return value
    ordered=sorted(groups,key=lambda group:max(depth(pid) for pid,node in live.items() if node['group']==group),reverse=True)
    # Kill deepest groups first: reparenting a grandchild by killing its parent
    # first can remove signal permission in this host's process-control scope.
    for group in ordered:
        try: os.killpg(group,signal.SIGKILL)
        except ProcessLookupError: pass
    # A descendant in the supervisor's own group is never a reason to kill that entire group.
    for pid,node in live.items():
        if node['group']==os.getpgrp() and pid != os.getpid():
            try: os.kill(pid,signal.SIGKILL)
            except ProcessLookupError: pass
    return ordered


def live_recorded(record):
    known = {int(pid):node for pid,node in record.get('known',{}).items()}
    rows = snapshot()
    return [pid for pid,node in rows.items() if pid in known and known[pid]['born']==node['born'] and not node.get('state','').startswith('Z')]


def run(command, stdout, stderr, *, environment, timeout_seconds, rss_limit_bytes, checkpoint):
    process = subprocess.Popen(command,stdout=stdout,stderr=stderr,env=environment,start_new_session=True)
    started, peak, status, known = time.monotonic(),0,'completed',{}
    killed, monitor_error = [],None
    try:
        while True:
            rows = snapshot(); current = owned(rows,process.pid,known)
            known.update(current)
            rss = sum(node['rss_bytes'] for node in current.values()); peak=max(peak,rss)
            write_json(checkpoint,{'root_pid':process.pid,'known':known,'observed_peak_tree_rss_bytes':peak,
                                   'wall_seconds':time.monotonic()-started})
            code = process.poll()
            if code is not None:
                remaining = {pid:node for pid,node in current.items() if pid != process.pid and not node.get('state','').startswith('Z')}
                if remaining:
                    status='failed_surviving_descendants';killed=cleanup(known)
                break
            if time.monotonic()-started > timeout_seconds:
                status='timed_out';killed=cleanup(known);break
            if rss > rss_limit_bytes:
                status='memory_limit_exceeded';killed=cleanup(known);break
            time.sleep(.2)
    except BaseException as exc:
        monitor_error=type(exc).__name__
        try:killed=cleanup(known)
        finally:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        if isinstance(exc,(KeyboardInterrupt,SystemExit)):
            process.wait();raise
        status='failed_tree_monitor'
    finally:
        if status != 'completed' and process.poll() is None:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        code=process.wait()
    cleanup_started=time.monotonic()
    try:
        survivors=live_recorded({'known':known})
        while survivors and time.monotonic()-cleanup_started < 5:
            cleanup(known);time.sleep(.1);survivors=live_recorded({'known':known})
    except Exception:
        cleanup(known);survivors=list(known)
    if survivors:status='failed_cleanup_incomplete'
    if status=='completed' and code != 0:status='failed'
    return {'status':status,'process_exit_code':code,'wall_seconds':time.monotonic()-started,
            'observed_peak_tree_rss_bytes':peak,'owned_groups_killed':killed,
            'monitor_error_type':monitor_error,'processes_observed':len(known),
            'surviving_owned_pids':survivors,
            'memory_scope':'sampled RSS sum of observed owned descendants across nested sessions; not isolated GPU memory or an OS hard cap',
            'limitations':'0.2s sampling can miss transient peaks; unexpected external supervisor termination is not an OS-enforced resource boundary'}
