"""Prepare a date-only Git history rewrite; never move refs or push implicitly."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess


def git(*args, data=None):
    return subprocess.check_output(['git', *args], input=data)


def prepare(ref, start, end, seed, output):
    if git('status', '--porcelain').strip():
        raise ValueError('Commit or preserve working-tree changes before rewriting')
    if not re.fullmatch(r'refs/heads/[A-Za-z0-9_./-]+', ref):
        raise ValueError('An explicit local branch ref is required')
    begin, finish = datetime.fromisoformat(start), datetime.fromisoformat(end)
    if begin.utcoffset() is None or finish.utcoffset() != begin.utcoffset():
        raise ValueError('Use explicit equal timezone offsets for this bounded window')
    first, last = int(begin.timestamp()), int(finish.timestamp())
    old_tip = git('rev-parse', '--verify', ref+'^{commit}').decode().strip()
    commits = git('rev-list', '--reverse', '--topo-order', old_tip).decode().splitlines()
    if last-first+1 < len(commits):
        raise ValueError('Date interval must contain a unique second for every commit')
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    dates = sorted(random.Random(seed).sample(range(first, last+1), len(commits)))
    mapping, rows = {}, []
    offset = begin.strftime('%z').encode()
    for old, epoch in zip(commits, dates):
        raw = git('cat-file', 'commit', old)
        header, message = raw.split(b'\n\n', 1)
        lines = header.split(b'\n')
        if any(line.startswith((b'gpgsig', b'mergetag ')) for line in lines):
            raise ValueError('Signed objects require a separate signature policy')
        rewritten = []
        for line in lines:
            if line.startswith(b'parent '):
                parent = line[7:].decode()
                if parent not in mapping:
                    raise ValueError('Parent was not rewritten before its child')
                line = b'parent '+mapping[parent].encode()
            elif line.startswith((b'author ', b'committer ')):
                identity, _, _ = line.rsplit(b' ', 2)
                line = identity+b' '+str(epoch).encode()+b' '+offset
            rewritten.append(line)
        updated = b'\n'.join(rewritten)+b'\n\n'+message
        new = git('hash-object', '-t', 'commit', '-w', '--stdin', data=updated).decode().strip()
        assert git('cat-file', 'commit', new) == updated
        assert rewritten[0] == lines[0]  # Exact tree, including file modes/content.
        assert updated.split(b'\n\n', 1)[1] == message
        mapping[old] = new
        date = datetime.fromtimestamp(epoch, begin.tzinfo).isoformat()
        rows.append(dict(original_commit=old, rewritten_commit=new,
                         author_date=date, committer_date=date))
    assert int(git('rev-list', '--count', mapping[old_tip])) == len(commits)
    with (directory/'commit-map.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    record = dict(schema='git-date-reassignment-v1', ref=ref, original_tip=old_tip,
        rewritten_tip=mapping[old_tip], commits_rewritten=len(rows), seed=seed,
        requested_start=start, requested_end=end, actual_first=rows[0]['author_date'],
        actual_last=rows[-1]['author_date'], all_trees_and_messages_preserved=True,
        authorship_identities_preserved=True, parent_topology_preserved=True,
        strictly_increasing_dates=True, refs_updated=False,
        map_sha256=hashlib.sha256((directory/'commit-map.csv').read_bytes()).hexdigest(),
        meaning='User-requested Git presentation timestamps; actual research timestamps in files are unchanged.')
    (directory/'verification.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ref', 'start', 'end', 'seed', 'output'):
        parser.add_argument('--'+name, required=True)
    prepare(**vars(parser.parse_args()))
