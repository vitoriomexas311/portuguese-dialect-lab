"""Check repository paths in committed Markdown; never request external URLs.

Code examples, external URLs, private runtime artifacts and fragments have
separate scopes. A passing path check does not validate remote pages/anchors.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

from ptdialect.io import revision, utcnow, write_json


def visible_markdown(value):
    output, fence = [], None
    for line in value.splitlines():
        marker = re.match(r'^\s*(`{3,}|~{3,})', line)
        if marker:
            char = marker.group(1)[0]
            fence = None if fence == char else char if fence is None else fence
            continue
        if fence is None:
            output.append(re.sub(r'`[^`]*`', '', line))
    return '\n'.join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    args = parser.parse_args()
    root = Path.cwd().resolve()
    files = {p for p in subprocess.check_output(['git','ls-files','-z'],text=True).split('\0') if p}
    documents = sorted(p for p in files if p.endswith('.md'))
    rows = []
    for name in documents:
        raw = subprocess.check_output(['git','show','HEAD:' + name],text=True)
        for match in re.finditer(r'!?\[[^\]]*\]\((<[^>]+>|[^\s)]+)(?:\s+"[^"]*")?\)', visible_markdown(raw)):
            target = match.group(1).strip('<>')
            parsed = urlsplit(target)
            row = dict(document=name,target=target)
            if parsed.scheme or parsed.netloc:
                row['status'] = 'external_not_requested'
            elif not parsed.path:
                row['status'] = 'fragment_not_checked'
            else:
                path = (root / name).parent / unquote(parsed.path)
                resolved = path.resolve()
                if not resolved.is_relative_to(root):
                    row['status'] = 'outside_repository_not_read'
                else:
                    relative = resolved.relative_to(root).as_posix()
                    if relative.startswith('.artifacts/'):
                        row['status'] = 'private_runtime_reference_not_read'
                    elif relative in files:
                        row['status'] = 'tracked_path_exists'
                    elif resolved.is_dir() and any(p.startswith(relative.rstrip('/') + '/') for p in files):
                        row['status'] = 'tracked_directory_exists'
                    else:
                        row['status'] = 'missing_or_untracked_repository_path'
                    row['resolved_path'] = relative
                if parsed.fragment:
                    row['fragment_validation'] = 'not_performed'
            rows.append(row)
    counts = Counter(r['status'] for r in rows)
    result = dict(schema='committed-markdown-path-check-v1',created_at=utcnow(),source_commit=revision(),
        status='needs_review' if counts['missing_or_untracked_repository_path'] else 'passed_path_scope',
        documents=len(documents),counts=dict(counts),links=rows,
        limitations='Path existence only; fenced/inline code excluded; no remote request, private artifact read or anchor validation.')
    write_json('results/infrastructure/markdown-path-check.json',result)
    print(json.dumps({k:result[k] for k in ('status','documents','counts')}))
    if args.strict and counts['missing_or_untracked_repository_path']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
