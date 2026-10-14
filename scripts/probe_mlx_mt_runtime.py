"""Two fixed synthetic strings: functional generation, never corpus quality."""
import json
from pathlib import Path
import time
import uuid

from ptdialect.io import revision, utcnow, write_json
from ptdialect.mlx_mt import MLXTranslationAdapter

output = Path('results/infrastructure/mlx-mt-flat-token-generation-smoke.v2.json')
if output.exists():
    raise FileExistsError('Retain every smoke attempt; use a new version')
private = Path('.artifacts/functional-mt-smoke') / uuid.uuid4().hex
private.mkdir(parents=True)
report = dict(schema='mlx-mt-functional-generation-smoke-v1', status='running',
    created_at=utcnow(), code_commit=revision(), private_output=str(private),
    requested_strings=2, corpus_or_references_opened=False, quality_evaluated=False,
    scope='Fixed synthetic greetings/numbers verify actual execution only; no accuracy score.')
started = time.monotonic()
adapter = None
try:
    adapter = MLXTranslationAdapter()
    batch = adapter.translate_batch(['Olá, mundo.', 'O número é sete.'])
    write_json(private / 'outputs.json', batch)
    report.update(status='completed', completed_strings=len(batch['translations']),
        runtime=batch['metadata'], identity=adapter.identity)
    assert report['completed_strings'] == 2
except Exception as exc:
    report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
finally:
    if adapter is not None:
        adapter.close()
    report['wall_seconds'] = time.monotonic() - started
    write_json(output, report)
print(json.dumps({key: report[key] for key in ('status', 'completed_strings', 'error') if key in report}))
if report['status'] != 'completed':
    raise SystemExit(2)
