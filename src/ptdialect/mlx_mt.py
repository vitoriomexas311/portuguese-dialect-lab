"""Experimental batch text-MT wrapper using a pinned, separately isolated MLX worker."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import threading
import time
import uuid

from . import mlx_mt_worker as worker
from .io import read_committed_json, write_json


class MLXMTError(RuntimeError):
    pass


def _group_rss_bytes(pgid):
    result = subprocess.run(['ps', '-axo', 'pgid=,rss='], text=True, capture_output=True, check=True)
    return sum(int(rss) * 1024 for group, rss in (line.split() for line in result.stdout.splitlines() if line.strip())
               if int(group) == pgid)


def _terminate(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _run_bounded(command, stdout, stderr, *, environment, timeout_seconds, rss_limit_bytes):
    """RSS is observed process-group RSS; abort on observed excess, not an OS hard limit."""
    process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=environment, start_new_session=True)
    started, peak, status = time.monotonic(), 0, 'completed'
    try:
        while process.poll() is None:
            if time.monotonic() - started > timeout_seconds:
                status = 'timed_out'; _terminate(process); break
            try:
                rss = _group_rss_bytes(process.pid)
            except Exception:
                status = 'failed_rss_monitor'; _terminate(process); break
            peak = max(peak, rss)
            if rss > rss_limit_bytes:
                status = 'memory_limit_exceeded'; _terminate(process); break
            time.sleep(0.2)
        code = process.wait()
    except BaseException:
        _terminate(process)
        raise
    if status == 'completed' and code != 0:
        status = 'failed'
    return {'status': status, 'process_exit_code': code, 'subprocess_wall_seconds': time.monotonic()-started,
            'observed_process_group_peak_rss_bytes': peak,
            'rss_scope': 'ps process-group RSS sampled every 0.2 s; abort above bound; not isolated GPU memory or an OS hard cap'}


class MLXTranslationAdapter:
    """One isolated model lifetime per batch; .translate reloads for every call."""
    load_seconds = None

    def __init__(self, *, model_evidence='results/infrastructure/qwen3-mt-staged.json',
                 environment_evidence='results/infrastructure/mlx-mt-environment.json',
                 experiment='configs/qwen3-mt-experiment.v1.json',
                 evidence_root='.artifacts/mlx-mt', timeout_seconds=300):
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not 1 <= timeout_seconds <= 3600:
            raise ValueError('Explicit batch wall budget must be an integer from 1 to 3600 seconds; probe default 300')
        recipe = read_committed_json(experiment)
        source_names = {'mlx_mt.py','mlx_mt_worker.py','mlx_mt_study.py'}
        if (recipe.get('kind') != 'isolated-Qwen3-MT-development-experiment'
                or set(recipe.get('source_sha256',{})) != source_names
                or recipe.get('system_prompt') != worker.SYSTEM_PROMPT):
            raise MLXMTError('Require the committed fixed MT experiment recipe')
        if any(worker.sha(Path(__file__).parent/name) != value for name,value in recipe['source_sha256'].items()):
            raise MLXMTError('MT source differs from the committed experiment pins')
        if (worker.sha(model_evidence) != recipe['model_evidence_sha256']
                or worker.sha(environment_evidence) != recipe['environment_evidence_sha256']):
            raise MLXMTError('Model/runtime metadata differs from the committed experiment pins')
        self.model_report = read_committed_json(model_evidence)
        self.environment_report = read_committed_json(environment_evidence)
        self.model_path = Path(self.model_report['path']).resolve()
        self.environment_path = Path(self.environment_report['environment']).resolve()
        self.python = self.environment_path/'bin/python'
        if not self.python.is_file():
            raise MLXMTError('Create the separately pinned mlx-mt environment first; no install fallback')
        model = self.model_report['model']
        if (self.model_report.get('status') != 'staged_hash_verified'
                or model.get('repository') != 'mlx-community/Qwen3-4B-Instruct-2507-4bit'
                or model.get('revision') != '50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b'
                or model.get('revision_kind') != 'huggingface_git_commit'
                or self.environment_report.get('revision_kind') != 'package_versions_and_installed_file_sha256'):
            raise MLXMTError('Staged model/backend identity differs from the explicit candidate')
        started = time.monotonic(); worker.verify_files(self.model_path, model['files'])
        self.validation_seconds = time.monotonic()-started
        self.timeout_seconds = timeout_seconds
        self.root = Path(evidence_root).resolve()/uuid.uuid4().hex
        self._lock, self._closed = threading.Lock(), False
        self.last_metadata = None
        self.identity = {'backend': 'isolated MLX-LM text translation', 'model': model,
                         'experiment_sha256':worker.sha(experiment), 'experiment_source_sha256':recipe['source_sha256'],
                         'backend_revision_kind': self.environment_report['revision_kind'],
                         'environment_identity': self.environment_report,
                         'worker_sha256': worker.sha(worker.__file__), 'wrapper_sha256': worker.sha(__file__),
                         'system_prompt': worker.SYSTEM_PROMPT,
                         'decode': {'temperature':0,'max_new_tokens':256,'max_input_tokens':1024},
                         'load_seconds':None,'context_lifetime':'one model load per translate_batch; translate reloads per call',
                         'validation_seconds':self.validation_seconds}

    def translate_batch(self, texts):
        items = worker.hypotheses({'asr_hypotheses':texts})
        with self._lock:
            if self._closed:
                raise MLXMTError('Experimental translation adapter is closed')
            output = self.root/uuid.uuid4().hex
            output.mkdir(parents=True)
            source = output/'asr-hypotheses.json'
            write_json(source, {'asr_hypotheses':items})
            spec = {'kind':'isolated-qwen3-mt-batch','worker_sha256':self.identity['worker_sha256'],
                    'wrapper_sha256':self.identity['wrapper_sha256'],'system_prompt':worker.SYSTEM_PROMPT,
                    'decode':self.identity['decode'],'model_path':str(self.model_path),
                    'model_identity':self.model_report['model'], 'environment_identity':self.environment_report,
                    'mlx_memory_limit_bytes':worker.MEMORY_LIMIT_BYTES,
                    'input_path':str(source),'output_dir':str(output)}
            spec_path = output/'worker-spec.json'; write_json(spec_path,spec)
            if platform.system() != 'Darwin' or not Path('/usr/bin/time').is_file():
                raise MLXMTError('This candidate requires the audited macOS/Metal worker; no platform fallback')
            command = ['/usr/bin/time','-l',str(self.python),'-I',str(Path(worker.__file__).resolve()),str(spec_path)]
            environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                               HF_HUB_DISABLE_TELEMETRY='1', HF_DATASETS_OFFLINE='1', PYTHONNOUSERSITE='1',
                               TOKENIZERS_PARALLELISM='false')
            # Do not let launch-time search paths replace the declared isolated environment.
            for name in ('PYTHONPATH','PYTHONHOME'):
                environment.pop(name,None)
            with (output/'stdout.log').open('w') as stdout, (output/'stderr.log').open('w') as stderr:
                process = _run_bounded(command,stdout,stderr,environment=environment,
                                       timeout_seconds=self.timeout_seconds,rss_limit_bytes=worker.MEMORY_LIMIT_BYTES)
            report_path = output/'worker-report.json'
            report = json.loads(report_path.read_text()) if report_path.exists() else {}
            logs = (output/'stderr.log').read_text(errors='replace')
            match = re.search(r'(\d+)\s+maximum resident set size',logs)
            metadata = {'process':process,'worker':report,'identity':self.identity,
                        'private_output':str(output),'native_peak_rss_bytes':int(match.group(1)) if match else None,
                        'native_peak_rss_scope':'macOS time -l Python worker; process-group samples have a different scope'}
            self.last_metadata = metadata
            write_json(output/'parent-report.json',metadata)
            complete = report.get('status') == 'completed' and report.get('completed') == report.get('expected') == len(items)
            if process['status'] != 'completed' or process['process_exit_code'] != 0 or not complete:
                raise MLXMTError(f'No complete translation batch: {process["status"]}/{report.get("status")}; partial evidence {output}')
            if report.get('worker_sha256') != self.identity['worker_sha256']:
                raise MLXMTError('Executed worker source differs from the pinned candidate')
            if (report.get('model_identity') != self.model_report['model']
                    or report.get('environment_identity') != self.environment_report
                    or report.get('system_prompt') != worker.SYSTEM_PROMPT
                    or report.get('decode') != self.identity['decode']):
                raise MLXMTError('Executed model/runtime/prompt/decoder differs from the pinned candidate')
            if any(t.strip() for t in items) and report.get('metal_execution_verified') is not True:
                raise MLXMTError('Successful explicit Metal generation was not proved; fallback is forbidden')
            if any(t.strip() for t in items):
                proof = report.get('device_proof', {})
                if (proof.get('backend') != 'MLX Metal explicit GPU stream'
                        or 'gpu' not in proof.get('default_device', '').lower()
                        or 'gpu' not in proof.get('generation_stream', '').lower()
                        or not proof.get('device_info') or proof.get('cpu_fallback_permitted') is not False):
                    raise MLXMTError('Actual successful GPU-stream proof is incomplete')
            rows = json.loads((output/'translations.json').read_text())
            if len(rows) != len(items) or [r.get('index') for r in rows] != list(range(len(items))):
                raise MLXMTError('Complete translation output count/order differs from the ASR input batch')
            if any(not isinstance(r.get('translation'),str) or r.get('finish_reason') not in {'stop','length','empty_source'} for r in rows):
                raise MLXMTError('Invalid/incomplete generated strings; cannot score a full quality batch')
            if any(not isinstance(r.get('generated_tokens'), int) or not 0 <= r['generated_tokens'] <= 256
                   or (r['finish_reason'] == 'length' and r['generated_tokens'] != 256)
                   or r.get('reached_token_cap') != (r['finish_reason'] == 'length') for r in rows):
                raise MLXMTError('Generated token/stop metadata differs from the fixed experiment')
            return {'translations':[r['translation'] for r in rows], 'metadata':metadata}

    def translate(self,text):
        """Convenience API: a new worker/model load for this one call."""
        return self.translate_batch([text])['translations'][0]

    def close(self):
        with self._lock:  # Waits for the synchronous worker and timeout cleanup.
            self._closed = True
