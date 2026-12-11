"""Bounded read-only operations through the user's official Kaggle CLI."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from core import Stop, now, project, require, safe_id, sha, write


def invoke(cli, args, timeout):
    result = {'args': args}
    if not cli:
        return {**result, 'error': 'Official Kaggle CLI is missing from PATH'}
    if timeout <= 0:
        return {**result, 'error': 'Operation time budget exhausted'}
    try:
        proc = subprocess.run([cli, *args], capture_output=True, text=True,
                              errors='replace', timeout=timeout)
    except subprocess.TimeoutExpired:
        return {**result, 'error': 'timeout; review before retrying'}
    except OSError:
        return {**result, 'error': 'CLI could not start; check its executable and interpreter'}
    result['returncode'] = proc.returncode
    if proc.returncode:
        diagnostic = proc.stderr+'\n'+proc.stdout
        missing = re.search(r"No module named ['\"]([A-Za-z0-9_.]+)['\"]", diagnostic)
        if missing:
            result['error'] = f'CLI dependency missing: {missing.group(1)}'
        elif 'PermissionError' in proc.stderr:
            result['error'] = 'CLI could not access its local configuration directory; inspect the configured path'
        elif re.search(r'\b(?:401|403)\b|authenticat|credential|access token', diagnostic, re.IGNORECASE):
            result['error'] = 'CLI authentication or resource access is unavailable; verify it in the official client'
        elif 'usage:' in diagnostic and proc.returncode==2:
            result['error'] = 'Installed CLI rejected these arguments; inspect subcommand help'
        else:
            result['error'] = 'CLI failed; inspect account access, rules and installed command in the official client'
        return result
    result['truncated'] = len(proc.stdout) > 100000
    result['stdout'] = proc.stdout[:100000]
    return result


def recon(root, slug):
    p, _, _ = project(root)
    safe_id(slug)
    cli = shutil.which('kaggle')
    deadline = time.monotonic() + 60

    def step(*args):
        return invoke(cli, list(args), min(15, deadline-time.monotonic()))

    version = step('--version')
    help_result = step('competitions', '--help') if version.get('returncode') == 0 else {}
    available = help_result.get('stdout', '')
    results = []
    inventory_complete = False
    if re.search(r'\bfiles\b', available):
        item = step('competitions', 'files', slug)
        text = item.get('stdout', '')
        # The client can emit an opaque next page token ahead of the listing.
        more = re.search(r'^Next Page Token\s*=', text, re.MULTILINE) is not None
        item['stdout'] = re.sub(r'^Next Page Token\s*=.*\n?', '', text, flags=re.MULTILINE)
        inventory_complete = (item.get('returncode') == 0 and bool(text.strip())
                              and not (item.get('truncated') or more))
        results.append(item)
    if re.search(r'\bpages\b', available):
        pages_help = step('competitions', 'pages', '--help')
        text = pages_help.get('stdout', '')
        if '--page-name' in text and '--content' in text:
            route = ['competitions', 'pages', slug]
            if re.search(r'\{list[,}]', text):
                route.append('list')
            for page in ('description', 'evaluation', 'rules'):
                results.append(step(*route, '--page-name', page, '--content'))
        else:
            results.append({'args': pages_help['args'], 'error': pages_help.get('error') or 'Installed CLI lacks page-content flags'})
    receipt = {'complete': inventory_complete and len(results) == 4 and all(
        r.get('returncode') == 0 and r.get('stdout', '').strip() and not r.get('truncated') for r in results),
        'inventory_complete': inventory_complete, 'slug': slug, 'date': now(),
        'version': version, 'capabilities': help_result, 'results': results,
        'boundary': 'One bounded files page and named competition pages. Verify source and rules manually.'}
    write(p / ('reconnaissance.json' if receipt['complete'] else 'reconnaissance-attempt.json'), receipt)
    if version.get('returncode') != 0:
        raise Stop(version['error'])
    return receipt


def kernel_status(cli, kernel):
    result = invoke(cli, ['kernels', 'status', kernel], 15)
    output = result.pop('stdout', '')
    match = re.search(r'^'+re.escape(kernel)+r' has status "(?:KernelWorkerStatus\.)?([a-zA-Z_]+)"\s*$', output, re.MULTILINE)
    # The following line can contain an arbitrary failure message from the server.
    status = match.group(1).lower() if match else None
    if status not in {'complete','completed','running','queued','pending','error','failed','cancelled','canceled','new_script','cancel_acknowledged','cancel_requested'}:
        status = None
    return {**result, 'status': status, 'complete': status in {'complete','completed'},
            'kernel': kernel, 'date': now()}


def remote(root, action, kernel, name=None, filename=None):
    p, _, _ = project(root)
    require(re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/[1-9][0-9]*', kernel),
            'Provide a pinned Kaggle notebook ref: owner/slug/version')
    if action == 'fetch':
        require(name and filename and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', filename)
                and filename!='receipt.json' and not filename.endswith('.log'),
                'Fetch requires an output ID and one exact root-level artifact filename')
        destination = p/'remote_outputs'/safe_id(name)
        require(not destination.exists(), 'Remote output ID already exists; inspect its receipt')
    cli = shutil.which('kaggle')
    version = invoke(cli, ['--version'], 10)
    if version.get('returncode') != 0:
        raise Stop(version['error'])
    status = {**kernel_status(cli, kernel), 'cli_version': version['stdout'].strip()}
    if action == 'status':
        return status
    require(status['complete'], 'Pinned notebook version has no confirmed successful result; query status first')
    help_result = invoke(cli, ['kernels','output','--help'], 10)
    require('--file-pattern' in help_result.get('stdout',''), 'Installed CLI does not support targeted output downloads')
    destination.parent.mkdir(exist_ok=True)
    require(destination.parent.resolve().is_relative_to(p), 'Remote output directory must remain inside the project')
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.fetch-') as temporary:
        staged = Path(temporary)/'outputs'
        staged.mkdir()
        result = invoke(cli,['kernels','output',kernel,'-p',str(staged),'--file-pattern','^'+re.escape(filename)+'$'],45)
        artifact = staged/filename
        require(result.get('returncode')==0, result.get('error','Output download failed'))
        incidental_log = staged/(kernel.split('/')[1]+'.log')
        require(set(staged.iterdir()) <= {artifact, incidental_log} and artifact.is_file() and not artifact.is_symlink(),
                'Downloaded outputs do not match the requested single file')
        incidental_log.unlink(missing_ok=True)
        receipt = {**status, 'artifact': filename, 'sha256':sha(artifact),'bytes':artifact.stat().st_size}
        write(staged/'receipt.json',receipt)
        staged.rename(destination)
    return receipt
