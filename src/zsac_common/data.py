"""Stage explicitly selected video files without decoding or preprocessing them."""
import hashlib
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, build_opener


class HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != 'https' or target.username or target.password:
            raise ValueError('Download redirect must remain HTTPS without user credentials')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(url, *, timeout):
    return build_opener(HTTPSRedirects()).open(url, timeout=timeout)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def selection_plan(config, output):
    config = Path(config).expanduser().absolute()
    output = Path(output).expanduser().absolute()
    content = json.loads(config.read_text())
    samples = content.get('samples') if isinstance(content, dict) else None
    if not isinstance(samples, list) or not samples:
        raise ValueError('Selection config needs a nonempty samples array')
    plan = []
    targets = set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError('Each selected sample must be an object')
        if set(sample) - {'action', 'source', 'sha256', 'metadata'}:
            raise ValueError('Unknown selection field; preprocessing belongs to the native loader')
        if not isinstance(sample.get('metadata', {}), dict):
            raise ValueError('metadata must be an object')
        action, source, sha = (sample.get(key) for key in ('action', 'source', 'sha256'))
        if not isinstance(action, str) or action in ('', '.', '..') or '/' in action or '\\' in action or action != action.strip():
            raise ValueError('action must be an unchanged single directory name')
        if not isinstance(source, str) or not source:
            raise ValueError('source must be a local file path or an HTTPS URL')
        if not isinstance(sha, str) or re.fullmatch(r'[0-9a-fA-F]{64}', sha) is None:
            raise ValueError('Every sample requires its expected SHA256')
        remote = '://' in source
        if remote:
            url = urlsplit(source)
            if url.scheme != 'https' or not url.netloc or url.username or url.password:
                raise ValueError('Remote sources must be HTTPS URLs without embedded credentials')
            name = Path(unquote(url.path)).name
        else:
            path = Path(source).expanduser()
            if not path.is_absolute():
                path = config.parent / path
            source = str(path.absolute())
            name = path.name
        if name in ('', '.', '..') or '/' in name or '\\' in name:
            raise ValueError('source must have a usable filename; automatic renaming is not performed')
        destination = output / action / name
        if destination in targets:
            raise ValueError(f'Duplicate destination: {destination}')
        targets.add(destination)
        plan.append({'action': action, 'source': source, 'remote': remote,
                     'sha256': sha.lower(), 'destination': str(destination),
                     'metadata': sample.get('metadata', {})})
    return plan


def public_plan(plan):
    """Keep signed URL query parameters out of receipts and console output."""
    result = []
    for item in plan:
        row = dict(item)
        if row['remote']:
            url = urlsplit(row['source'])
            row['source'] = urlunsplit((url.scheme, url.netloc, url.path, '', ''))
            row['source_query_omitted'] = bool(url.query or url.fragment)
        result.append(row)
    return result


def stage_selection(config, output, *, dry_run=False, file_mode=0o600):
    if not isinstance(file_mode, int) or not 0 <= file_mode <= 0o777:
        raise ValueError('file_mode must be ordinary permission bits (0000-0777)')
    plan = selection_plan(config, output)
    suffixes = {'.mp4', '.avi', '.mov', '.webm', '.flv', '.mjpeg', '.mkv'}
    skipped = [row['destination'] for row in plan if Path(row['destination']).suffix not in suffixes]
    summary = {
        'counts_by_action': dict(Counter(row['action'] for row in plan)),
        'zeroscope_eligible_counts_by_action': dict(Counter(row['action'] for row in plan if Path(row['destination']).suffix in suffixes)),
        'warnings': ['ZeroScope motion loaders will ignore filenames: ' + ', '.join(skipped)] if skipped else [],
        'new_file_mode': format(file_mode, '04o'),
    }
    if dry_run:
        return {'status': 'planned', 'samples': public_plan(plan), **summary}
    output = Path(output).expanduser().absolute()
    expected = {Path(item['destination']) for item in plan}
    if any(not path.resolve().is_relative_to(output.resolve()) for path in expected):
        raise ValueError('A destination symlink escapes the output directory')
    if output.exists():
        if any(path.is_symlink() for path in output.rglob('*')):
            raise ValueError('Output contains a symlink; use a dedicated staging directory')
        existing = {p for p in output.rglob('*') if p.is_file() and p != output / 'selection.json'}
        if existing - expected:
            raise ValueError('Output contains files outside this selection; use a separate output directory')
    for item in plan:
        destination = Path(item['destination'])
        if destination.exists():
            if file_sha256(destination) != item['sha256']:
                raise ValueError(f'Existing destination checksum differs: {destination}')
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.zsac-prepare-', suffix='.partial', delete=False) as file:
                temporary = Path(file.name)
                stream = open_https(item['source'], timeout=60) if item['remote'] else Path(item['source']).open('rb')
                with stream:
                    if item['remote'] and hasattr(stream, 'geturl') and urlsplit(stream.geturl()).scheme != 'https':
                        raise ValueError('Download redirected outside HTTPS')
                    shutil.copyfileobj(stream, file, length=1024 * 1024)
            if file_sha256(temporary) != item['sha256']:
                raise ValueError(f'Source checksum differs: {destination.name}')
            os.chmod(temporary, file_mode)
            # Never overwrite a file created by another preparation process.
            os.link(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    result = {'status': 'prepared', 'samples': public_plan(plan), **summary}
    (output / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
