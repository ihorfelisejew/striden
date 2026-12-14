"""Inspect the source package without creating or staging a project repository."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import ast
import json
import hashlib
import os
import re
import subprocess
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    'README.md', '.gitignore', '.gitattributes',
    'notebooks/01_prepare_dataset.ipynb', 'notebooks/02_train_model.ipynb',
    'notebooks/03_export_results_to_site.ipynb', 'notebooks/04_use_model.ipynb',
    'notebooks/05_lora_fewshot_experiment.ipynb', 'notebooks/06_train_fewshot_lora.ipynb',
    'absa/train57.py', 'absa/site_export.py', 'data/model57/train.jsonl',
    'data/model57/dev.jsonl', 'outputs/model57/dev/predictions.jsonl',
    'models/model57/manifest.json', 'storefront/catalog.json',
    'storefront/analysis/model57.json', 'storefront/ASSET_SOURCES.json',
)
EXCLUSION_PROBES = (
    'models/model57/unselected.safetensors', 'models/base_cache/check.bin',
    'models/semantic/check.bin', 'storefront/store.sqlite3',
    '.document_work/thesis.docx', 'storefront/.venv/pyvenv.cfg',
    'outputs/experiments/run/checkpoint-10/optimizer.pt',
    '.env', 'storefront/.env', '.aws/credentials', '.ssh/id_rsa',
    'private.pem', 'Схеми_розділу_3/draft.drawio',
    'docs/chapter4_figures/chart.png', 'docs/cleanup/experiment_results.json',
    'scripts/build_chapter4_figures.py', 'scripts/build_semantic_figures.py',
    'previous_thesis.docx',
    'storefront/analysis/semantic_groups.lock', 'storefront/verification.json',
)
SECRET_PATTERNS = (
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b'),
    re.compile(r'\bhf_[A-Za-z0-9]{30,}\b'),
    re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
)


def included_files(root=ROOT):
    """Use Git ignore semantics, with an isolated temporary repository."""
    root = Path(root).resolve()
    with TemporaryDirectory(prefix='absa-source-check-') as directory:
        subprocess.run(['git', 'init', '--quiet', directory], check=True, capture_output=True)
        git = ['git', '-c', 'core.excludesFile=' + os.devnull,
               '--git-dir=' + str(Path(directory) / '.git'), '--work-tree=' + str(root)]
        result = subprocess.run(git + ['check-ignore', '--no-index', '-z', '--stdin'],
                                cwd=root, input=('\0'.join(EXCLUSION_PROBES) + '\0').encode(),
                                capture_output=True, check=False)
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr.decode(errors='replace'))
        ignored = set(result.stdout.decode().rstrip('\0').split('\0'))
        if ignored != set(EXCLUSION_PROBES):
            raise ValueError('Sensitive paths are not ignored: ' + ', '.join(sorted(set(EXCLUSION_PROBES) - ignored)))
        result = subprocess.run(git + ['ls-files', '--others', '--exclude-standard', '-z'],
                                cwd=root, check=True, capture_output=True)
        paths = sorted(p for p in result.stdout.decode().split('\0') if p)
    for name in paths:
        file = root / name
        if file.is_symlink() or not file.resolve().is_relative_to(root):
            raise ValueError('External or symbolic path in source package: ' + name)
        if not file.is_file():
            raise ValueError('Not a regular source file: ' + name)
    return paths


def inspect(root=ROOT, allow_lfs_pointers=False):
    root = Path(root).resolve()
    paths = included_files(root)
    missing = set(REQUIRED) - set(paths)
    if missing:
        raise ValueError('Required source/evidence missing or ignored: ' + ', '.join(sorted(missing)))
    manifest = json.loads((root / 'models/model57/manifest.json').read_text(encoding='utf-8'))
    adapter_path = 'models/model57/adapter_model.safetensors'
    adapter_size = 132187888
    for name, expected in manifest['adapter_files'].items():
        relative = 'models/model57/' + name
        if relative not in paths:
            raise ValueError('Selected adapter file missing or ignored: ' + relative)
        file = root / relative
        if relative == adapter_path and file.stat().st_size < 1024:
            pointer = (f'version https://git-lfs.github.com/spec/v1\n'
                       f'oid sha256:{expected}\nsize {adapter_size}\n')
            if not allow_lfs_pointers or file.read_text(encoding='utf-8') != pointer:
                raise ValueError('Adapter weights missing; run git lfs pull: ' + relative)
        else:
            with file.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected:
                raise ValueError('Selected adapter hash mismatch: ' + relative)
    # Check effective attributes with Git, including any later overrides.
    with TemporaryDirectory(prefix='absa-lfs-check-') as directory:
        subprocess.run(['git', 'init', '--quiet', directory], check=True, capture_output=True)
        attributes = subprocess.run(
            ['git', '--git-dir=' + str(Path(directory) / '.git'), '--work-tree=' + str(root),
             'check-attr', 'filter', '--', adapter_path], cwd=root, check=True,
            capture_output=True, text=True).stdout.strip()
        if attributes != adapter_path + ': filter: lfs':
            raise ValueError('Selected adapter must use Git LFS.')
    problems = []
    notebook_count = 0
    total = 0
    for name in paths:
        file = root / name
        size = file.stat().st_size
        total += size
        if size > 95 * 1024**2 and name != adapter_path:
            problems.append('File exceeds 95 MiB: ' + name)
        if file.suffix == '.ipynb':
            notebook_count += 1
            notebook = json.loads(file.read_text(encoding='utf-8'))
            for index, cell in enumerate(notebook['cells']):
                if cell['cell_type'] != 'code':
                    continue
                if cell.get('outputs') or cell.get('execution_count') is not None:
                    problems.append(f'Notebook contains execution output: {name}, cell {index}')
                try:
                    ast.parse(''.join(cell['source']))
                except SyntaxError:
                    problems.append(f'Invalid Python cell: {name}, cell {index}')
        if file.suffix in {'.safetensors', '.png', '.jpg', '.jpeg', '.ttf', '.woff', '.woff2', '.ico'}:
            continue
        try:
            content = file.read_text(encoding='utf-8')
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(content.splitlines(), 1):
            if any(pattern.search(line) for pattern in SECRET_PATTERNS):
                problems.append(f'Possible embedded credential: {name}:{number}')
        if file.suffix == '.md':
            for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', content):
                target = target.strip().split(' "', 1)[0].strip('<>')
                if not target or target.startswith(('#', 'https://', 'http://', 'mailto:')):
                    continue
                target = unquote(target.split('#', 1)[0])
                if target and not (file.parent / target).exists():
                    problems.append(f'Broken local Markdown link: {name} -> {target}')
    if problems:
        raise ValueError('\n'.join(problems))
    return dict(ready_for_source_review=True, publishable_files=len(paths),
                source_package_mib=round(total / 1024**2, 2), clean_notebooks=notebook_count,
                exclusion_probes=len(EXCLUSION_PROBES), embedded_credential_scan='passed',
                lfs_files=[dict(path=adapter_path, bytes=adapter_size)],
                local_markdown_links='passed', uploaded=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--allow-lfs-pointers', action='store_true',
                        help='Validate the exact adapter pointer in CPU-only CI without downloading weights.')
    arguments = parser.parse_args()
    print(json.dumps(inspect(arguments.root, arguments.allow_lfs_pointers), ensure_ascii=False, indent=2))
