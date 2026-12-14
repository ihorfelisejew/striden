"""Create a verified source directory and ZIP using the project's Git exclusions."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import shutil
import zipfile

from check_github_package import ROOT, included_files, inspect


def build(destination):
    destination = Path(destination).resolve()
    if destination == ROOT or destination.is_relative_to(ROOT):
        raise ValueError('Choose an output directory outside the working project.')
    archive = destination.with_suffix('.zip')
    if destination.exists() or archive.exists():
        raise FileExistsError('The destination or archive already exists; choose a new name.')
    report = inspect(ROOT)
    paths = included_files(ROOT)
    destination.mkdir(parents=True)
    inventory = []
    for name in paths:
        source = ROOT / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        payload = target.read_bytes()
        if payload != source.read_bytes():
            raise RuntimeError('Source changed during export: ' + name)
        inventory.append(dict(path=name, bytes=len(payload), sha256=sha256(payload).hexdigest()))
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    package='Master_ABSA source', checks=report, files=inventory)
    (destination / 'SOURCE_MANIFEST.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    inspect(destination)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for file in sorted(destination.rglob('*')):
            if file.is_file():
                output.write(file, (Path(destination.name) / file.relative_to(destination)).as_posix())
    with zipfile.ZipFile(archive) as output:
        if output.testzip() is not None:
            raise RuntimeError('Archive verification failed.')
    return dict(directory=str(destination), archive=str(archive), files=len(inventory) + 1,
                archive_mib=round(archive.stat().st_size / 1024**2, 2), uploaded=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.destination), ensure_ascii=False, indent=2))
