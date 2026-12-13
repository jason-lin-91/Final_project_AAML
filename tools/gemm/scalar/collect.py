#!/usr/bin/env python3
"""Retain the original suite logs, manifests and profiles without caches or executables."""
from pathlib import Path
import shutil
import sys
import tarfile


def collect(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    for path in sorted(run.glob('*.log')):
        shutil.copyfile(path, dest/path.name)
    if (run/'inputs.sha256').exists():
        shutil.copyfile(run/'inputs.sha256', dest/'inputs.sha256')
    for group in ['check', 'scalar25', 'neon25']:
        folder = run/group
        if not folder.is_dir():
            continue
        shutil.copyfile(folder/'summary.csv', dest/(group+'.csv'))
        with tarfile.open(dest/(group+'.tar.gz'), 'w:gz') as tar:
            for item in sorted(folder.iterdir()):
                if item.name == 'profiles.tar.gz':
                    with tarfile.open(item,'r:gz') as inner:
                        for member in inner:
                            tar.addfile(member, inner.extractfile(member))
                else:
                    tar.add(item, arcname=item.name)
    with tarfile.open(dest/'raw.tar.gz', 'w:gz') as archive:
        for path in sorted((run/'timing').iterdir()):
            if path.name in ('summary.csv','rounds.csv','setup.json'):
                shutil.copyfile(path, dest/path.name)
            else:
                archive.add(path, arcname=path.name)


if __name__ == '__main__':
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
