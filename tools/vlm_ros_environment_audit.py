"""Snapshot protected VLM packages and source files without loading a GPU model."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys


def snapshot(root):
    files = ['.venv-edgellm/pyvenv.cfg', 'scripts/run_video_fast.sh',
             'scripts/run_video_vlm.sh', 'scripts/run_video_vlm.py']
    files += [str(p.relative_to(root)) for p in sorted((root / 'src').glob('*.py'))]
    packages = subprocess.check_output(['dpkg-query', '-W', '-f=${binary:Package}\t${Version}\n'], text=True)
    import tensorrt
    from experimental.server import LLM
    return {'python': sys.version, 'executable': sys.executable,
            'python_packages': sorted([d.metadata['Name'], d.version] for d in metadata.distributions()),
            'system_packages': dict(line.split('\t', 1) for line in packages.splitlines()),
            'files': {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files},
            'imports': {'tensorrt': tensorrt.__version__, 'edgellm_LLM': str(LLM)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--allow-added-python-packages', action='store_true')
    parser.add_argument('--allow-system-upgrades', nargs='*', default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    current = snapshot(root)
    if args.compare:
        before = json.loads(args.compare.read_text())
        changed = {key: before[key] != current[key] for key in ['python', 'executable', 'python_packages', 'files', 'imports']}
        previous_python = Counter(map(tuple, before['python_packages']))
        current_python = Counter(map(tuple, current['python_packages']))
        added_python = sorted(list(item) for item in (current_python - previous_python).elements())
        removed_python = sorted(list(item) for item in (previous_python - current_python).elements())
        if args.allow_added_python_packages:
            # ROS can add system distributions visible through system-site-packages.
            # Existing package versions must still all be present.
            changed['python_packages'] = bool(removed_python)
        old = before['system_packages']
        changed_system = {name: {'before': version, 'after': current['system_packages'].get(name)}
                          for name, version in old.items() if current['system_packages'].get(name) != version}
        unexpected_system = {name: value for name, value in changed_system.items()
                             if name.split(':')[0] not in args.allow_system_upgrades or value['after'] is None}
        current['comparison'] = {'unchanged': not any(changed.values()) and not changed_system and not added_python,
                                 'compatible_with_allowed_changes': not any(changed.values()) and not unexpected_system,
                                 'vlm_changed': changed, 'changed_existing_system_packages': changed_system,
                                 'unexpected_system_changes': unexpected_system,
                                 'added_python_packages': added_python, 'removed_python_packages': removed_python,
                                 'added_system_packages': sorted(set(current['system_packages']) - set(old))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(current, indent=2), encoding='utf-8')
    print(json.dumps(current.get('comparison', {'saved': str(args.output), 'python_packages': len(current['python_packages']),
                                               'system_packages': len(current['system_packages']), 'imports': current['imports']}), indent=2))
    return 0 if current.get('comparison', {}).get('compatible_with_allowed_changes', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
