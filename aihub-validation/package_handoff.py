"""Build portable handoff archives from explicitly selected experiment files."""
import hashlib
import json
from pathlib import Path
import zipfile


SOURCE_FILES = [
    'README.md', 'VALIDATION_REPORT.md', 'RESULTS.json', 'CPU_STREAM_SUMMARY.json',
    'requirements.lock.txt', 'connect_aihub.py', 'prepare_gtcrn.py',
    'repair_onnx_metadata.py', 'validate_aihub.py', 'test_validation.py',
    'summarize_profile.py', 'summarize_runs.py', 'run_gtcrn_validation.ps1',
    'package_handoff.py', '.gitignore',
]


def eligible(path):
    return (path.is_file() and
            not any(p in {'__pycache__', 'inference.log', 'skill-offline-preflight'}
                    for p in path.parts) and
            path.suffix.lower() not in {'.ini', '.pyc'} and
            not path.name.startswith('.env') and path.name != 'compile_source.onnx')


def package(root, destination, entries):
    hashes = {}
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(entries):
            relative = path.relative_to(root).as_posix()
            data = path.read_bytes()
            archive.writestr(root.name + '/' + relative, data)
            hashes[relative] = hashlib.sha256(data).hexdigest()
        archive.writestr(root.name + '/PACKAGE_SHA256.json', json.dumps(hashes, indent=2))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Archive CRC verification failed')
        for relative, expected in hashes.items():
            if hashlib.sha256(archive.read(root.name + '/' + relative)).hexdigest() != expected:
                raise RuntimeError('Archive member SHA256 verification failed')
    return {'file': destination.name, 'files': len(hashes),
            'bytes': destination.stat().st_size,
            'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'crc_check_passed': True, 'member_sha256_check_passed': True}


def main():
    root = Path(__file__).resolve().parent
    skill = root.parent / 'skills' / 'qualcomm-aihub-validation'
    deliver = root / 'deliverables'
    deliver.mkdir(exist_ok=True)
    entries = [root / name for name in SOURCE_FILES]
    for name in ['models', 'inputs', 'outputs']:
        folder = root / name
        if not folder.is_dir():
            raise RuntimeError('Restore complete experiment archive before packaging')
        entries.extend(p for p in folder.rglob('*') if eligible(p))
    result = [
        package(root, deliver / 'aihub-gtcrn-validation-handoff.zip', entries),
        package(skill, deliver / 'qualcomm-aihub-validation.zip',
                [p for p in skill.rglob('*') if eligible(p)]),
    ]
    (deliver / 'package-verification.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
