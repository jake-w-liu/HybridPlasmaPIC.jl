"""Tabulate exact binary digests after both ES and zero-birth benchmark runs."""
from pathlib import Path
import hashlib
import sys

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(base, before, after, legacy):
    for path in sorted((base/before).glob('*')):
        if '.' in path.name and path.suffix not in ('.diagnostics','.diag','.next'):
            continue
        if path.name == 'warm':
            continue
        old = base/'legacy-inputs'/path.name
        prior = digest(old) if legacy and old.exists() else '-'
        yield path.name, prior, digest(path), digest(base/after/path.name)

def table(base):
    files = list(rows(base,'before','after',True)) + list(rows(base,'prior','post',False))
    assert len(files)==84
    assert sum(row[1]!='-' for row in files)==18
    header = 'record\tlegacy\tparent\tcandidate\n'
    return header+''.join('\t'.join(row)+'\n' for row in files)

if __name__=='__main__':
    print(table(Path(sys.argv[1])),end='')
