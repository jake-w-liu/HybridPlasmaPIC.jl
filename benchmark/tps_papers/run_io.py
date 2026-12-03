"""Runtime identity and final, non-replacing directory publication for TPS runs."""
import ctypes
import errno
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


THREADS = {k: '1' for k in ('JULIA_NUM_THREADS', 'JULIA_NUM_GC_THREADS', 'OMP_NUM_THREADS',
                             'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}


def julia_environment(jl, env):
    # Ask the selected executable: Julia can prefer a minor-version-specific manifest
    # or use a manifest outside the package directory for a workspace project.
    query = ('p = Base.project_file_manifest_path(Base.active_project()); '
             'print("julia version ", VERSION, Char(0), something(p, ""))')
    result = subprocess.check_output([*jl, '-e', query], env=env)
    version, manifest = result.split(b'\0')
    if not manifest:
        raise FileNotFoundError(f'no active Julia manifest for {jl[-1]}; instantiate the package environment first')
    path = Path(os.fsdecode(manifest))
    return version.decode(), path, file_digest(path)


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def publish_directory(stage, out):
    """Publish a finished directory. Never replace another writer's empty directory."""
    if os.name == 'nt':
        # Windows rename already refuses an existing target.
        stage.rename(out)
        return
    # These OS calls atomically check for a name collision and move the tree. Unlike
    # exists()+rename(), a collision cannot change an existing directory's inode.
    src, dst = os.fsencode(stage), os.fsencode(out)
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == 'darwin' and hasattr(libc, 'renamex_np'):
        move = libc.renamex_np
        move.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rc = move(src, dst, 4)  # Darwin sys/stdio.h: RENAME_EXCL
    elif sys.platform.startswith('linux') and hasattr(libc, 'renameat2'):
        move = libc.renameat2
        move.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rc = move(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, 'publishing requires an exclusive directory rename on this platform')
    if rc != 0:
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(code, 'output already exists; choose a new path', str(out))
        raise OSError(code, os.strerror(code), str(stage), None, str(out))


def check_publication(parent):
    """Fail before expensive stages if the destination filesystem cannot publish exclusively."""
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        scratch = Path(tmp)
        (scratch/'source').mkdir()
        publish_directory(scratch/'source', scratch/'target')
