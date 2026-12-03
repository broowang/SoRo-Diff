
import contextlib, datetime, hashlib, json, os, sys, ctypes
from ctypes import wintypes
from pathlib import Path
import numpy as np
RUN = None
DATA = None
WALLS = ('inner', 'outer')
def configure(data, output):
    global DATA, RUN
    DATA = Path(data).resolve()
    RUN = Path(output).resolve()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()


def writable(path):
    path = Path(path).resolve()
    assert path.is_relative_to(RUN.resolve()), str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write(path, obj):
    path = writable(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def append(path, obj):
    with writable(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def npz(path, **arrays):
    path = writable(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def resources():
    import torch
    class Memory(ctypes.Structure):
        _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[(n,ctypes.c_ulonglong) for n in
                  ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
    class ProcessMemory(ctypes.Structure):
        _fields_=[('size',wintypes.DWORD),('pagefaults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                  ('peak_ws','ws','peak_pool','pool','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    m=Memory();m.length=ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    p=ProcessMemory();p.size=ctypes.sizeof(p)
    k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=wintypes.HANDLE
    info=ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
    assert info(k.GetCurrentProcess(),ctypes.byref(p),p.size)
    return {'time': now(), 'available_RAM_GiB': m.available / 2**30,
            'physical_RAM_GiB': m.total / 2**30,
            'process_RSS_GiB': p.ws / 2**30,
            'GPU_allocated_GiB': torch.cuda.memory_allocated() / 2**30,
            'GPU_reserved_GiB': torch.cuda.memory_reserved() / 2**30,
            'GPU_peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30}


def process_create_time(pid):
    k=ctypes.windll.kernel32
    k.OpenProcess.restype=wintypes.HANDLE
    h=k.OpenProcess(0x1000,False,pid)
    if not h:return None
    times=[wintypes.FILETIME() for _ in range(4)]
    k.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
    k.CloseHandle.argtypes=[wintypes.HANDLE]
    try:
        if not k.GetProcessTimes(h,*[ctypes.byref(t) for t in times]):return None
        return ((times[0].dwHighDateTime<<32)+times[0].dwLowDateTime)/1e7-11644473600
    finally:k.CloseHandle(h)


def stage(name, **kwargs):
    write(RUN / 'current_stage.json', {'updated': now(), 'stage': name, **kwargs})


@contextlib.contextmanager
def exclusive():
    import msvcrt
    path = writable(RUN / 'controller.lock')
    with path.open('a+b') as f:
        if path.stat().st_size == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        write(RUN / 'controller.json', {'pid': os.getpid(), 'create_time': process_create_time(os.getpid()),
              'command_line': [sys.executable,*sys.argv], 'started': now(), 'status': 'running',
              'lock': str(path), 'purpose': 'diffusion_training'})
        try:
            yield
        finally:
            c = read(RUN / 'controller.json')
            c.update(status='exited', ended=now())
            write(RUN / 'controller.json', c)
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

def verify():
    bindings = read(RUN / 'bindings.json')
    for path, expected in bindings['files'].items():
        if sha(path) != expected:
            raise ValueError('Bound input or source changed: ' + path)
    return sha(RUN / 'bindings.json')
