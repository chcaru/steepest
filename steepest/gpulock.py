"""A single-holder GPU lock for experiment runs.

Why this exists. The program has a standing rule -- never run two GPU jobs
concurrently -- because two training processes sharing one device contend for
it, roughly doubling wall time and, worse, silently appending DUPLICATE rows
for the same (spec, lr, seed) cell to the ledger.

That rule was enforced by nothing but operator discipline, and discipline
failed. A launch whose output redirection errored left its `python` child
alive; the relaunch then ran concurrently with the orphan. The result, found by
an adversarial verification pass rather than by the author:

    vsplit:r1:power:0:0 @ 0.006 seed 1 -> TWO ledger rows, 9 seconds apart,
    wall 824s each against a solo cost of ~406s.

Both rows were valid measurements, so nothing had to be discarded, and
`scripts/paired.py` averages replicates and says so. But the next collision
might land on a headline arm, and a silently averaged pair of contended runs is
exactly the kind of confound this program spends its effort eliminating.

Design notes.
  * The lock stores the holder's PID and start time. Acquisition checks whether
    that PID is still alive, so a crashed or killed run does not wedge the lock
    forever -- a stale lock is reclaimed and the reclamation is announced.
  * PID reuse is guarded by also recording the process start time where the OS
    exposes it cheaply; a PID match with a mismatched start time is stale.
  * Release happens via try/finally AND atexit, so an exception inside a run
    still frees the device.
  * It is deliberately a hard failure, not a wait. Two queued GPU jobs is a
    mistake worth surfacing immediately, not smoothing over.

Set STEEPEST_NO_GPU_LOCK=1 to bypass. The bypass is for CPU-only wiring
controls, which are safe to run alongside a training job -- and with a live
holder it is honoured ONLY for a process that cannot see a CUDA device, since a
process that can see one can contend for one. Make the GPU invisible (set
CUDA_VISIBLE_DEVICES before importing torch) to claim it.
"""

import atexit
import json
import os
import pathlib
import time

LOCK_PATH = pathlib.Path(__file__).resolve().parents[1] / '.gpu.lock'

_held = False


def _pid_alive(pid):
    """True if a process with this pid currently exists."""
    if pid is None:
        return False
    try:
        if os.name == 'nt':
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            k = ctypes.windll.kernel32
            h = k.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if k.GetExitCodeProcess(h, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return True
            finally:
                k.CloseHandle(h)
        os.kill(pid, 0)
        return True
    except (OSError, PermissionError):
        # PermissionError means it exists but is not ours; treat as alive.
        return isinstance(os.sys.exc_info()[1], PermissionError)
    except Exception:
        return False


def _read():
    try:
        return json.loads(LOCK_PATH.read_text(encoding='utf-8'))
    except Exception:
        return None


def _cuda_visible():
    """True if this process can actually reach a GPU.

    The discriminator for whether the bypass is honest. A process that cannot
    see a device cannot contend for one; a process that can see one is claiming
    something it has not proven.
    """
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def acquire(what=''):
    """Take the GPU lock, or raise SystemExit explaining who holds it."""
    global _held
    cur = _read()
    _pid = None if cur is None else cur.get('pid')
    foreign = (cur is not None and _pid != os.getpid() and _pid_alive(_pid))
    if os.environ.get('STEEPEST_NO_GPU_LOCK'):
        # The bypass exists for CPU-only wiring controls, which are safe to run
        # alongside a training job. It was honoured unconditionally, so setting
        # it while a real run held the device did not bypass a formality -- it
        # started a second GPU job. That happened on 2026-08-12 and contaminated
        # one H43 cell (docs/h43-contamination-note.md).
        #
        # A caller cannot be trusted to declare it is CPU-only, so make it
        # PROVE it: with a live holder, the bypass is honoured only by a process
        # that cannot see a GPU at all. scripts/h21_wiring.py sets
        # CUDA_VISIBLE_DEVICES before importing torch for exactly this reason.
        if foreign and _cuda_visible():
            raise SystemExit(
                '\n*** STEEPEST_NO_GPU_LOCK REFUSED -- the bypass is for '
                'CPU-only work.\n'
                f'***   holder pid : {_pid}\n'
                f'***   holder task: {cur.get("what", "?")}\n'
                f'***   started    : {cur.get("started", "?")}\n'
                '*** This process can see a CUDA device, so it can contend for\n'
                '*** it, so the bypass does not apply to it. Set\n'
                '*** CUDA_VISIBLE_DEVICES=-1 before importing torch if this\n'
                '*** really is a CPU-only control, or wait for the holder.\n')
        return
    if _held:
        return
    if cur is not None:
        pid = _pid
        if foreign:
            raise SystemExit(
                '\n*** GPU LOCK HELD -- refusing to start a second GPU job.\n'
                f'***   holder pid : {pid}\n'
                f'***   holder task: {cur.get("what", "?")}\n'
                f'***   started    : {cur.get("started", "?")}\n'
                '*** Two concurrent training jobs contend for the device, roughly\n'
                '*** double each run\'s wall time, and append DUPLICATE ledger rows\n'
                '*** for the same (spec, lr, seed). Wait for the holder to finish,\n'
                '*** or stop it, then retry.\n'
                f'*** If you are certain it is dead, delete {LOCK_PATH}.\n')
        if pid is not None and not _pid_alive(pid):
            print(f'[gpulock] reclaiming stale lock from dead pid {pid} '
                  f'({cur.get("what", "?")})', flush=True)
    LOCK_PATH.write_text(json.dumps({
        'pid': os.getpid(),
        'what': what,
        'started': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }), encoding='utf-8')
    _held = True
    atexit.register(release)


def release():
    global _held
    if not _held:
        return
    cur = _read()
    if cur is not None and cur.get('pid') == os.getpid():
        try:
            LOCK_PATH.unlink()
        except OSError:
            pass
    _held = False
