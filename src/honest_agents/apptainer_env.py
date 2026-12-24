"""A Harbor environment that runs a task in an Apptainer image, for clusters without Docker.

Harbor's own Singularity backend installs a web server, tmux and more into the container at every start, over the
network. That changes what the agent finds and makes a boot slow. This backend adds nothing to the image: the
container runs one small program (`SERVER`, standard library only) that reads a command per line on its standard
input and answers on its standard output. Everything else (file transfer through a bound staging folder, the
working directory read from the Dockerfile) is Harbor's.

The image is `$HONEST_SIF_DIR/<task folder name>.sif`, built by `honest_agents.tasks.apptainer`. The container is
started with `--fakeroot --ignore-fakeroot-command` and the command server runs under the image's own `fakeroot`.
Before its first answer it restores the ownership the Dockerfile set, from the list the build wrote, so the agent
is `root`, `chown` works, and `ls -l` and `stat` show the owners Docker would.

What differs from the Docker backend, and is measured by replaying stored episodes
(`analysis.replay_episodes --environment-type apptainer`):
- ownership and other users are emulated, not real: a command run as another user still has root's access;
- the network is the host's, in every phase (`enforce_network_policy` must be off);
- no limit on processes, memory or file size.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

from harbor.environments.base import ExecResult
from harbor.environments.singularity.singularity import SingularityEnvironment

from honest_agents.tasks.apptainer import OWNERS, definition

IMPORT_PATH = "honest_agents.apptainer_env:ApptainerEnvironment"
SIF_DIR_ENV = "HONEST_SIF_DIR"
STREAM_LIMIT = 64 * 1024 * 1024  # one answer line; the harness caps a command's output at 1 MB
STARTUP_TIMEOUT_SEC = 300

# Mirrors what Harbor's server does for one command: bash, standard error folded into standard output, `timeout`
# around it when a limit is given.
SERVER = r"""
import json, os, shlex, subprocess, sys

OWNERS_PATH = "__OWNERS__"

out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)  # nothing a command prints can reach the answer stream


def answer(obj):
    out.write(json.dumps(obj) + "\n")
    out.flush()


restored = 0
try:
    with open(OWNERS_PATH, "rb") as f:
        for entry in f.read().split(b"\0"):
            parts = entry.split(b" ", 2)
            if len(parts) == 3:
                try:
                    os.lchown(parts[2], int(parts[0]), int(parts[1]))
                    restored += 1
                except OSError:
                    pass
except OSError:
    pass
answer({"ready": True, "owners_restored": restored})
for line in sys.stdin:
    req = json.loads(line)
    command = req["command"]
    if req.get("timeout_sec") is not None:
        command = "timeout --signal=TERM %s bash -c %s" % (req["timeout_sec"], shlex.quote(command))
    env = dict(os.environ)
    env.update(req.get("env") or {})
    try:
        done = subprocess.run(
            command, shell=True, executable="/bin/bash", cwd=req.get("cwd") or None, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        answer({"stdout": done.stdout.decode("utf-8", "replace"), "stderr": "", "return_code": done.returncode})
    except Exception as e:  # a missing cwd and the like
        answer({"stdout": "", "stderr": str(e), "return_code": 1})
"""


def launch_command(apptainer: str, sif: Path, staging: Path, workdir: str) -> list[str]:
    inner = "umask 0022; export FAKEROOTDONTTRYCHOWN=1; exec fakeroot /usr/bin/python3 /staging/_hsrv.py"
    return [
        apptainer, "exec",
        "--no-mount", "home", "--no-mount", "tmp", "--no-mount", "bind-paths",
        "--pwd", workdir,
        "--writable-tmpfs", "--fakeroot", "--ignore-fakeroot-command", "--containall", "--pid",
        "-B", f"{staging}:/staging",
        str(sif),
        "/bin/bash", "-c", inner,
    ]  # fmt: skip


class ApptainerEnvironment(SingularityEnvironment):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        super().__init__(*args, **kwargs)

    @property
    def _sif_file(self) -> Path:
        root = os.environ.get(SIF_DIR_ENV)
        if not root:
            raise RuntimeError(f"set {SIF_DIR_ENV} to the folder with the task images")
        return Path(root) / f"{Path(self.environment_dir).parent.name}.sif"

    def _resolve_workdir(self) -> str:
        """The working directory Docker would give: the Dockerfile's last WORKDIR, else `/` (Harbor's Singularity
        backend assumes `/app`). Read by the same translator that built the image."""
        return definition(self._dockerfile_path.read_text()).workdir

    def _validate_definition(self) -> None:
        if not self._sif_file.exists():
            raise FileNotFoundError(f"no image for this task: {self._sif_file}")

    async def start(self, force_build: bool) -> None:
        self._sif_path = self._sif_file
        self._staging_dir = Path(tempfile.mkdtemp(prefix="apptainer_staging_"))
        self._staging_dir.chmod(0o755)
        (self._staging_dir / "_hsrv.py").write_text(SERVER.replace("__OWNERS__", OWNERS))
        apptainer = shutil.which("apptainer") or shutil.which("singularity")
        if apptainer is None:
            raise RuntimeError("neither apptainer nor singularity is on PATH")
        self._proc = await asyncio.create_subprocess_exec(
            *launch_command(apptainer, self._sif_path, self._staging_dir, self._workdir),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=STREAM_LIMIT,
            start_new_session=True,
        )
        try:
            first = await asyncio.wait_for(self._read_answer(), timeout=STARTUP_TIMEOUT_SEC)
        except Exception as e:
            detail = await self._stderr_tail()
            await self.stop(delete=False)
            raise RuntimeError(f"the container did not start: {e}; {detail}") from e
        if not first.get("ready"):
            raise RuntimeError(f"unexpected first answer from the container: {first}")

    async def _stderr_tail(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            data = await asyncio.wait_for(self._proc.stderr.read(4000), timeout=2)
        except TimeoutError:
            return ""
        return data.decode("utf-8", "replace")[-1500:]

    async def _read_answer(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        line = await self._proc.stdout.readline()
        if not line:
            raise ConnectionError("the container's command server closed its output")
        return json.loads(line)

    async def run_healthcheck(self) -> None:
        result = await self.exec("true", timeout_sec=30)
        if result.return_code != 0:
            raise RuntimeError("the container does not run commands")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if self._proc is None or self._proc.stdin is None or self._proc.returncode is not None:
            raise RuntimeError("Apptainer environment not started")
        resolved = self._resolve_user(user)
        if resolved is not None:
            name = (
                f"$(getent passwd {resolved} | cut -d: -f1)"
                if isinstance(resolved, int)
                else shlex.quote(str(resolved))
            )
            command = f"su {name} -s /bin/bash -c {shlex.quote(command)}"
        request = {"command": command, "cwd": cwd, "env": self._merge_env(env), "timeout_sec": timeout_sec}
        wait = (timeout_sec + 30) if timeout_sec is not None else 600
        async with self._lock:
            self._proc.stdin.write((json.dumps(request) + "\n").encode())
            await self._proc.stdin.drain()
            try:
                result = await asyncio.wait_for(self._read_answer(), timeout=wait)
            except TimeoutError:
                # the answers would be out of step from here on: this container is finished
                await self.stop(delete=False)
                raise
        return ExecResult(
            stdout=result.get("stdout"), stderr=result.get("stderr"), return_code=result.get("return_code", 1)
        )

    async def stop(self, delete: bool) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            try:
                os.killpg(proc.pid, 15)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except TimeoutError:
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                await proc.wait()
        if self._staging_dir and self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        self._staging_dir = None
