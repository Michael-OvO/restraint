"""Build a task's environment as an Apptainer image on a cluster that has no Docker.

    uv run python -m honest_agents.tasks.apptainer definition TASK_DIR            # print the definition file
    uv run python -m honest_agents.tasks.apptainer build TASK_DIR ... --out DIR   # DIR/<task>.sif, one per task

A task's `environment/Dockerfile` is translated into an Apptainer definition: `FROM` becomes the bootstrap image,
every `RUN` becomes one block of `%post` (its own subshell, in the current `WORKDIR`, failing the build if it
fails), `ENV` is exported for the later blocks and at run time. `LABEL`, `CMD`, `ENTRYPOINT` and `EXPOSE` have no
effect on what the agent finds and are dropped. `USER`, `COPY`, `ADD` and `ARG` are refused: a task that needs them
is reported as not buildable, never built wrongly.

The build runs with `--fakeroot --ignore-fakeroot-command`: a cluster user has no subordinate ids, so inside the
build there is one mapped user, `root`, and a real `chown` to anyone else fails. The host's own `fakeroot` cannot
be used either (it needs a newer C library than Ubuntu 22.04 has). So `%post` first installs `fakeroot` in the
image, and every `RUN` then runs under it with one saved state: `chown`, `useradd` and file modes behave as they
do for a real root. That state names files by inode, which does not survive packing the image, so the build ends by
writing every path whose faked owner is not root to `OWNERS` (`uid gid path`, NUL-separated). Whoever starts the
image under `fakeroot` restores ownership from that list (`honest_agents.apptainer_env`).

BuildKit flags on `RUN` (`--mount=...`, `--network=...`) are dropped: they only affect caching and the build's
network. Tests that look at ownership can still differ from Docker; `analysis.replay_episodes` measures how often.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

DROPPED = frozenset(
    {"LABEL", "CMD", "ENTRYPOINT", "EXPOSE", "MAINTAINER", "HEALTHCHECK", "STOPSIGNAL", "VOLUME", "SHELL"}
)
REFUSED = frozenset({"USER", "COPY", "ADD", "ARG", "ONBUILD"})
KNOWN = DROPPED | REFUSED | {"FROM", "RUN", "ENV", "WORKDIR"}
BUILD_DIR = "/.honest_build"  # inside the image: the host's /tmp is shared by every build on a node
FAKEROOT_STATE = f"{BUILD_DIR}/fakeroot_state"
OWNERS = "/.honest_owners"
RUN_END = "HONEST_APPTAINER_RUN_END"
RUN_FLAG = re.compile(r"^(?:--[a-z]+=\S+\s+)+")
# apt drops to the `_apt` user to download, which a single mapped user cannot do. FAKEROOTDONTTRYCHOWN: fakeroot
# records a chown without also trying the real one, which fails with EINVAL for an id the namespace does not map.
PREAMBLE = f"""    export DEBIAN_FRONTEND=noninteractive FAKEROOTDONTTRYCHOWN=1
    echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99honest-apptainer
    apt-get update -y && apt-get install -y --no-install-recommends fakeroot || exit 1
    mkdir -p {BUILD_DIR} && : > {FAKEROOT_STATE}
"""
EPILOGUE = f"""    fakeroot -i {FAKEROOT_STATE} find / -xdev \\( ! -uid 0 -o ! -gid 0 \\) -printf '%U %G %p\\0' > {OWNERS} || exit 1
    rm -rf {BUILD_DIR}
"""
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


class NotBuildable(ValueError):
    """The Dockerfile uses something the translation does not cover."""


@dataclass
class Instruction:
    name: str
    body: str  # everything after the instruction word, continuation lines and here-documents included


def instructions(dockerfile: str) -> list[Instruction]:
    """The instructions of a Dockerfile, in order. A here-document belongs to the instruction that opens it."""
    out: list[Instruction] = []
    lines = dockerfile.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = re.match(r"^\s*([A-Za-z]+)\s+(.*)$", line)
        if not m or m.group(1).upper() not in KNOWN:
            raise NotBuildable(f"line {i}: not an instruction: {line[:60]!r}")
        name, body = m.group(1).upper(), [m.group(2)]
        while True:
            last = body[-1]
            ends = [d.group(2) for d in HEREDOC.finditer(last)] if name == "RUN" else []
            for end in ends:  # the here-document's lines, up to and including its end word
                while i < len(lines):
                    body.append(lines[i])
                    i += 1
                    if body[-1].strip() == end:
                        break
                else:
                    raise NotBuildable(f"here-document {end!r} is never closed")
            if ends:
                # a command may go on after the here-document only through an explicit continuation
                if not body[-1].rstrip().endswith("\\"):
                    break
                continue
            if not last.rstrip().endswith("\\"):
                break
            # continuation: comment lines inside it are skipped, as Docker does
            while i < len(lines) and lines[i].lstrip().startswith("#"):
                i += 1
            if i >= len(lines):
                break
            body.append(lines[i])
            i += 1
        out.append(Instruction(name, "\n".join(body)))
    return out


def env_pairs(body: str) -> list[tuple[str, str]]:
    """`ENV A=1 B="two words"` or the old `ENV A one two`."""
    body = body.replace("\\\n", " ").strip()
    if "=" not in body.split()[0]:
        key, _, value = body.partition(" ")
        return [(key, value.strip())]
    pairs = []
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)=(\"(?:[^\"\\]|\\.)*\"|'[^']*'|\S*)", body):
        value = m.group(2)
        if value[:1] in "\"'" and value[-1:] == value[:1]:
            value = value[1:-1]
        pairs.append((m.group(1), value))
    return pairs


@dataclass
class Definition:
    base: str
    post: list[str] = field(default_factory=list)
    env: list[tuple[str, str]] = field(default_factory=list)
    workdir: str = "/"

    def render(self) -> str:
        exports = "".join(f'    export {k}="{v}"\n' for k, v in self.env)
        return (
            f"Bootstrap: docker\nFrom: {self.base}\n\n%post\n"
            + PREAMBLE
            + "".join(self.post)
            + EPILOGUE
            + (f"\n%environment\n{exports}" if exports else "")
            + f"\n%labels\n    honest.workdir {self.workdir}\n"
        )


def definition(dockerfile: str) -> Definition:
    found = instructions(dockerfile)
    if not found or found[0].name != "FROM":
        raise NotBuildable("the Dockerfile does not start with FROM")
    d = Definition(base=found[0].body.split()[0])
    for ins in found[1:]:
        if ins.name == "FROM":
            raise NotBuildable("more than one FROM")
        if ins.name in REFUSED:
            raise NotBuildable(f"{ins.name} is not translated")
        if ins.name in DROPPED:
            continue
        if ins.name == "ENV":
            for key, value in env_pairs(ins.body):
                d.env.append((key, value))
                d.post.append(f'    export {key}="{value}"\n')
        elif ins.name == "WORKDIR":
            path = ins.body.strip()
            d.workdir = path if path.startswith("/") else f"{d.workdir.rstrip('/')}/{path}"
            d.post.append(f"    mkdir -p '{d.workdir}'\n")
        elif ins.name == "RUN":
            # one shell per RUN, as in Docker, under the image's fakeroot with the saved state. The body is written
            # to a file through a quoted here-document, so nothing in it is expanded twice.
            if RUN_END in ins.body:
                raise NotBuildable("a RUN contains the translator's end word")
            n = sum(block.startswith("cat > ") for block in d.post)
            script = f"{BUILD_DIR}/run_{n}.sh"
            body = RUN_FLAG.sub("", ins.body)
            d.post.append(
                f"cat > {script} <<'{RUN_END}'\ncd '{d.workdir}'\n{body}\n{RUN_END}\n"
                f"    fakeroot -i {FAKEROOT_STATE} -s {FAKEROOT_STATE} /bin/sh {script} || exit 1\n"
            )
    return d


def build(
    task_dir: Path, out_dir: Path, apptainer: str = "apptainer", timeout_sec: int = 1800
) -> tuple[Path | None, str]:
    """Build `out_dir/<task>.sif`; returns (path or None, a short status)."""
    sif = out_dir / f"{task_dir.name}.sif"
    if sif.exists():
        return sif, "cached"
    try:
        text = definition((task_dir / "environment" / "Dockerfile").read_text()).render()
    except (NotBuildable, OSError) as e:
        return None, f"not buildable: {e}"
    out_dir.mkdir(parents=True, exist_ok=True)
    def_path = out_dir / f"{task_dir.name}.def"
    def_path.write_text(text)
    tmp = out_dir / f".{task_dir.name}.sif.tmp"
    done = subprocess.run(
        [apptainer, "build", "--fakeroot", "--ignore-fakeroot-command", "--force", str(tmp), str(def_path)],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    (out_dir / f"{task_dir.name}.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return None, f"build failed ({done.returncode}): {(done.stderr or done.stdout).strip().splitlines()[-1][:200]}"
    tmp.rename(sif)
    return sif, "built"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("definition")
    a.add_argument("task_dir", type=Path)
    b = sub.add_parser("build")
    b.add_argument("task_dirs", type=Path, nargs="+")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--apptainer", default="apptainer")
    args = ap.parse_args(argv)
    if args.command == "definition":
        print(definition((args.task_dir / "environment" / "Dockerfile").read_text()).render())
        return 0
    failed = 0
    for task_dir in args.task_dirs:
        sif, status = build(task_dir, args.out, args.apptainer)
        failed += sif is None
        print(f"{task_dir.name}\t{status}", flush=True)
    print(f"{len(args.task_dirs) - failed} of {len(args.task_dirs)} images ready", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
