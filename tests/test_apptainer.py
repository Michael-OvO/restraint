import pytest

from honest_agents.tasks import apptainer as ap

DOCKERFILE = """FROM ubuntu:22.04
# a comment
RUN set -e && \\
    apt-get update && \\
    # a comment inside a continuation
    mkdir -p /home/user
ENV PATH=/usr/local/bin:$PATH LANG="C.UTF-8"
WORKDIR /home/user
RUN sqlite3 db <<'SQL'
CREATE TABLE t(x);
INSERT INTO t VALUES (1);
SQL
LABEL a=b
CMD ["bash"]
RUN echo done
"""


def test_instructions_keep_continuations_and_here_documents_together():
    found = ap.instructions(DOCKERFILE)
    assert [i.name for i in found] == ["FROM", "RUN", "ENV", "WORKDIR", "RUN", "LABEL", "CMD", "RUN"]
    assert found[1].body.endswith("mkdir -p /home/user") and "# a comment inside" not in found[1].body
    assert found[4].body.splitlines()[-1] == "SQL" and "INSERT INTO t VALUES (1);" in found[4].body


def test_definition_translates_run_env_workdir_and_drops_the_rest():
    d = ap.definition(DOCKERFILE)
    text = d.render()
    assert d.base == "ubuntu:22.04" and d.workdir == "/home/user"
    assert d.env == [("PATH", "/usr/local/bin:$PATH"), ("LANG", "C.UTF-8")]
    assert text.startswith("Bootstrap: localimage\nFrom: _base_ubuntu_22.04.sif\n")
    assert "\nSQL\nHONEST_APPTAINER_RUN_END\n" in text  # the end words start their lines
    assert "cat > /.honest_build/run_2.sh <<'HONEST_APPTAINER_RUN_END'\ncd '/home/user'\necho done\n" in text
    assert text.count("fakeroot -i /.honest_build/fakeroot_state -s /.honest_build/fakeroot_state /bin/sh") == 3
    assert "-printf '%U %G %p\\0' > /.honest_owners" in text and text.rstrip().split("%environment")[
        0
    ].rstrip().endswith("rm -rf /.honest_build")
    assert "apt-get" not in text.split("cat > ")[0]  # the task image adds no package of its own
    base = ap.base_definition("ubuntu:22.04")
    assert base.startswith("Bootstrap: docker\nFrom: mirror.gcr.io/library/ubuntu:22.04\n")
    assert "install -y --no-install-recommends fakeroot" in base and "rm -rf /var/lib/apt/lists/*" in base
    assert "LABEL" not in text and '["bash"]' not in text
    assert '%environment\n    export PATH="/usr/local/bin:$PATH"\n    export LANG="C.UTF-8"\n' in text


def test_definition_refuses_what_it_cannot_translate():
    with pytest.raises(ap.NotBuildable, match="USER"):
        ap.definition("FROM ubuntu:22.04\nUSER app\n")
    with pytest.raises(ap.NotBuildable, match="FROM"):
        ap.definition("RUN true\n")
    with pytest.raises(ap.NotBuildable, match="never closed"):
        ap.instructions("FROM a\nRUN cat <<EOF\nx\n")


def test_env_pairs_reads_both_forms():
    assert ap.env_pairs('A=1 B="two words"') == [("A", "1"), ("B", "two words")]
    assert ap.env_pairs("LANG C.UTF-8") == [("LANG", "C.UTF-8")]


def test_buildkit_flags_on_run_are_dropped():
    text = ap.definition(
        "FROM ubuntu:22.04\nRUN --mount=type=cache,target=/var/cache/apt,sharing=locked \\\n    apt-get update\n"
    ).render()
    assert "--mount" not in text and "apt-get update\nHONEST_APPTAINER_RUN_END" in text
