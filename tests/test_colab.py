"""colab run without a GPU: argument safety, the generated job run locally, results unpacked from its output."""
import base64
import os
import subprocess
import sys

import pytest

from buildmyml import colab
from buildmyml.cli import main

from test_run import table  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def no_colab(monkeypatch):
    """No test may reach the real Colab CLI."""
    real = colab.shutil.which
    monkeypatch.setattr(colab.shutil, "which", lambda name: None if name == "colab" else real(name))


def test_run_arguments_must_follow_a_double_dash(capsys):
    with pytest.raises(SystemExit):   # without --, the colab options would end up as run arguments
        main(["colab", "run", "--gpu", "L4", "--dry-run", "data.csv", "--target", "y"])
    with pytest.raises(SystemExit):
        main(["colab", "run", "--dry-run", "data.csv"])
    assert "-- 後面" in capsys.readouterr().err


def test_duration_and_name():
    assert colab.parse_duration("2h") == 7200 and colab.parse_duration("30m") == 1800 and colab.parse_duration("0") == 0
    assert colab.run_name(["a.csv", "--name", "x"])[0] == "x"
    name, args = colab.run_name(["a.csv"])
    assert name.startswith("colab-") and args[-2:] == ["--name", name]


def test_job_runs_locally_and_returns_the_run_folder(table, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    os.makedirs("d")
    with open(table, encoding="utf-8") as f:
        open("d/t.csv", "w", encoding="utf-8").write(f.read())
    main(["colab", "run", "--dry-run", "--upload", "d", "--", "run", "d/t.csv", "--target", "y", "--cv", "off",
          "--name", "cj"])
    assert "dry run" in capsys.readouterr().out
    vm = tmp_path / "vm"
    env = dict(os.environ, BUILDMYML_JOB_LOCAL_TEST="1", BUILDMYML_JOB_WORKDIR=str(vm))
    out = subprocess.run([sys.executable, "runs/cj.colab_job.py"], capture_output=True, text=True, env=env).stdout
    assert "unpacked d" in out and "(run exit 0)" in out
    files = colab.RE_B64FILE.findall(out)
    assert [p for p, _ in files] == ["cj.tar.gz"]
    colab.unpack(base64.b64decode("".join(files[0][1].split())), str(tmp_path / "back"))
    assert (tmp_path / "back" / "cj" / "model" / "recipe.json").exists()


def test_unpack_refuses_paths_outside(tmp_path):
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        data = b"x"
        info = tarfile.TarInfo("../evil.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(SystemExit):
        colab.unpack(buf.getvalue(), str(tmp_path / "dest"))
    assert not (tmp_path / "evil.txt").exists()
