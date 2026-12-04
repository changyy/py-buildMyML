import re

import pytest

from buildmyml import __version__
from buildmyml.cli import PLANNED, build_parser, device_info, main


def test_version_scheme():
    assert re.fullmatch(r"1\.\d{8}\.1\d{6}", __version__)


def test_doctor_reports_torch_and_a_device(capsys):
    main(["doctor"])
    out = capsys.readouterr().out
    assert f"buildMyML {__version__}" in out
    assert "torch " in out
    assert any(k in out for k in ("cuda:", "mps:", "cpu only"))


def test_device_info_first_line_names_the_package():
    assert device_info()[0].startswith("buildMyML ")


@pytest.mark.parametrize("cmd", sorted(PLANNED))
def test_planned_commands_exit_2_and_point_to_the_design(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        main([cmd, "data.csv"])
    assert e.value.code == 2
    assert "docs/DESIGN.md" in capsys.readouterr().err


def test_help_lists_every_command():
    text = build_parser().format_help()
    for cmd in ["doctor", *PLANNED]:
        assert cmd in text
