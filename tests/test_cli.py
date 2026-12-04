import re

from buildmyml import __version__
from buildmyml.cli import build_parser, device_info, main, target_specs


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


def test_help_lists_every_command():
    text = build_parser().format_help()
    for cmd in ["doctor", "inspect", "run", "guess", "predict", "report", "bench"]:
        assert cmd in text


def test_target_specs_split_names_but_keep_expressions_whole():
    assert target_specs(["a, b", "c"]) == ["a", "b", "c"]
    assert target_specs(["big = clip(x, 0, 10) > 5"]) == ["big = clip(x, 0, 10) > 5"]
