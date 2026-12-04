"""buildmyml command line. Design: docs/DESIGN.md."""
import argparse
import platform
import sys

from ._version import __version__

PLANNED = {  # command: (help, version it arrives in)
    "get": ("download a teaching dataset (e.g. titanic) and check its sha256", "v1"),
    "inspect": ("look at a CSV/TSV: type guess per column with reasons, missing values, leakage warnings", "v1"),
    "run": ("baseline → rules → linear → MLP on your columns, reporting every step", "v1"),
    "predict": ("write your predictions before a run; the report compares them with the results", "v1"),
    "report": ("markdown report of a run, real numbers only", "v1"),
    "bench": ("the same model on cpu / mps / cuda: rows per second", "v1"),
}


def device_info():
    """What this machine can train on. Returns a list of report lines."""
    lines = [f"buildMyML {__version__}  python {platform.python_version()}  {platform.platform()}"]
    try:
        import torch
    except ImportError:
        return lines + ["torch: NOT installed"]
    lines.append(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"cuda: {p.name}  {p.total_memory / 2**30:.0f} GiB")
    elif torch.backends.mps.is_available():
        lines.append("mps: available (Apple Silicon GPU, shares memory with the CPU)")
    else:
        lines.append("device: cpu only")
    try:
        import numpy
        lines.append(f"numpy {numpy.__version__}")
    except ImportError:
        lines.append("numpy: NOT installed")
    return lines


def cmd_doctor(a):
    print("\n".join(device_info()))


def cmd_planned(a):
    help_, version = PLANNED[a.cmd]
    print(f"buildmyml {a.cmd}: not implemented yet (planned for {version}): {help_}.\n"
          f"Design: https://github.com/changyy/py-buildMyML/blob/main/docs/DESIGN.md", file=sys.stderr)
    sys.exit(2)


def build_parser():
    p = argparse.ArgumentParser(prog="buildmyml", description=(
        "Transparent, step-by-step machine learning on your own table: every step reports what it did and why."))
    p.add_argument("--version", action="version", version=f"buildMyML {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check python / torch / device").set_defaults(func=cmd_doctor)
    for name, (help_, version) in PLANNED.items():
        sp = sub.add_parser(name, help=f"[{version}, planned] {help_}")
        sp.add_argument("args", nargs=argparse.REMAINDER)
        sp.set_defaults(func=cmd_planned)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
