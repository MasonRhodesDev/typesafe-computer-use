"""`clicker-mac`: `clicker` and `clicker-inspect`, driving a Mac over ssh through machands.

    clicker-mac --host my-mac "open System Settings"     # dry run, one step
    clicker-mac --host my-mac "open System Settings" --act
    clicker-mac --host my-mac --inspect "any goal"

Every flag after the host options is `clicker`'s own (or `clicker-inspect`'s, with --inspect).
"""

from __future__ import annotations

import argparse
import os
import sys

from .. import cli
from ..osworld import ocr
from ..platform_adapter import using
from .desktop import MacHandsDesktop


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="clicker-mac", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default=os.environ.get("JEV_MAC_HOST"), help="ssh destination of the Mac")
    parser.add_argument("--monitor", default=os.environ.get("JEV_MAC_MONITOR"), help="the screen jev sees (default: main)")
    parser.add_argument("--inspect", action="store_true", help="run clicker-inspect instead of clicker")
    args, rest = parser.parse_known_args(argv)
    if not args.host:
        sys.exit("clicker-mac: --host (or JEV_MAC_HOST) is required")
    try:
        recognize = ocr.backend("rapidocr")
    except (ValueError, ocr.Unavailable) as e:
        sys.exit(str(e))
    os.environ.setdefault("CLICKER_BROWSER", "Chromium")
    remote = MacHandsDesktop(args.host, args.monitor, recognize)
    m = remote.monitor
    print(
        f"driving {args.host} screen {m['name']} ({m['width']:g}x{m['height']:g} at scale {m['scale']:g});"
        f" accessibility={remote.atspi} screen_recording={remote.screen_recording}"
    )
    try:
        with using(remote):
            if args.inspect:
                cli.inspect([*rest, "--no-open"] if "--no-open" not in rest else rest)
            else:
                cli.main(rest)
    finally:
        remote.close()


if __name__ == "__main__":
    main()
