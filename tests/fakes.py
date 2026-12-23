"""Stand-ins for the macOS programs `vm_stat` and `footprint`, so the watchdog can be tested on any system."""
import os


def fake_mac(folder, free_gb=16.4, footprint="phys_footprint: 2 GB"):
    """Write the two fakes into `folder` and return an environment that uses them. `footprint` is what the second prints."""
    folder.mkdir(parents=True, exist_ok=True)
    pages = int(free_gb * 1e9 / 16384)
    for name, text in (("vm_stat", f"(page size of 16384 bytes)\nPages free: {pages}.\nPages inactive: 0."), ("footprint", footprint)):
        (folder / name).write_text(f"#!/bin/sh\ncat <<'END'\n{text}\nEND\n")
        (folder / name).chmod(0o755)
    return {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"}
