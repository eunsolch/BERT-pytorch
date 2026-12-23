"""What can disturb a measurement on this machine, read without administrator rights.

Only named facts are recorded. Host name, user name and paths never enter a result file.
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from typing import NamedTuple

LOWEST_PERFORMANCE_SHARE = 0.90
HIGHEST_THERMAL_STATE = 1  # macOS: 0 nominal, 1 fair, 2 serious, 3 critical


class Conditions(NamedTuple):
    mains: bool | None
    low_power: bool | None
    thermal: int | None
    performance_share: float | None  # of this process's CPU time in the part that is judged


def problems(c: Conditions) -> list[str]:
    """Why a measurement has to be repeated. The measured speed is not an argument."""
    if None in c:
        return ["conditions could not be read"]
    found = []
    if not c.mains:
        found.append("not on mains power")
    if c.low_power:
        found.append("low-power mode")
    if c.thermal > HIGHEST_THERMAL_STATE:
        found.append(f"thermal state {c.thermal}")
    if c.performance_share < LOWEST_PERFORMANCE_SHARE:
        found.append(f"{c.performance_share:.0%} of the CPU time on performance cores")
    return found


def _output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


class _Usage(ctypes.Structure):
    """``struct rusage_info_v6`` of macOS, up to its end; every field is 64 bits wide after the id."""

    _names = (
        "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size phys_footprint "
        "proc_start_abstime proc_exit_abstime child_user_time child_system_time child_pkg_idle_wkups "
        "child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread diskio_byteswritten "
        "cpu_time_qos_default cpu_time_qos_maintenance cpu_time_qos_background cpu_time_qos_utility "
        "cpu_time_qos_legacy cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time "
        "serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles billed_energy "
        "serviced_energy interval_max_phys_footprint runnable_time flags user_ptime system_ptime pinstructions "
        "pcycles energy_nj penergy_nj secure_time_in_system secure_ptime_in_system neural_footprint "
        "lifetime_max_neural_footprint interval_max_neural_footprint"
    ).split()
    _fields_ = [("uuid", ctypes.c_uint8 * 16), *((name, ctypes.c_uint64) for name in _names), ("reserved", ctypes.c_uint64 * 9)]


def _usage() -> _Usage | None:
    if sys.platform != "darwin":
        return None
    usage = _Usage()
    failed = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 6, ctypes.byref(usage))
    return None if failed else usage


def footprint_mb() -> dict[str, float]:
    """Physical footprint of this process, as in Activity Monitor: now, and the highest so far."""
    usage = _usage()
    if usage is None:
        raise RuntimeError("the physical footprint is only available on macOS")
    return {"now": usage.phys_footprint / 1e6, "peak": usage.lifetime_max_phys_footprint / 1e6}


def cpu_times() -> tuple[int, int]:
    """CPU time of this process so far: on all cores, and on performance cores."""
    usage = _usage()
    return (usage.user_time + usage.system_time, usage.user_ptime + usage.system_ptime) if usage else (0, 0)


def read_conditions(since: tuple[int, int] = (0, 0)) -> Conditions:
    """The state right now, and the share of performance cores since ``since = cpu_times()``."""
    if sys.platform != "darwin":
        return Conditions(None, None, None, None)
    battery, power = _output("pmset", "-g", "batt"), _output("pmset", "-g")
    low = re.search(r"lowpowermode\s+(\d)", power)
    thermal = re.search(r"(\d+)\s*$", _output("notifyutil", "-g", "com.apple.system.thermalpressurelevel"))
    spent, on_performance = (now - then for now, then in zip(cpu_times(), since))
    return Conditions(
        mains="'AC Power'" in battery if battery else None,
        low_power=low.group(1) == "1" if low else None,
        thermal=int(thermal.group(1)) if thermal else None,
        performance_share=round(on_performance / spent, 4) if spent else None,
    )


def environment() -> dict:
    """Machine and software, from a fixed list of facts."""
    facts = {"system": f"{platform.system()} {platform.machine()}", "python": platform.python_version()}
    if sys.platform == "darwin":
        for name, key in (
            ("processor", "machdep.cpu.brand_string"), ("model", "hw.model"), ("memory_gb", "hw.memsize"),
            ("performance_cores", "hw.perflevel0.physicalcpu"), ("efficiency_cores", "hw.perflevel1.physicalcpu"),
        ):
            if value := _output("sysctl", "-n", key).strip():  # a virtual Mac does not report all of these
                facts[name] = int(value) if value.isdigit() else value
        facts["macos"] = platform.mac_ver()[0]
        if "memory_gb" in facts:
            facts["memory_gb"] = round(facts["memory_gb"] / 2**30)
    else:
        facts |= {"processor": platform.processor(), "memory_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)}
    packages = {}
    for name in ("torch", "onnxruntime", "onnx", "onnxscript", "numpy", "transformers", "tokenizers"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {**facts, "packages": packages}
