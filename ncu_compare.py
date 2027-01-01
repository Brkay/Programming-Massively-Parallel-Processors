#!/usr/bin/env python3
"""
ncu_compare.py: profile several kernels of one program with Nsight Compute
and write one side-by-side comparison table.

What it does, in three steps:
  1. PROFILE  For each kernel, run ncu once and save <label>_<tag>.ncu-rep
              (skip this step with --no-profile to reuse existing reports).
  2. EXTRACT  Read a fixed list of counters from every report (ncu --csv).
  3. REPORT   Write <tag>_summary.md: one markdown table, kernels as
              columns, counters as rows, plus a few derived values
              (Sectors/Req, excess wavefronts). It also writes
              <tag>_details.txt, the full text of every report, which is
              the file to upload when we want to dig deeper.

Usage, from the folder that holds the executable
(e.g. cmake-build-release/chapter_06):

  python3 ncu_compare.py --preset ex02 --exe ./ch06_exercise_02_tile16 --tag t16

  # ncu needs root on your machine?  Add:   --ncu "sudo ncu"
  # Reports already exist?             Add:   --no-profile

Kernels can also be given by hand instead of a preset:

  --kernel matrixMulCornerTuning=K1 --kernel matrixMulCornerTuningColMajorB=K2
  --launch-skip 24
"""

import argparse
import csv
import io
import shlex
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Presets: which kernels to profile, and which launch of each.
# ---------------------------------------------------------------------------

# exercise_02.cu launches every kernel 12 times in the correctness table and
# 12 times at width 2048, so launch number 25 is the first one at width 4096.
PRESETS = {
    "ex02": {
        "launch_skip": 24,
        "kernels": [
            ("matrixMulCornerTuning", "K1_row_major"),
            ("matrixMulCornerTuningColMajorB", "K2_col_naive"),
            ("matrixMulCornerTurningColMajorB", "K3_corner_turned"),
            ("matrixMulCornerTurningColMajorBPadded", "K4_turned_padded"),
        ],
    },
    # lab_02_coarsened_matmul.cu: 12 correctness launches per kernel, so
    # launch 13 is the first at width 2048 (4096 can hit the display
    # watchdog under ncu).
    "lab02": {
        "launch_skip": 12,
        "kernels": [
            ("matrixMulTiledBaseline", "baseline"),
            ("matrixMulCoarsened", "coarsened"),
        ],
    },
}


# ---------------------------------------------------------------------------
# Counters to extract. Each row: (ncu metric name, row title, how to print).
# They are requested explicitly when profiling, so they are always present.
# ---------------------------------------------------------------------------

COUNTERS = [
    # Time and occupancy
    ("gpu__time_duration.sum", "Duration (ms)", "ns_to_ms"),
    ("launch__registers_per_thread", "Registers per thread", "int"),
    ("sm__warps_active.avg.pct_of_peak_sustained_active",
     "Achieved occupancy (%)", "pct"),

    # Global memory: coalescing and caches
    ("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
     "Global load requests", "millions"),
    ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
     "Global load sectors", "millions"),
    ("l1tex__t_sector_hit_rate.pct", "L1 hit rate (%)", "pct"),
    ("lts__t_sectors_srcunit_tex_op_read.sum",
     "Sectors read L1 -> L2", "millions"),
    ("lts__t_sector_hit_rate.pct", "L2 hit rate (%)", "pct"),
    ("dram__bytes_read.sum", "DRAM read (GB)", "bytes_to_gb"),

    # Shared memory: instructions, wavefronts, bank conflicts
    ("smsp__sass_inst_executed_op_shared_ld.sum",
     "Shared load instructions", "millions"),
    ("smsp__sass_inst_executed_op_shared_st.sum",
     "Shared store instructions", "millions"),
    ("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
     "Shared load wavefronts", "millions"),
    ("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
     "Shared store wavefronts", "millions"),
    ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
     "Shared load bank conflicts", "millions"),
    ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
     "Shared store bank conflicts", "millions"),

    # Why warps wait: average stalled cycles per issued instruction
    ("smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
     "Stall: MIO throttle (cycles/instr)", "ratio"),
    ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
     "Stall: long scoreboard", "ratio"),
    ("smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
     "Stall: short scoreboard", "ratio"),
    ("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
     "Stall: barrier", "ratio"),
    ("smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
     "Stall: math pipe throttle", "ratio"),
]


# ---------------------------------------------------------------------------
# Step 1: profile
# ---------------------------------------------------------------------------

def profile_kernel(ncu_command, executable, kernel_name, report_path,
                   launch_skip):
    """Run ncu on one launch of one kernel and save the report."""
    metric_list = ",".join(name for name, _, _ in COUNTERS)

    command = shlex.split(ncu_command) + [
        "--set", "detailed",
        "--import-source", "yes",
        "--metrics", metric_list,
        # ^ and $ so that "...ColMajorB" does not also match "...Padded"
        "--kernel-name", f"regex:^{kernel_name}$",
        "--launch-skip", str(launch_skip),
        "--launch-count", "1",
        "--force-overwrite",
        "-o", str(report_path.with_suffix("")),
        executable,
    ]

    print(f"\n>>> profiling {kernel_name} -> {report_path.name}")
    subprocess.run(command, check=True)


# ---------------------------------------------------------------------------
# Step 2: extract
# ---------------------------------------------------------------------------

def read_counters(ncu_command, report_path):
    """Return {metric name: float value} for the one kernel in the report."""
    metric_list = ",".join(name for name, _, _ in COUNTERS)

    command = shlex.split(ncu_command) + [
        "--import", str(report_path),
        "--page", "raw",
        "--csv",
        "--print-units", "base",   # ns, bytes: no "ms" vs "us" surprises
        "--metrics", metric_list,
    ]
    csv_text = subprocess.run(command, check=True, capture_output=True,
                              text=True).stdout

    # ncu may print "==PROF==" lines before the CSV; keep only CSV lines.
    csv_lines = [line for line in csv_text.splitlines()
                 if line.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(csv_lines))))

    # Row 0: column names. Row 1: units. Row 2: the kernel's values.
    header, values = rows[0], rows[2]

    counters = {}
    for name, _, _ in COUNTERS:
        if name not in header:
            counters[name] = None          # not available on this GPU/ncu
            continue
        text = values[header.index(name)].replace(",", "")
        try:
            counters[name] = float(text)
        except ValueError:
            counters[name] = None
    return counters


def read_details_text(ncu_command, report_path):
    """Full human-readable text of the report (all sections and tables)."""
    command = shlex.split(ncu_command) + [
        "--import", str(report_path),
        "--page", "details",
        "--print-details", "all",
    ]
    return subprocess.run(command, check=True, capture_output=True,
                          text=True).stdout


# ---------------------------------------------------------------------------
# Step 3: report
# ---------------------------------------------------------------------------

def format_value(value, style):
    if value is None:
        return "n/a"
    if style == "ns_to_ms":
        return f"{value / 1e6:.2f}"
    if style == "bytes_to_gb":
        return f"{value / 1e9:.2f}"
    if style == "millions":
        return f"{value / 1e6:,.1f} M"
    if style == "int":
        return f"{value:.0f}"
    if style == "pct":
        return f"{value:.1f}"
    return f"{value:.2f}"                    # "ratio"


def safe_divide(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def derived_rows(counters):
    """Values computed from two counters (marked with * in the table)."""
    requests = counters["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"]
    sectors = counters["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]

    store_instructions = counters["smsp__sass_inst_executed_op_shared_st.sum"]
    store_conflicts = counters[
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"]

    return [
        ("* Global sectors per request", safe_divide(sectors, requests),
         "ratio"),
        ("* Store bank conflicts per store instr. (A and B stores mixed)",
         safe_divide(store_conflicts, store_instructions), "ratio"),
    ]


def build_markdown_table(labels, counters_per_label):
    header = "| Counter | " + " | ".join(labels) + " |"
    divider = "|---|" + "---:|" * len(labels)
    lines = [header, divider]

    for name, title, style in COUNTERS:
        cells = [format_value(counters_per_label[label][name], style)
                 for label in labels]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    derived_per_label = {label: derived_rows(counters_per_label[label])
                         for label in labels}
    for row_index, (title, _, style) in enumerate(derived_per_label[labels[0]]):
        cells = [format_value(derived_per_label[label][row_index][1], style)
                 for label in labels]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", required=True,
                        help="program to profile, e.g. ./ch06_exercise_02")
    parser.add_argument("--tag", required=True,
                        help="short name for this run, e.g. t32 or t16")
    parser.add_argument("--preset", choices=sorted(PRESETS),
                        help="predefined kernel list and launch skip")
    parser.add_argument("--kernel", action="append", default=[],
                        metavar="NAME=LABEL",
                        help="kernel to profile (repeatable)")
    parser.add_argument("--launch-skip", type=int,
                        help="launches of each kernel to skip")
    parser.add_argument("--ncu", default="ncu",
                        help='ncu command, e.g. "sudo ncu"')
    parser.add_argument("--no-profile", action="store_true",
                        help="reuse existing reports, only extract")
    return parser.parse_args()


def main():
    arguments = parse_arguments()

    kernels = []
    launch_skip = 0
    if arguments.preset:
        kernels = list(PRESETS[arguments.preset]["kernels"])
        launch_skip = PRESETS[arguments.preset]["launch_skip"]
    for item in arguments.kernel:
        kernel_name, label = item.split("=", 1)
        kernels.append((kernel_name, label))
    if arguments.launch_skip is not None:
        launch_skip = arguments.launch_skip
    if not kernels:
        sys.exit("No kernels: give --preset or at least one --kernel.")

    labels = [label for _, label in kernels]
    counters_per_label = {}
    details_parts = []

    for kernel_name, label in kernels:
        report_path = Path(f"{label}_{arguments.tag}.ncu-rep")

        if not arguments.no_profile:
            profile_kernel(arguments.ncu, arguments.exe, kernel_name,
                           report_path, launch_skip)

        counters_per_label[label] = read_counters(arguments.ncu, report_path)
        details_parts.append(f"{'=' * 20} {label} ({kernel_name}) {'=' * 20}\n"
                             + read_details_text(arguments.ncu, report_path))

    table = build_markdown_table(labels, counters_per_label)
    summary = (f"# ncu comparison: {arguments.tag}\n\n"
               f"Program: `{arguments.exe}`, launch skip {launch_skip}\n\n"
               f"{table}\n")

    summary_path = Path(f"{arguments.tag}_summary.md")
    details_path = Path(f"{arguments.tag}_details.txt")
    summary_path.write_text(summary)
    details_path.write_text("\n".join(details_parts))

    print("\n" + summary)
    print(f"Wrote {summary_path} and {details_path}")


if __name__ == "__main__":
    main()
