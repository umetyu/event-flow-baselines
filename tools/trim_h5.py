"""
Cut a time segment out of an event file of this repository (events/{xs,ys,ts,ps}, attrs t0/tk/duration and,
if present, flow_dt1/flow_dt4 ground-truth maps with a timestamp attribute), e.g. a validation segment of
outdoor_day2 with ground truth:

    python tools/trim_h5.py --src $EVFLOW_DATA/MVSEC_od2/outdoor_day2_data.h5 \
        --dst $EVFLOW_DATA/OD2/outdoor_day2_seg.h5 --start 200 --duration 120

--start is in seconds after the first event. Prints the number of events and ground-truth maps kept and the
mean ground-truth flow magnitude, to check that the car moves in the segment.
"""

import argparse
import os

import h5py
import numpy as np


def first_at_or_after(ts, t):
    """Binary search on the sorted h5py dataset without loading it (outdoor_day2 has ~10^8 events)."""

    lo, hi = 0, ts.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if ts[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--start", type=float, required=True, help="seconds after the first event")
    parser.add_argument("--duration", type=float, required=True, help="seconds")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    with h5py.File(args.src, "r") as src, h5py.File(args.dst + ".tmp", "w") as dst:
        ts = src["events/ts"]
        t_from = float(src.attrs["t0"]) + args.start
        t_to = t_from + args.duration
        i0, i1 = first_at_or_after(ts, t_from), first_at_or_after(ts, t_to)
        if i1 <= i0:
            raise SystemExit("no events in [{}, {}] s".format(args.start, args.start + args.duration))
        for key in ["xs", "ys", "ts", "ps"]:
            dst.create_dataset("events/" + key, data=src["events/" + key][i0:i1], chunks=True)
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        new_ts = dst["events/ts"]
        dst.attrs["t0"] = float(new_ts[0])
        dst.attrs["tk"] = float(new_ts[-1])
        dst.attrs["duration"] = float(new_ts[-1] - new_ts[0])
        dst.attrs["num_events"] = i1 - i0
        ps = dst["events/ps"][:]
        dst.attrs["num_pos"] = int(np.count_nonzero(ps > 0))
        dst.attrs["num_neg"] = int(len(ps) - np.count_nonzero(ps > 0))
        dst.attrs["source"] = "{} [{} s, {} s]".format(os.path.basename(args.src), args.start, args.start + args.duration)
        print("events: {} ({:.1f} s)".format(i1 - i0, dst.attrs["duration"]))

        for group in ["flow_dt1", "flow_dt4"]:
            if group not in src:
                continue
            kept, mags = 0, []
            for name in sorted(src[group].keys()):
                dset = src[group][name]
                t = float(dset.attrs["timestamp"])
                if t_from <= t <= t_to:
                    flow = dset[:]
                    out = dst.create_dataset("{}/{}".format(group, name), data=flow, compression="gzip")
                    for key, value in dset.attrs.items():
                        out.attrs[key] = value
                    mags.append(float(np.mean(np.linalg.norm(flow, axis=0))))
                    kept += 1
            print("{}: {} maps, mean |flow| {:.2f} px".format(group, kept, np.mean(mags) if mags else 0.0))
        if "flow_dt1" not in src and "flow_dt4" not in src:
            print("WARNING: no ground-truth flow in the source file")
    os.replace(args.dst + ".tmp", args.dst)
    print("Written: " + args.dst)


if __name__ == "__main__":
    main()
