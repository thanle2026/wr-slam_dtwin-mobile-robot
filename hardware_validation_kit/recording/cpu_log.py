#!/usr/bin/env python3
"""Log CPU and memory of the processes whose command line contains a pattern, once per second.
  python3 cpu_log.py --match slam_toolbox --out runs/loop_r1/cpu_slam_toolbox.csv"""
import argparse, time, psutil
ap = argparse.ArgumentParser(); ap.add_argument('--match', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
with open(a.out, 'w') as f:
    f.write('t,cpu_percent,rss_mb\n'); procs = {}
    while True:
        for p in psutil.process_iter(['pid', 'cmdline']):
            if a.match in ' '.join(p.info['cmdline'] or []) and p.pid not in procs: procs[p.pid] = p; p.cpu_percent(None)
        time.sleep(1.0); cpu = rss = 0.0
        for pid, p in list(procs.items()):
            try: cpu += p.cpu_percent(None); rss += p.memory_info().rss / 2 ** 20
            except psutil.NoSuchProcess: procs.pop(pid)
        f.write(f'{time.time():.3f},{cpu:.1f},{rss:.1f}\n'); f.flush()
