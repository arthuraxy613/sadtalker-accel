# -*- coding: utf-8 -*-
"""
批量跑多组加速配置，每组重复 N 次取平均，输出 CSV 对比数据。
用法：python scripts/run_benchmarks.py
"""
import subprocess
import sys
import os
import csv
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, '.venv', 'Scripts', 'python.exe')

CONFIGS = [
    {'name': 'baseline_fp32', 'args': ['--size', '256']},
    {'name': 'fp16', 'args': ['--size', '256', '--half']},
    {'name': 'fp16_compile_aot', 'args': ['--size', '256', '--half', '--compile']},
]

N_RUNS = 3  # 每组重复次数

def run_once(name, args, i):
    result_dir = os.path.join(ROOT, 'results', f'bm_{name}_{i}')
    env = dict(os.environ)
    env['PATH'] = os.path.join(ROOT, 'tools') + os.pathsep + env.get('PATH', '')
    env['PYTHONPATH'] = os.path.join(ROOT, 'sadtalker') + os.pathsep + env.get('PYTHONPATH', '')
    cmd = [PY, os.path.join(ROOT, 'scripts', 'benchmark.py')] + args + ['--result_dir', result_dir]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    # 从输出里解析 [RESULT] 行
    metrics = {}
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith('[RESULT]'):
            body = line.replace('[RESULT]', '').strip()
            if '=' in body:
                k, v = body.split('=', 1)
                try:
                    metrics[k.strip()] = float(v.strip())
                except ValueError:
                    pass
    return metrics, p.returncode, p.stderr[-500:] if p.returncode != 0 else ''

def main():
    rows = []
    for cfg in CONFIGS:
        print(f'\n===== {cfg["name"]} =====', flush=True)
        all_metrics = []
        for i in range(N_RUNS):
            print(f'  run {i+1}/{N_RUNS}...', flush=True)
            metrics, code, err = run_once(cfg['name'], cfg['args'], i)
            if code != 0:
                print(f'  [WARN] run {i+1} failed: {err[:200]}', flush=True)
                continue
            all_metrics.append(metrics)
            r = metrics.get('facerender_render')
            a = metrics.get('avg_per_frame_ms')
            rs = f'{r:.2f}s' if isinstance(r, float) else 'N/A'
            as_ = f'{a:.1f}' if isinstance(a, float) else 'N/A'
            print(f'    -> render {rs}, avg {as_} ms/frame', flush=True)

        if not all_metrics:
            print(f'  [ERROR] all runs failed for {cfg["name"]}', flush=True)
            continue

        # 取平均
        avg = {}
        keys = all_metrics[0].keys()
        for k in keys:
            vals = [m[k] for m in all_metrics if k in m]
            if vals:
                avg[k] = sum(vals) / len(vals)
        avg['config'] = cfg['name']
        avg['n_runs'] = len(all_metrics)
        rows.append(avg)
        print(f'  AVERAGE: render {avg.get("facerender_render", 0):.2f}s, avg/frame {avg.get("avg_per_frame_ms", 0):.1f} ms', flush=True)

    # 写 CSV
    if rows:
        csv_path = os.path.join(ROOT, 'results', 'benchmark_summary.csv')
        fieldnames = ['config', 'n_runs', '3dmm_extraction', 'audio2coeff', 'facerender_render', 'frame_num', 'avg_per_frame_ms', 'total_inference']
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        print(f'\n[SUMMARY] 结果已写入 {csv_path}')
        for r in rows:
            print(f"  {r['config']}: render={r.get('facerender_render', 0):.2f}s, avg/frame={r.get('avg_per_frame_ms', 0):.1f}ms")

if __name__ == '__main__':
    main()
