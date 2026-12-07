"""Notebook support: preserve command logs and display completed comparisons.

No Google Colab, LLM, policy, or simulator imports. Algorithms stay in their own
modules; Matplotlib is imported only when a completed comparison is plotted.
"""

import csv
import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev


def run_logged(command, *, cwd, log_path):
    """Stream one command and save its status/time, including normal interruption.

    Commands are argv lists, not shell strings. Rerunning requires fresh log
    paths so earlier attempts and their costs cannot disappear from the record.
    """
    log_path = Path(log_path)
    record_path = log_path.with_suffix('.json')
    if log_path.exists() or record_path.exists():
        raise FileExistsError('Command artifacts already exist; create a fresh notebook session.')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = {'command': [str(part) for part in command], 'cwd': str(cwd),
              'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'started'}

    def persist():
        record_path.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    persist()
    process = None
    try:
        with log_path.open('x', encoding='utf-8') as log:
            process = subprocess.Popen(
                record['command'], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1,
                env={**os.environ, 'PYTHONUNBUFFERED': '1'},
            )
            last_flush = time.perf_counter()
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                # Avoid a Drive flush for every line of SB3's verbose output.
                if time.perf_counter() - last_flush >= 5:
                    log.flush()
                    last_flush = time.perf_counter()
            record['returncode'] = process.wait()
            if record['returncode'] != 0:
                raise subprocess.CalledProcessError(record['returncode'], record['command'])
        record['status'] = 'complete'
        return record
    except BaseException as error:
        record['status'] = 'interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'error'
        record['error'] = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        if process is not None:
            if process.poll() is None:
                # Let the Python child save interruption metadata on Colab.
                if record['status'] == 'interrupted' and os.name != 'nt':
                    process.send_signal(signal.SIGINT)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            record['returncode'] = process.returncode
            if process.stdout is not None:
                process.stdout.close()
        record['elapsed_seconds'] = time.perf_counter() - started
        persist()


def completed_comparison(directory):
    """Read only this comparison's completed runs; reject partial/mismatched sets."""
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    comparison = json.loads((directory / 'comparison_summary.json').read_text(encoding='utf-8'))
    if comparison.get('status') != 'complete':
        raise ValueError('Comparison is incomplete; inspect its logs and partial CSVs.')
    settings = config['settings']
    expected = {(condition, seed) for condition in settings['conditions'] for seed in settings['seeds']}
    recorded = [(run['condition'], run['seed']) for run in comparison['completed_runs']]
    if len(recorded) != len(expected) or set(recorded) != expected:
        raise ValueError('Completed-run manifest does not match the configured conditions and seeds.')
    expected_steps = [0, *range(settings['eval_freq'], settings['total_timesteps'], settings['eval_freq']),
                      settings['total_timesteps']]
    runs = []
    for condition, seed in recorded:
        run_dir = directory / f'{condition}_seed{seed}'
        summary = json.loads((run_dir / 'run_summary.json').read_text(encoding='utf-8'))
        if (summary.get('status') != 'complete' or summary.get('condition') != condition
                or summary.get('seed') != seed or summary.get('real_training_steps') != settings['total_timesteps']):
            raise ValueError(f'Incomplete or mismatched run: {run_dir}')
        with (run_dir / 'evaluations.csv').open(newline='', encoding='utf-8') as file:
            rows = [{key: float(value) for key, value in row.items()}
                    for row in csv.DictReader(file) if row.get('real_steps')]
        if [row['real_steps'] for row in rows] != expected_steps:
            raise ValueError(f'Missing, duplicate, or out-of-order evaluation checkpoints: {run_dir}')
        runs.append((condition, seed, summary, rows))
    return config, comparison, runs


def plot_comparison(directory):
    """Plot matched checkpoints, with honest seed spread and proposal cost labels."""
    import matplotlib.pyplot as plt

    directory = Path(directory)
    config, _, runs = completed_comparison(directory)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    colors = {'random': '#2864b4', 'llm': '#bf6628', 'controller': '#33825b'}
    for condition in config['settings']['conditions']:
        group = [rows for name, _, _, rows in runs if name == condition]
        steps = [row['real_steps'] for row in group[0]]
        successes = [[rows[index]['success_rate'] for rows in group] for index in range(len(steps))]
        returns = [[rows[index]['mean_return'] for rows in group] for index in range(len(steps))]
        times = [mean(rows[index]['elapsed_seconds_plus_proposal_unamortized'] for rows in group)
                 for index in range(len(steps))]
        averages = [mean(values) for values in successes]
        color = colors[condition]
        for axis, x, values in ((axes[0], steps, successes), (axes[2], steps, returns)):
            centers = [mean(items) for items in values]
            spreads = [stdev(items) if len(items) > 1 else 0.0 for items in values]
            axis.plot(x, centers, label=condition, color=color)
            if len(group) > 1:
                lower = [center - spread for center, spread in zip(centers, spreads)]
                upper = [center + spread for center, spread in zip(centers, spreads)]
                if axis is axes[0]:
                    lower = [max(0, value) for value in lower]
                    upper = [min(1, value) for value in upper]
                axis.fill_between(x, lower, upper, color=color, alpha=.15)
        axes[1].plot(times, averages, label=condition, color=color, marker='.', markersize=3)
    for axis, title, xlabel, ylabel in zip(
        axes,
        ['Learning versus interactions', 'Learning versus recorded time', 'Task return'],
        ['Real training interactions', 'Mean time to checkpoint (seconds)', 'Real training interactions'],
        ['Success rate', 'Success rate', 'Mean task return'],
    ):
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=.2)
        axis.legend()
    axes[0].set_ylim(-.03, 1.03)
    axes[1].set_ylim(-.03, 1.03)
    fig.suptitle(f"PandaReach | {len(config['settings']['seeds'])} RL seed(s)")
    fig.text(.5, .01, 'Shading: ±1 sample SD across RL seeds, not a confidence interval. '
             'Time panel: mean elapsed at matched checkpoints; LLM includes full proposal cost per run.\n'
             'These curves use development goals. Separate final-goal results are in the run summaries.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .95))
    destination = directory / 'initialization_learning_curves.png'
    fig.savefig(destination, dpi=180, bbox_inches='tight')
    return fig, destination
