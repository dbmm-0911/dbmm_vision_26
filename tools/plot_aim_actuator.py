"""Plot the independent actuator test rollout (CSV argument, PNG argument)."""
import csv
import math
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open(sys.argv[1]) as stream:
    rows = list(csv.DictReader(stream))
fig, axes = plt.subplots(4, 1, figsize=(9, 10), constrained_layout=True)
for ax, scenario, title in zip(axes, ['matched_sine', 'constrained_step', 'mismatched_sine', 'talos_pid_equations'],
                              ['Matched actuator model', 'Constrained angle step', 'Plant K -20%, tau +25%', 'Simulator PID equations at 120 Hz (isolated axes)']):
    data = [row for row in rows if row['scenario'] == scenario]
    time = [float(row['time_s']) for row in data]
    for axis, color in [('yaw', 'tab:blue'), ('pitch', 'tab:orange')]:
        for kind, style in [('reference', '--'), ('actual', '-')]:
            ax.plot(time, [math.degrees(float(row[f'{kind}_{axis}_rad'])) for row in data],
                    style, color=color, label=f'{axis} {kind}', linewidth=1.4)
    ax.set_title(title)
    ax.set_ylabel('Angle (deg)')
    ax.grid(alpha=.25)
axes[0].legend(ncol=2, fontsize=8)
axes[-1].set_xlabel('Time (s)')
fig.savefig(sys.argv[2], dpi=160)
