"""The experiments. Each script writes one folder under outputs/, named for what the run is rather than
for when it happened (outputs/rl_crosstalk_55modes_5masks/, outputs/baselines/55modes_5masks/); the date,
the host and the Slurm job id are in that folder's run.log. Running the same thing again continues it,
because every script skips the work whose file is already there. The analyse_* / compare_* scripts read
finished folders (and are also called at the end of a run).

Run from the project root as modules, e.g. `python -m experiments.train_rl_controller`
(on the cluster: `sbatch cluster/job.sbatch experiments/train_rl_controller.py ...`, see CLUSTER.md).

  wfm_vs_ga_sorter.py       WFM and GA over a grid of mode and plane counts    -> analyse_wfm_vs_ga_sorter.py
  ga_instance_variation.py  plain GA on many problems of one size               -> analyse_ga_instance_variation.py
  train_rl_controller.py    train, validate and test the RL controller (GA+RL)  -> compare_methods.py
  baselines.py              vanilla GD, and a controller's path replayed knob by knob -> compare_methods.py

compare_methods.py puts WFM, vanilla GD, plain GA, the RL controllers and the ablations of a controller's
path side by side on the same test problems, in numbers (analysis.log) and figures.
"""
