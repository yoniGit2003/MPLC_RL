"""The experiments. Each script makes one kind of run into its own folder outputs/<script name>_<date_time>[_job<id>]/;
the analyse_* / compare_* scripts read finished folders (and are also called at the end of a run).

Run from the project root as modules, e.g. `python -m experiments.train_rl_controller --reward beat_ga`
(on the cluster: `sbatch cluster/job.sbatch experiments/train_rl_controller.py ...`, see CLUSTER.md).

  wfm_vs_ga_sorter.py       WFM and GA over a grid of mode and plane counts    -> analyse_wfm_vs_ga_sorter.py
  ga_instance_variation.py  plain GA on many problems of one size               -> analyse_ga_instance_variation.py
  train_rl_controller.py    train, validate and test the RL controller (GA+RL)  -> compare_methods.py
  tune_baselines.py         tuned GA and vanilla GD, tuned on development problems -> compare_methods.py

compare_methods.py puts WFM, vanilla GD, plain GA, tuned GA and the RL controllers side by side on the same
test problems, in numbers (analysis.log) and figures.
"""
