# OptiLine-Py

Raceline Optimisation Toolkit.

**Installation**

[PyPI](https://pypi.org/project/OptiLine-Py/)

📖 **Full documentation**

The full package manual is available here:

➡️ [OptiLine Manual (PDF)](Docs/OptiLine_Manual.pdf)

This document explains:

- Installation
- Package structure
- Different Modules
- Solver algorithms
- Usage examples
- Track and GGV formats

➡️ [Test files](tests/)

To gain a better understanding of how to use the package, please review the provided test files.

➡️ [Extra experiments](https://github.com/amirali78frz/OptiLine_experiments.git)

For extra experiments with the package, please see the OptiLine_experiments repository.

## Licence

OptiLine-Py is released under the GNU Lesser General Public License v3.0 (see [LICENSE](LICENSE)).

- Parts of `utils.py`, `KinematicProfs.py`, `solvers.py` and `opt_mintime.py` are adapted, with modifications, from [global_racetrajectory_optimization](https://github.com/TUMFTM/global_racetrajectory_optimization) and [trajectory_planning_helpers](https://github.com/TUMFTM/trajectory_planning_helpers) of the Institute of Automotive Technology, Technical University of Munich (LGPL-3.0).
- The maps in `maps/` come from [f1tenth_racetracks](https://github.com/f1tenth/f1tenth_racetracks) and are under the GNU General Public License v3.0 (see [maps/LICENSE](maps/LICENSE)). The exceptions are Berlin, Modena, `ggv.csv` and `ax_max_machines.csv`, which are taken or adapted from global_racetrajectory_optimization (LGPL-3.0), and `Zoo_Maps`, which was generated with `MapBuilder` (LGPL-3.0).
