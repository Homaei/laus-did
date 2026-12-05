"""tab:psisweep -- Psi_k separation over (k, W), under the eq. (23) normaliser.

Clean vs A1-undefended StubPolicy trajectories on the calibration seeds, all
layers off; full windows only.  Separation = (mean_att - mean_clean) / pooled
sd.  Rows marked * have W at or below the revisit period R/E[alpha].  Output
goes to stdout (stored as results/rev1/phase2/cpu/psi_sweep.txt).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from laus_did.config import Config
from laus_did.defenses import concentration_statistic
from laus_did.policy import StubPolicy
from laus_did.runner import run_condition

cfg = Config().with_defence(enable_l1=False, enable_l2=False, enable_l3=False,
                            enable_l4=False, enable_l5=False)
seeds = cfg.run.calib_seeds
clean = [r.assignments for r in run_condition(cfg, "clean", "clean", seeds=seeds, policy=StubPolicy(cfg))]
att = [r.assignments for r in run_condition(cfg, "A1_undefended", "A1", seeds=seeds, policy=StubPolicy(cfg))]
R, Ea = cfg.traffic.service_rate, cfg.traffic.arrival_mean
print(f"revisit period R/E[alpha] = {R}/{Ea} = {R/Ea:.1f} slots; "
      f"full windows only; {len(seeds)} calibration seeds\n")
print(f"{'':>3}{'':>4}{'clean mean':>12}{'clean sd':>10}{'att mean':>10}{'att sd':>9}{'sep':>8}")
for k in (1, 2):
    for W in (4, 8, 12, 16, 20):
        def vals(tr):
            return np.array([concentration_statistic(t[:i+1], cfg.mission.n_sensor,
                                                     cfg.mission.n_uav, k, W)
                             for t in tr for i in range(W-1, len(t))])
        c, a = vals(clean), vals(att)
        pooled = np.sqrt((c.std()**2 + a.std()**2)/2)
        sep = (a.mean()-c.mean())/pooled if pooled > 0 else float('nan')
        mark = " " if W > R/Ea else "*"
        print(f"k={k}{mark}{W:4d}{c.mean():12.4f}{c.std():10.4f}{a.mean():10.4f}"
              f"{a.std():9.4f}{sep:8.2f}")
print("\n* window below the revisit period")
