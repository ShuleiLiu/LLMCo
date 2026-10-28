import os
from utils.term_conds import get_term_cond
from ga.llmCo import run_llmCo
from ga.sga import run_sga
from mto_env.generate_env import gener_env
import random
import numpy as np


if __name__ == "__main__":

    base_seed = 20
    tasks = [
        'BeamSlider-v0',
        # 'Lifter-v0',
        # 'Carrier-v1',
        # 'ObstacleTraverser-v1',
        # 'Hurdler-v0',
        # 'PlatformJumper-v0',
        # 'GapJumper-v0',
             ]


    for i in range(len(tasks)):

        for t in [1]:

            hard_env_name = tasks[i]
            tc, level = get_term_cond(hard_env_name)

            seed = base_seed + t
            random.seed(seed)
            np.random.seed(seed)


            run_llmCo(
                env_name = hard_env_name,
                train_iters = tc,
                ind_run = t,
                max_evaluations = 200,
                num_cores = 20,
            )
