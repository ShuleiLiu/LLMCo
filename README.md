# LLMCo

Official implementation of **[Embodied Robot Design via Large Language Model-Assisted Task Generation and Knowledge Transfer](https://ieeexplore.ieee.org/document/11827163)**

Shulei Liu, Cheng He, Sanaz Mostaghim, and Handing Wang  
*IEEE Transactions on Evolutionary Computation*, 2026 · [DOI](https://doi.org/10.1109/TEVC.2026.3760093)

## How LLMCo works

LLMCo jointly optimizes a soft robot’s body and controller. An evolutionary algorithm searches over voxel-based bodies, and proximal policy optimization (PPO) trains a controller for each candidate. On difficult tasks, many early designs make little progress, so their rewards provide little guidance for choosing the next generation.

LLMCo uses a large language model (LLM) to create an easier version of the task and transfer what the search learns back to the original task.

1. **Generate an auxiliary task.** The LLM uses the target task description, environment layout, and image to simplify the environment while preserving the objective.
2. **Evolve robots on the auxiliary task.** A genetic algorithm evaluates candidate bodies with PPO and records their fitness and parent–offspring relationships.
3. **Transfer designs and evolutionary trajectories.** LLMCo traces a successful design back through its ancestors. This sequence of bodies and fitness scores shows the LLM which changes improved performance. The target population combines transferred designs, LLM proposals, and random samples.
4. **Refine designs on the target task.** If the offspring fail to improve the best fitness, LLMCo can prompt the LLM again using a trajectory from the target task. PPO evaluates the resulting designs on the original task.

## Code guide

| File | Purpose |
| --- | --- |
| [run_llmCo.py](examples/run_llmCo.py) | Select tasks, runs, and the target evaluation budget |
| [generate_env.py](examples/mto_env/generate_env.py) | Build the task prompt, generate an auxiliary environment, and check that it loads |
| [sga.py](examples/ga/sga.py) | Run the auxiliary genetic algorithm |
| [llmCo.py](examples/ga/llmCo.py) | Construct trajectories, initialize the target population, and run the evolutionary search |
| [generate_structure.py](examples/mto_env/generate_structure.py) | Prompt the LLM for candidate robot bodies |
| [run.py](examples/ppo/run.py) | Train controllers with PPO |

## Setup

This repository uses the EvoGym simulator and its original dependency stack. The following commands target Linux with Conda, a C++ compiler, CMake, and OpenGL.

```bash
git clone --recurse-submodules https://github.com/ShuleiLiu/evogym-LLMCo.git
cd evogym-LLMCo
sudo apt-get install build-essential cmake xorg-dev libglu1-mesa-dev

conda create -n llmco python=3.8 -y
conda activate llmco
python -m pip install "pip<24.1" "setuptools<66" "wheel<0.39"
sed 's|git+git://github.com/|git+https://github.com/|g' requirements.txt > requirements-https.txt
python -m pip install -r requirements-https.txt
python -m pip install pandas "openai>=1,<2"
python setup.py install
```

The HTTPS substitution preserves the dependency revisions in [requirements.txt](requirements.txt). LLMCo also imports pandas and the OpenAI Python client.

### Before running an experiment

> [!IMPORTANT]
> The current release requires local configuration and a small source fix before the first run.

- **Model access.** In both [generate_env.py](examples/mto_env/generate_env.py) and [generate_structure.py](examples/mto_env/generate_structure.py), replace the entire placeholder client initialization with `client = OpenAI()` and set `OPENAI_API_KEY` in your shell. Set `OPENAI_BASE_URL` if you use a custom endpoint. Both scripts request `gpt-5`. Task generation requires image input. API calls may incur charges.
- **Environment JSON.** In `build_env_prompt()`, replace the machine-specific assignment with `json_file_path = Path(__file__).resolve().parents[2] / "evogym" / "envs" / "sim_files" / f"{env_name}.json"`.
- **Task image.** Replace the masked `image_url` value in the same function with a model-accessible URL for the selected task. For the default run, use [BeamSlider-v0.png](https://raw.githubusercontent.com/ShuleiLiu/evogym-LLMCo/main/examples/env_img/BeamSlider-v0.png).
- **Undefined helper.** `build_env_prompt()` calls `get_rules(env_name)` without defining or importing it. The local variable `rules` is unused in the current prompt, so you can remove the line `rules = get_rules(env_name)` before running.

## Run LLMCo

After completing the steps above, launch the experiment from the `examples` directory. The scripts resolve data paths relative to the working directory.

```bash
cd examples
python run_llmCo.py
```

The default run uses **BeamSlider-v0** with a **5 × 5** body grid and a population of **20**. The total budget is **300 robot evaluations**.

| Stage | Evaluations | PPO training iterations per robot | Where to configure |
| --- | ---: | --- | --- |
| Auxiliary | 100 | 80% of the target limit, rounded down | [ga/llmCo.py](examples/ga/llmCo.py) |
| Target | 200 | Task-specific limit from [term_conds.py](examples/utils/term_conds.py) | [run_llmCo.py](examples/run_llmCo.py) |

Both stages default to 20 workers. Adjust `num_cores` in **both** files for your machine. To change tasks, edit `tasks` in the launcher and update the task image accordingly. The launcher also lists `Lifter-v0`, `Carrier-v1`, `ObstacleTraverser-v1`, `Hurdler-v0`, `PlatformJumper-v0`, and `GapJumper-v0`.

### Outputs

For run 1 of the default task, look under `examples/`:

- `saved_data_ga/GA_eBeamSlider-v0_1/` contains the auxiliary search history, including fitness scores and parent IDs.
- `saved_data_llmco/LLMCo_BeamSlider-v0_1/` contains the target search log (`generations.csv`), robot bodies (`structures/`), trained controllers (`controllers/`), and LLM token counts (`token_usage.csv`).

Use a new run index for each independent trial to keep results separate.

## Citation

If you use LLMCo in your research, please cite:

```bibtex
@article{liu2026llmco,
  author  = {Liu, Shulei and He, Cheng and Mostaghim, Sanaz and Wang, Handing},
  title   = {Embodied Robot Design via Large Language Model-Assisted Task Generation and Knowledge Transfer},
  journal = {IEEE Transactions on Evolutionary Computation},
  year    = {2026},
  doi     = {10.1109/TEVC.2026.3760093}
}
```

## Acknowledgments

LLMCo builds on [Evolution Gym](https://github.com/EvolutionGym/evogym). Please also cite [Bhatia et al., *Evolution Gym: A Large-Scale Benchmark for Evolving Soft Robots*, NeurIPS 2021](https://evolutiongym.github.io/) when using the benchmark.
