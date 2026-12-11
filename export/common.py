"""Shared setup for the browser-export spike: build configs, model and the feature dict exactly as predict_rna.py does."""
import os, sys
os.environ.setdefault("LAYERNORM_TYPE", "openfold")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import torch


def setup(input_json, dump_dir, extra=(), device=None):
    sys.argv = ["predict_rna.py", "--use_wandb", "False", "--input_json_path", input_json, "--dump_dir", dump_dir,
                "--load_checkpoint_dir", os.path.join(REPO, "release_data/checkpoints"), "--model_name", "nucleo_post_casp",
                "--seeds", "101", "--sample_diffusion.N_sample", "5", "--sample_diffusion.N_step", "200",
                "--triangle_attention", "torch", "--triangle_multiplicative", "torch", "--num_workers", "0", *extra]
    import runner.predict_rna as P
    P.require_ccd_files("predict_rna.py")
    P.pop_runner_args()
    configs = {**P.configs_base, **{"data": P.data_configs}, **P.inference_rna_configs, "dump_chemmap": False}
    configs = P.parse_configs(configs=configs, arg_str=P.parse_sys_args(), fill_required_with_null=True)
    if configs.model_name in P.model_configs:
        configs.update(P.ConfigDict(P.model_configs[configs.model_name]))
    P.apply_checkpoint_config(configs, f"{configs.load_checkpoint_dir}/{configs.model_name}.pt",
                              P.RUN_ARGS["ckpt_config"], P.RUN_ARGS["override_ckpt_config"], log=print)
    P.require_supported_options("predict_rna.py", configs)
    runner = P.NucleoInferenceRunner(configs)
    if device is not None:
        runner.device = torch.device(device); runner.model.to(runner.device)
    dl = P.get_rna_inference_dataloader(configs=configs)
    P.seed_everything(seed=101, deterministic=configs.deterministic)
    data, atom_array, err = next(iter(dl))[0]
    assert not err, err
    return P, configs, runner, data, atom_array
