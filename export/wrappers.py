"""The three export graphs for the browser spike, as thin wrappers over the Nucleo modules (fp32, torch kernels).

Features enter as positional tensors (names in FEATS) so that the exported graphs are not tied to one target's values;
shapes are fixed at export (N_token, N_atom of the traced target).
"""
import torch
import torch.nn as nn
from nucleo.model import sample_confidence
from nucleo.model.nucleo import update_input_feature_dict

import nucleo.model.utils as _U


def _all_msa_rows(n, device, lower_bound=1, strategy="random"):
    """Every MSA row, in order: one valid draw of the trunk's random MSA subsample, and deterministic for the export."""
    return torch.arange(n, device=device)


_U.sample_indices = _all_msa_rows

KW = dict(triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None)


def prepare_features(model, f):
    f["atom_template_inject_mode"] = "both"
    f = model.relative_position_encoding.generate_relp(f)
    return update_input_feature_dict(f)


def split_features(f):
    """(names, tensors) of the tensor features; the rest (pad_info, strings, ints) stay constants of the trace."""
    names = sorted(k for k, v in f.items() if torch.is_tensor(v))
    return names, [f[k] for k in names]


class _Base(nn.Module):
    def __init__(self, model, f, names):
        super().__init__()
        self.m, self.names = model, names
        self.const = {k: v for k, v in f.items() if not torch.is_tensor(v)}

    def fd(self, feats):
        d = dict(self.const)
        d.update(dict(zip(self.names, feats)))
        return d


class TrunkCycle(_Base):
    """One recycle (Supplementary Algorithm 1, lines 1-5 and 8-16) plus the diffusion conditioning cache.

    (s_prev, z_prev, *feats) -> s_inputs, s, z, pair_z, p_lm, c_l. Start from zeros; call N_cycle times.
    """

    def forward(self, s_prev, z_prev, *feats):
        m, f = self.m, self.fd(feats)
        s_inputs = m.input_embedder(f, inplace_safe=False, chunk_size=None)
        s_init = m.linear_no_bias_sinit(s_inputs)
        z_init = m.linear_no_bias_zinit1(s_init)[..., None, :] + m.linear_no_bias_zinit2(s_init)[..., None, :, :]
        z_init = z_init + m.relative_position_encoding(f["relp"])
        z_init = z_init + m.linear_no_bias_token_bond(f["token_bonds"].unsqueeze(dim=-1))
        s = s_init + m.linear_no_bias_s(m.layernorm_s(s_prev))
        z = z_init + m.linear_no_bias_z_cycle(m.layernorm_z_cycle(z_prev))
        z_tpl = m.template_embedder(f, s_inputs, s, z, pair_mask=f.get("pair_mask"), **KW)
        if z_tpl is not None:
            z = z + z_tpl
        z = m.msa_module(f, z, s_inputs, pair_mask=None, **KW)
        s, z = m.pairformer_stack(s, z, pair_mask=None, **KW)
        dm = m.diffusion_module
        pair_z = dm.diffusion_conditioning.prepare_cache(f["relp"], z, False)
        p_lm, c_l = dm.atom_attention_encoder.prepare_cache(
            f["ref_pos"], f["ref_charge"], f["ref_mask"], f["ref_element"], f["ref_atom_name_chars"],
            f["atom_to_token_idx"], f["d_lm"], f["v_lm"], f["pad_info"], "", pair_z, False, None, None, "both")
        return s_inputs, s, z, pair_z, p_lm, c_l


class DiffusionStep(_Base):
    """One denoiser call: (x_noisy [S, N_atom, 3], t_hat [S], s_inputs, s, pair_z, p_lm, c_l, *feats) -> x_denoised."""

    def forward(self, x_noisy, t_hat, s_inputs, s, pair_z, p_lm, c_l, *feats):
        return self.m.diffusion_module(
            x_noisy=x_noisy, t_hat_noise_level=t_hat, input_feature_dict=self.fd(feats), s_inputs=s_inputs, s_trunk=s,
            z_trunk=None, pair_z=pair_z, p_lm=p_lm, c_l=c_l, chunk_size=None, inplace_safe=False,
            enable_efficient_fusion=True)


class Confidence(_Base):
    """(x_pred [S, N_atom, 3], s_inputs, s, z, *feats) -> atom_plddt [S, N_atom] in 0..1, pae [S, N, N], pde [S, N, N] in A."""

    def forward(self, x_pred, s_inputs, s, z, *feats):
        m = self.m
        plddt, pae, pde, _ = m.confidence_head(
            input_feature_dict=self.fd(feats), s_inputs=s_inputs, s_trunk=s, z_trunk=z, pair_mask=None,
            x_pred_coords=x_pred, **KW)
        L = m.configs.loss
        gb = sample_confidence.get_bin_params
        sc = sample_confidence.logits_to_score
        return sc(plddt, **gb(L.plddt)), sc(pae, **gb(L.pae)), sc(pde, **gb(L.pde))


def noise_schedule(n_step, s_max=160.0, s_min=4e-4, rho=7.0, sigma_data=16.0):
    import numpy as np
    i = np.arange(n_step + 1, dtype=np.float64) / n_step
    t = sigma_data * (s_max ** (1 / rho) + i * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
    t[-1] = 0
    return t
