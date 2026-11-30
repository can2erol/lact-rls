import torch.nn.functional as F
import torch


@torch.compile()
def silu_backprop(dy: torch.Tensor, x: torch.Tensor):
    """
    Args:
        dy: [b, d, l], gradient of the outer loss wrt the y
        x: [b, d, l], input of the silu activation
    outs:
        dx: [b, d, l], gradient of the outer loss wrt the x
        dx = dy * sigma * (1 + x * (1 - sigma))
    """
    sigma = torch.sigmoid(x)
    dx = dy * sigma * (1 + x * (1 - sigma))
    return dx


@torch.compile()
def l2_norm(x: torch.Tensor):
    """
    x: [b, l, d]
    """
    x_type = x.dtype
    ret = x / (x.norm(dim=-1, keepdim=True) + 1e-5)  # norm will upcast to float32
    return ret.type(x_type)


@torch.compile()
def zeropower_via_newtonschulz5(G):
    """
    This is an updated version of the zeropower_via_newtonschulz5 function in here:
    https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt_medium.py#L26
    The code is modified from https://github.com/MoonshotAI/Moonlight/blob/master/examples/toy_train.py#L49, which contains the original muon implementation.
    Major change: G is [b, d, d] rather than [d, d]
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    Args:
        G: [b, d, d']
    Returns:
        X: [b, d, d']
    FLOPS:  When d=d', Total FLOPS=30 * b * d^3
    """
    assert len(G.shape) == 3
    X = G.bfloat16()
    if G.size(1) > G.size(2):
        X = X.transpose(1, 2)
    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(1, 2), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for a, b, c in [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]:
        A = X @ X.transpose(1, 2)
        B = (
            b * A + c * A @ A
        )  # adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(1) > G.size(2):
        X = X.transpose(1, 2)
    return X


@torch.compile()
@torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16)
def block_causal_lact_swiglu(
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lr0: torch.Tensor,
    lr1: torch.Tensor,
    lr2: torch.Tensor,
    chunk_size: int = 2048,  # test-time training chunk size
    use_muon: bool = False,
    momentum: torch.Tensor = None,  # [b, s, 1]
    gamma: torch.Tensor = None,     # [b, s, 1] fp32 in (0, 1) for leaky ablation
):
    """
    Block causal LaCT with SwiGLU fast weight function.
        Apply then Update => Shifted Block Causal LaCT
    w0, w1, w2 are the fast weights. f(x) =  w1 @ (silu(w0 @ x) * (w2 @ x))
    """

    w0_norm = w0.norm(dim=2, keepdim=True)
    w1_norm = w1.norm(dim=2, keepdim=True)
    w2_norm = w2.norm(dim=2, keepdim=True)
    w1_0 = w1.clone() if gamma is not None else None

    if momentum is not None:
        dw1_momentum = torch.zeros_like(w1)
        dw0_momentum = torch.zeros_like(w0)
        dw2_momentum = torch.zeros_like(w2)

    q = q.transpose(1, 2)  # [b, dk, l]
    v = v.transpose(1, 2)

    output = torch.zeros_like(v)

    e_index = 0
    seq_len = k.shape[1]
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        ki = k[:, s_index:e_index, :]  # bf16
        vi = v[:, :, s_index:e_index]  # bf16
        qi = q[:, :, s_index:e_index]
        lr1i = lr1[:, s_index:e_index, :]  # [b, l, d/1] fp32
        lr2i = lr2[:, s_index:e_index, :]  # [b, l, d/1] fp32
        lr0i = lr0[:, s_index:e_index, :]  # [b, l, d/1] fp32

        h = torch.bmm(w2, qi)
        gate = F.silu(torch.bmm(w0, qi), inplace=True)
        output[:, :, s_index:e_index] = torch.bmm(w1, gate * h)

        gate_before_act = torch.bmm(w0, ki.transpose(1, 2))
        hidden_before_mul = torch.bmm(w2, ki.transpose(1, 2))

        hidden = F.silu(gate_before_act, inplace=False) * hidden_before_mul

        dhidden = torch.bmm(w1.transpose(1, 2), vi)

        dhidden_before_mul = dhidden * F.silu(gate_before_act, inplace=False)

        dgate = dhidden * hidden_before_mul
        dgate_before_act = silu_backprop(dgate, gate_before_act)

        dw1 = torch.bmm(vi, (hidden.transpose(1, 2) * lr1i).type_as(vi))  # [b, d, d]
        dw0 = torch.bmm(dgate_before_act, (ki * lr0i).type_as(dgate_before_act))
        dw2 = torch.bmm(dhidden_before_mul, (ki * lr2i).type_as(dhidden_before_mul))

        if momentum is not None:
            m_i = momentum[:, s_index:e_index, :]
            m_i = m_i.mean(dim=1, keepdim=True)

            dw0 = dw0 + dw0_momentum * m_i
            dw1 = dw1 + dw1_momentum * m_i
            dw2 = dw2 + dw2_momentum * m_i
            dw0_momentum = dw0
            dw1_momentum = dw1
            dw2_momentum = dw2

        if use_muon:
            dw1 = zeropower_via_newtonschulz5(dw1)
            dw0 = zeropower_via_newtonschulz5(dw0)
            dw2 = zeropower_via_newtonschulz5(dw2)

        if gamma is not None:
            gamma_c = gamma[:, s_index:e_index, :].mean(dim=1, keepdim=True)
            w1 = gamma_c * w1 + (1.0 - gamma_c) * w1_0 + dw1
        else:
            w1 = w1 + dw1
        w0 = w0 + dw0
        w2 = w2 + dw2

        w0 = w0 / (w0.norm(dim=2, keepdim=True) + 1e-5) * w0_norm
        w1 = w1 / (w1.norm(dim=2, keepdim=True) + 1e-5) * w1_norm
        w2 = w2 / (w2.norm(dim=2, keepdim=True) + 1e-5) * w2_norm

    s_index = e_index
    e_index = seq_len

    qi = q[:, :, s_index:e_index]
    h = torch.bmm(w2, qi)
    gate = F.silu(torch.bmm(w0, qi), inplace=True)
    output[:, :, s_index:e_index] = torch.bmm(w1, gate * h)

    return output.transpose(1, 2)


@torch.compile()
@torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16)
def prenorm_block_causal_lact_swiglu(
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lr0: torch.Tensor,
    lr1: torch.Tensor,
    lr2: torch.Tensor,
    chunk_size: int = 2048,  # test-time training chunk size
    use_muon: bool = False,
    momentum: torch.Tensor = None,  # [b, s, 1]
):
    w0_norm = w0.norm(dim=2, keepdim=True)
    w1_norm = w1.norm(dim=2, keepdim=True)
    w2_norm = w2.norm(dim=2, keepdim=True)

    w0_main, w1_main, w2_main = w0, w1, w2

    if momentum is not None:
        dw1_momentum = torch.zeros_like(w1)
        dw0_momentum = torch.zeros_like(w0)
        dw2_momentum = torch.zeros_like(w2)

    q = q.transpose(1, 2)  # [b, dk, l]
    v = v.transpose(1, 2)

    output = torch.zeros_like(v)

    e_index = 0
    seq_len = k.shape[1]
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        ki = k[:, s_index:e_index, :]  # bf16
        vi = v[:, :, s_index:e_index]  # bf16
        qi = q[:, :, s_index:e_index]
        lr1i = lr1[:, s_index:e_index, :]  # [b, l, d/1] fp32
        lr2i = lr2[:, s_index:e_index, :]  # [b, l, d/1] fp32
        lr0i = lr0[:, s_index:e_index, :]  # [b, l, d/1] fp32

        h = torch.bmm(w2, qi)
        gate = F.silu(torch.bmm(w0, qi), inplace=True)
        output[:, :, s_index:e_index] = torch.bmm(w1, gate * h)

        gate_before_act = torch.bmm(w0, ki.transpose(1, 2))
        hidden_before_mul = torch.bmm(w2, ki.transpose(1, 2))

        hidden = F.silu(gate_before_act, inplace=False) * hidden_before_mul

        dhidden = torch.bmm(w1.transpose(1, 2), vi)

        dhidden_before_mul = dhidden * F.silu(gate_before_act, inplace=False)

        dgate = dhidden * hidden_before_mul
        dgate_before_act = silu_backprop(dgate, gate_before_act)

        dw1 = torch.bmm(vi, (hidden.transpose(1, 2) * lr1i).type_as(vi))  # [b, d, d]
        dw0 = torch.bmm(dgate_before_act, (ki * lr0i).type_as(dgate_before_act))
        dw2 = torch.bmm(dhidden_before_mul, (ki * lr2i).type_as(dhidden_before_mul))

        if momentum is not None:
            m_i = momentum[:, s_index:e_index, :]
            m_i = m_i.mean(dim=1, keepdim=True)

            dw0 = dw0 + dw0_momentum * m_i
            dw1 = dw1 + dw1_momentum * m_i
            dw2 = dw2 + dw2_momentum * m_i
            dw0_momentum = dw0
            dw1_momentum = dw1
            dw2_momentum = dw2

        if use_muon:
            dw1 = zeropower_via_newtonschulz5(dw1)
            dw0 = zeropower_via_newtonschulz5(dw0)
            dw2 = zeropower_via_newtonschulz5(dw2)

        w1_main = w1_main + dw1
        w0_main = w0_main + dw0
        w2_main = w2_main + dw2

        w0 = w0_main / (w0_main.norm(dim=2, keepdim=True) + 1e-5) * w0_norm
        w1 = w1_main / (w1_main.norm(dim=2, keepdim=True) + 1e-5) * w1_norm
        w2 = w2_main / (w2_main.norm(dim=2, keepdim=True) + 1e-5) * w2_norm

    s_index = e_index
    e_index = seq_len

    qi = q[:, :, s_index:e_index]
    h = torch.bmm(w2, qi)
    gate = F.silu(torch.bmm(w0, qi), inplace=True)
    output[:, :, s_index:e_index] = torch.bmm(w1, gate * h)

    return output.transpose(1, 2)


# Adding operations for RLS

@torch.compile()
def cg_solve_3d(A: torch.Tensor, B: torch.Tensor, n_iters: int = 5, eps: float = 1e-6):
    """
    Batched Conjugate Gradient solver for A @ X = B (fp32).
    A: [b, dh, dh] SPD precision matrix
    B: [b, dh, dv] RHS
    Returns X: [b, dh, dv]
    """
    X = torch.zeros_like(B)
    R = B.clone()
    P = R.clone()
    rs_old = (R * R).sum(dim=1, keepdim=True)  # [b, 1, dv]

    for _ in range(n_iters):
        AP = torch.bmm(A, P)
        alpha = rs_old / ((P * AP).sum(dim=1, keepdim=True) + eps)
        X = X + alpha * P
        R = R - alpha * AP
        rs_new = (R * R).sum(dim=1, keepdim=True)
        P = R + (rs_new / (rs_old + eps)) * P
        rs_old = rs_new
    return X

@torch.compile()
@torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16)
def block_causal_lact_swiglu_rls(
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lr0: torch.Tensor,
    lr1: torch.Tensor,
    lr2: torch.Tensor,
    gamma: torch.Tensor,  # [b, s, 1] or [b, s, dh] fp32 in (0, 1]
    rls_lambda: torch.Tensor,  # [b, 1, 1] fp32 > 0
    chunk_size: int = 2048,
    use_muon: bool = False,
    momentum: torch.Tensor = None,
    diag_precision: bool = False,
    cg_iters: int = 5,
    basis_mode: str = "muon_raw",  # "muon_raw" | "frozen" | "residual_leaky"
    normalize_phi: bool = False,   # [RLS-V2/V3] L2-normalize SwiGLU basis features
):
    """
    Shifted Block-Causal LaCT-SwiGLU with Bayesian Leaky-RLS on readout w1.
    Supports both scalar ([b, s, 1]) and channel-wise ([b, s, dh]) forgetting gamma.
    """
    b, dv, dh = w1.shape
    w0_norm = w0.norm(dim=2, keepdim=True)
    w2_norm = w2.norm(dim=2, keepdim=True)

    w0_0 = w0.clone() if basis_mode == "residual_leaky" else None
    w2_0 = w2.clone() if basis_mode == "residual_leaky" else None

    w1_0 = w1.float()
    w1_f = w1.float()

    if diag_precision:
        P_diag = rls_lambda.squeeze(-1).expand(b, dh).clone()  # [b, dh] fp32
    else:
        eye = torch.eye(dh, device=w1.device, dtype=torch.float32).unsqueeze(0)
        P = rls_lambda * eye.expand(b, dh, dh).clone()  # [b, dh, dh] fp32

    if momentum is not None and basis_mode != "frozen":
        dw0_momentum = torch.zeros_like(w0)
        dw2_momentum = torch.zeros_like(w2)

    q = q.transpose(1, 2)  # [b, dk, l]
    v = v.transpose(1, 2)  # [b, dv, l]
    output = torch.zeros_like(v)

    e_index = 0
    seq_len = k.shape[1]
    for i in range(0, seq_len - chunk_size, chunk_size):
        s_index = i
        e_index = s_index + chunk_size

        ki = k[:, s_index:e_index, :]          # [b, C, dk]
        vi = v[:, :, s_index:e_index]          # [b, dv, C]
        qi = q[:, :, s_index:e_index]          # [b, dk, C]
        lr0i = lr0[:, s_index:e_index, :]      # [b, C, 1] fp32
        lr1i = lr1[:, s_index:e_index, :]      # [b, C, 1] fp32
        lr2i = lr2[:, s_index:e_index, :]      # [b, C, 1] fp32
        gamma_c = gamma[:, s_index:e_index, :].mean(dim=1, keepdim=True)  # [b, 1, 1|dh] fp32

        # 1. Apply current fast weights to query chunk
        h = torch.bmm(w2, qi)
        gate = F.silu(torch.bmm(w0, qi), inplace=True)
        phi_q = gate * h
        if normalize_phi:
            phi_q = F.normalize(phi_q.float(), dim=1, eps=1e-5).type_as(phi_q)
        output[:, :, s_index:e_index] = torch.bmm(w1_f.type_as(phi_q), phi_q)

        # 2. Forward on key chunk
        gate_before_act = torch.bmm(w0, ki.transpose(1, 2))
        hidden_before_mul = torch.bmm(w2, ki.transpose(1, 2))
        hidden = F.silu(gate_before_act, inplace=False) * hidden_before_mul  # [b, dh, C]

        # 3. Compute residual & update w0, w2 unless frozen
        phi = (
            F.normalize(hidden.float(), dim=1, eps=1e-5)
            if normalize_phi
            else hidden.float()
        )  # [b, dh, C]
        res = vi.float() - torch.bmm(w1_f, phi)  # [b, dv, C]

        if basis_mode != "frozen":
            err_signal = res.type_as(vi) if basis_mode == "residual_leaky" else vi
            dhidden = torch.bmm(w1_f.type_as(err_signal).transpose(1, 2), err_signal)
            dhidden_before_mul = dhidden * F.silu(gate_before_act, inplace=False)
            dgate = dhidden * hidden_before_mul
            dgate_before_act = silu_backprop(dgate, gate_before_act)

            dw0 = torch.bmm(dgate_before_act, (ki * lr0i).type_as(dgate_before_act))
            dw2 = torch.bmm(dhidden_before_mul, (ki * lr2i).type_as(dhidden_before_mul))

            if momentum is not None:
                m_i = momentum[:, s_index:e_index, :].mean(dim=1, keepdim=True)
                dw0 = dw0 + dw0_momentum * m_i
                dw2 = dw2 + dw2_momentum * m_i
                dw0_momentum = dw0
                dw2_momentum = dw2

            if use_muon:
                dw0 = zeropower_via_newtonschulz5(dw0)
                dw2 = zeropower_via_newtonschulz5(dw2)

            if basis_mode == "residual_leaky":
                g_w = gamma_c.type_as(w0)
                w0 = g_w * w0 + (1.0 - g_w) * w0_0 + dw0
                w2 = g_w * w2 + (1.0 - g_w) * w2_0 + dw2
            else:
                w0 = w0 + dw0
                w2 = w2 + dw2

            w0 = w0 / (w0.norm(dim=2, keepdim=True) + 1e-5) * w0_norm
            w2 = w2 / (w2.norm(dim=2, keepdim=True) + 1e-5) * w2_norm

        # 4. Bayesian Leaky-RLS update on readout w1 (strictly in fp32)
        with torch.amp.autocast("cuda", enabled=False):
            w_phi = phi * lr1i.transpose(1, 2).float()        # [b, dh, C]
            rhs = (
                torch.bmm(res, w_phi.transpose(1, 2))
                + (1.0 - gamma_c) * rls_lambda * (w1_0 - w1_f)
            )                                                 # [b, dv, dh]

            if diag_precision:
                H_diag = (w_phi * phi).sum(dim=-1)            # [b, dh]
                g_flat = gamma_c.squeeze(1)                   # [b, 1] or [b, dh]
                P_diag = g_flat * P_diag + (1.0 - g_flat) * rls_lambda.squeeze(-1) + H_diag
                delta_w1 = rhs / (P_diag.unsqueeze(1) + 1e-6)
            else:
                H_c = torch.bmm(w_phi, phi.transpose(1, 2))   # [b, dh, dh]
                P = gamma_c * P + (1.0 - gamma_c) * rls_lambda * eye + H_c
                L = torch.linalg.cholesky(P + 1e-5 * eye)
                delta_w1 = torch.cholesky_solve(rhs.transpose(1, 2), L).transpose(1, 2)

            w1_f = w1_f + delta_w1

    # Last chunk: apply without updating
    qi = q[:, :, e_index:seq_len]
    h = torch.bmm(w2, qi)
    gate = F.silu(torch.bmm(w0, qi), inplace=True)
    phi_q = gate * h
    if normalize_phi:
        phi_q = F.normalize(phi_q.float(), dim=1, eps=1e-5).type_as(phi_q)
    output[:, :, e_index:seq_len] = torch.bmm(w1_f.type_as(phi_q), phi_q)

    return output.transpose(1, 2)
