"""ME-SSM 的跨平台 selective_scan 分派层。

原仓库在 ``nets/Model.py`` 中直接 ``from mamba_ssm.ops.selective_scan_interface
import selective_scan_fn, selective_scan_ref``，而 mamba_ssm 的 CUDA 内核只有
Linux 预编译版本，Windows 上无法安装。本模块按优先级自动挑选可用后端，并对外
暴露与 mamba_ssm 完全兼容的 ``selective_scan_fn`` / ``selective_scan_ref``，
使 ``nets/Model.py`` 只需替换导入来源即可跨平台运行。

后端优先级
----------
1. ``mamba_ssm``（官方 CUDA 内核，最快；仅 Linux 可用）
2. 本仓库 ``kernels/selective_scan`` 本地编译出的 ``selective_scan_cuda_*``
   扩展（Windows/Linux 均可通过 ``python setup.py build_ext --inplace`` 得到）
3. 纯 PyTorch 分块实现（任意平台可跑，但显存/速度代价高，仅作兜底与正确性参考）

公开接口
--------
``selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
delta_softplus=False, return_last_state=False)``

张量约定（与 mamba_ssm 一致）
    u, delta : (B, G*D, L)
    A        : (G*D, N)
    B, C     : (B, G, N, L)
    D        : (G*D,)
    z        : (B, G*D, L)
"""

import os
import sys
import warnings

import torch
import torch.nn.functional as F

__all__ = ["selective_scan_fn", "selective_scan_ref", "BACKEND"]

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_KERNELS_DIR = os.path.normpath(os.path.join(_THIS_DIR, os.pardir, "kernels", "selective_scan"))


# ---------------------------------------------------------------------------
# 后端 1：mamba_ssm（Linux 官方 CUDA 内核）
# ---------------------------------------------------------------------------
def _load_mamba_ssm():
    try:
        from mamba_ssm.ops.selective_scan_interface import (
            selective_scan_fn as _fn,
            selective_scan_ref as _ref,
        )
        return _fn, _ref, "mamba_ssm"
    except Exception:
        return None, None, None


# ---------------------------------------------------------------------------
# 后端 2：本地编译的 CUDA 扩展
# ---------------------------------------------------------------------------
def _import_local_extension():
    if os.path.isdir(_KERNELS_DIR) and _KERNELS_DIR not in sys.path:
        sys.path.insert(0, _KERNELS_DIR)
    for name in (
        "selective_scan_cuda_oflex",
        "selective_scan_cuda_core",
        "selective_scan_cuda_ndstate",
        "selective_scan_cuda",
    ):
        try:
            return name, __import__(name)
        except Exception:
            continue
    return None, None


def _build_cuda_fn(ext_name, ext):
    """按扩展变体包装出 mamba 兼容的 selective_scan_fn。"""

    if ext_name == "selective_scan_cuda_oflex":

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u, delta, A, B, C, D, delta_bias, delta_softplus):
                ctx.delta_softplus = delta_softplus
                out, x, *rest = ext.fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, 1, True)
                ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
                return out

            @staticmethod
            def backward(ctx, dout):
                u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
                if dout.stride(-1) != 1:
                    dout = dout.contiguous()
                grads = ext.bwd(u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1)
                return tuple(grads[:7]) + (None,)

    elif ext_name == "selective_scan_cuda_core":

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u, delta, A, B, C, D, delta_bias, delta_softplus):
                ctx.delta_softplus = delta_softplus
                out, x, *rest = ext.fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, 1)
                ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
                return out

            @staticmethod
            def backward(ctx, dout):
                u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
                if dout.stride(-1) != 1:
                    dout = dout.contiguous()
                grads = ext.bwd(u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1)
                return tuple(grads[:7]) + (None,)

    else:  # selective_scan_cuda_ndstate / selective_scan_cuda（mamba_ssm 同款调用约定）

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u, delta, A, B, C, D, delta_bias, delta_softplus):
                ctx.delta_softplus = delta_softplus
                out, x, *rest = ext.fwd(u, delta, A, B, C, D, None, delta_bias, delta_softplus)
                ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
                return out

            @staticmethod
            def backward(ctx, dout):
                u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
                if dout.stride(-1) != 1:
                    dout = dout.contiguous()
                grads = ext.bwd(u, delta, A, B, C, D, None, delta_bias, dout, x, None, None,
                                ctx.delta_softplus, False)
                return tuple(grads[:7]) + (None,)

    apply_fn = _Fn.apply

    def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                          delta_softplus=False, return_last_state=False):
        if return_last_state:
            raise NotImplementedError(
                "本地 CUDA 后端暂不支持 return_last_state=True（ME-SSM 未使用该参数）")
        # mamba_ssm 的 SelectiveScanFn.forward 会先对输入做受保护的 contiguous 归一化，
        # 而 csms6s.py 中的 oflex/core 包装没有这一步（VMamba 自身传入的张量恰好已经连续）。
        # ME-SSM 的 SS2D 里 Bs/Cs 来自 torch.split 的切片视图，末维 stride 不一定为 1，
        # 直接喂给本地扩展会触发 TORCH_CHECK(B.stride(-1) == 1) 失败，故在此补齐归一化。
        if u.stride(-1) != 1:
            u = u.contiguous()
        if delta.stride(-1) != 1:
            delta = delta.contiguous()
        if D is not None:
            D = D.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if delta_bias is not None:
            delta_bias = delta_bias.contiguous()
        out = apply_fn(u, delta, A, B, C, D, delta_bias, delta_softplus)
        if z is not None:
            out = out * F.silu(z)
        return out

    return selective_scan_fn


# ---------------------------------------------------------------------------
# 后端 3：纯 PyTorch 分块实现（兜底）
# ---------------------------------------------------------------------------
def _selective_scan_easy(us, dts, As, Bs, Cs, Ds, delta_bias=None, delta_softplus=False,
                         return_last_state=False, chunksize=64):
    """纯 PyTorch 分块 selective scan（移植自 kernels/selective_scan/test_selective_scan_easy.py）。

    形状：us/dts (B, G*D, L)，As (G*D, N)，Bs/Cs (B, G, N, L)，Ds (G*D)。
    注意：该实现通过 autograd 记录分块中间量，显存占用随 L 线性增长，
    仅适合小尺寸输入与正确性验证，训练请优先使用本地 CUDA 扩展。
    """
    def _chunk(us_, dts_, As_, Bs_, Cs_, hprefix):
        ts = dts_.cumsum(dim=0)
        Ats = torch.einsum("gdn,lbgd->lbgdn", As_, ts).exp()
        duts = dts_ * us_
        dtBus = torch.einsum("lbgd,lbgn->lbgdn", duts, Bs_)
        hs_tmp = Ats * (dtBus / Ats).cumsum(dim=0)
        hs = hs_tmp + Ats * hprefix.unsqueeze(0)
        ys = torch.einsum("lbgn,lbgdn->lbgd", Cs_, hs)
        return ys, hs

    dtype = torch.float32
    inp_dtype = us.dtype
    has_D = Ds is not None

    dts = dts.to(dtype)
    if delta_bias is not None:
        dts = dts + delta_bias.view(1, -1, 1).to(dtype)
    if delta_softplus:
        dts = F.softplus(dts)

    if len(Bs.shape) == 3:
        Bs = Bs.unsqueeze(1)
    if len(Cs.shape) == 3:
        Cs = Cs.unsqueeze(1)

    B, G, N, L = Bs.shape
    us = us.view(B, G, -1, L).permute(3, 0, 1, 2).to(dtype)
    dts = dts.view(B, G, -1, L).permute(3, 0, 1, 2).to(dtype)
    As = As.view(G, -1, N).to(dtype)
    Bs = Bs.permute(3, 0, 1, 2).to(dtype)
    Cs = Cs.permute(3, 0, 1, 2).to(dtype)
    Ds = Ds.view(G, -1).to(dtype) if has_D else None
    D = As.shape[1]

    oys = []
    hprefix = us.new_zeros((B, G, D, N), dtype=dtype)
    for i in range(0, L, chunksize):
        ys, hs = _chunk(us[i:i + chunksize], dts[i:i + chunksize], As,
                        Bs[i:i + chunksize], Cs[i:i + chunksize], hprefix)
        oys.append(ys)
        hprefix = hs[-1]

    oys = torch.cat(oys, dim=0)
    if has_D:
        oys = oys + Ds * us
    oys = oys.permute(1, 2, 3, 0).view(B, -1, L)
    oys = oys.to(inp_dtype)
    last_state = hprefix.view(B, G * D, N).float()
    return (oys, last_state) if return_last_state else oys


def _build_torch_fn(chunksize=64):
    def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                          delta_softplus=False, return_last_state=False):
        out = _selective_scan_easy(u, delta, A, B, C, D, delta_bias, delta_softplus,
                                   return_last_state, chunksize)
        if z is not None:
            if isinstance(out, tuple):
                out = (out[0] * F.silu(z), out[1])
            else:
                out = out * F.silu(z)
        return out

    return selective_scan_fn


def _torch_selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                              delta_softplus=False, return_last_state=False):
    """逐时间步参考实现，仅用于小尺寸数值对齐验证（L 较大时显存会爆）。"""
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)

    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    B = B.float()
    C = C.float()

    x = A.new_zeros((batch, dim, dstate))
    ys = []
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum("bdl,dn,bdl->bdln", delta, B, u)
    else:
        if B.dim() == 3:
            deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
        else:
            B = B.repeat_interleave(dim // B.shape[1], dim=1)
            deltaB_u = torch.einsum("bdl,bdnl,bdl->bdln", delta, B, u)
    if is_variable_C and C.dim() == 4:
        C = C.repeat_interleave(dim // C.shape[1], dim=1)

    last_state = None
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum("bdn,dn->bd", x, C)
        else:
            if C.dim() == 3:
                y = torch.einsum("bdn,bn->bd", x, C[:, :, i])
            else:
                y = torch.einsum("bdn,bdn->bd", x, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = x
        ys.append(y)

    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * D.unsqueeze(-1)
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return (out, last_state) if return_last_state else out


# ---------------------------------------------------------------------------
# 选择后端
# ---------------------------------------------------------------------------
selective_scan_fn, selective_scan_ref, BACKEND = _load_mamba_ssm()

if selective_scan_fn is None:
    _ext_name, _ext = _import_local_extension()
    if _ext is not None:
        selective_scan_fn = _build_cuda_fn(_ext_name, _ext)
        selective_scan_ref = _torch_selective_scan_ref
        BACKEND = _ext_name
    else:
        selective_scan_fn = _build_torch_fn()
        selective_scan_ref = _torch_selective_scan_ref
        BACKEND = "torch_fallback"
        warnings.warn(
            "未找到 mamba_ssm 或本地 selective_scan CUDA 扩展，已回退到纯 PyTorch 实现；"
            "该实现显存/速度代价较高。请在 kernels/selective_scan 下执行 "
            "`python setup.py build_ext --inplace` 以获得 CUDA 加速。",
            RuntimeWarning,
        )
