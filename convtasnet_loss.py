import torch
from itertools import permutations


def SI_SNR(_s, s, zero_mean=True):
    '''
         Calculate the SNR indicator between the two audios.
         The larger the value, the better the separation.
         input:
               _s: Generated audio
               s:  Ground Truth audio
         output:
               SNR value
    '''
    if zero_mean:
        _s = _s - torch.mean(_s)
        s = s - torch.mean(s)
    s_target = sum(torch.mul(_s, s))*s/torch.pow(torch.norm(s, p=2), 2)
    e_noise = _s - s_target
    return 20*torch.log10(torch.norm(s_target, p=2)/torch.norm(e_noise, p=2))


def permute_SI_SNR(_s_lists, s_lists):
    '''
        Calculate all possible SNRs according to
        the permutation combination and
        then find the maximum value.
        input:
               _s_lists: Generated audio list
               s_lists: Ground truth audio list
        output:
               max of SI-SNR
    '''
    length = len(_s_lists)
    results = []
    for p in permutations(range(length)):
        s_list = [s_lists[n] for n in p]
        result = sum([SI_SNR(_s, s) for _s, s in zip(_s_lists, s_list)])/length
        results.append(result)
    return max(results)


def sisnr(x, s, eps=1e-8):
    """
    calculate training loss
    input:
          x: separated signal, N x S tensor
          s: reference signal, N x S tensor
    Return:
          sisnr: N tensor
    """

    def l2norm(mat, keepdim=False):
        return torch.norm(mat, dim=-1, keepdim=keepdim)

    if x.shape != s.shape:
        raise RuntimeError(
            "Dimention mismatch when calculate si-snr, {} vs {}".format(
                x.shape, s.shape))
    x_zm = x - torch.mean(x, dim=-1, keepdim=True)
    s_zm = s - torch.mean(s, dim=-1, keepdim=True)
    t = torch.sum(
        x_zm * s_zm, dim=-1,
        keepdim=True) * s_zm / (l2norm(s_zm, keepdim=True)**2 + eps)
    return 20 * torch.log10(eps + l2norm(t) / (l2norm(x_zm - t) + eps))


# Multi-resolution STFT config from Défossez et al., "Real Time Speech
# Enhancement in the Waveform Domain" (the loss TinyDenoiser / Rusci uses),
# scaled from 16 kHz to this project's 8 kHz by halving hops/windows so the
# time-durations of the original (FFT 512/1024/2048, hop 50/120/240, win
# 240/600/1200) are preserved. The fine 3 ms hop is what tightly constrains
# the waveform/phase — a single coarse STFT does not, and under-enhances.
_MRSTFT_CFG = [
    # (n_fft, hop, win_len)
    (256,  25, 120),
    (512,  60, 300),
    (1024, 120, 600),
]


def _stft_mag(x, n_fft, hop, win_len, eps=1e-7):
    """Magnitude STFT of a (B, T) batch -> (B, F, L), floored at eps."""
    win = torch.hann_window(win_len, device=x.device, dtype=x.dtype)
    S = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=win_len,
                   window=win, center=True, return_complex=True)
    return S.abs().clamp_min(eps)


def _stft_loss_single(recon, clean, n_fft, hop, win_len, eps=1e-7):
    """One resolution: spectral-convergence + log-magnitude L1 (Défossez)."""
    mr = _stft_mag(recon, n_fft, hop, win_len, eps)
    mc = _stft_mag(clean, n_fft, hop, win_len, eps)
    sc = torch.norm(mc - mr, p='fro', dim=(-2, -1)) / (
        torch.norm(mc, p='fro', dim=(-2, -1)) + eps)
    sc = sc.mean()
    logmag = (torch.log(mr) - torch.log(mc)).abs().mean()
    return sc + logmag


def mr_stft_loss(recon, clean, cfg=_MRSTFT_CFG):
    """Multi-resolution STFT loss = sum over resolutions (equal weight)."""
    return sum(_stft_loss_single(recon, clean, *c) for c in cfg)


# Fixed normalization constants: the median magnitude of each term at the
# noisy-vs-clean operating point, measured over 40 VoiceBank val clips.
# L1 (waveform) ~0.036, multi-res STFT (magnitude) ~2.39 — the STFT term is
# ~66x larger. Dividing each part by its OWN fixed constant puts both near
# unit scale so they contribute comparably, while still letting each term
# fall below 1 as the model improves (so the loss stays informative). This
# is deliberately NOT per-batch x/x.detach() normalization, which would pin
# each part to a constant 1 and remove all signal from the loss value.
_L1_SCALE = 0.036
_STFT_SCALE = 2.39


def l1_stft_loss(recon, clean, w_l1=0.5, w_stft=0.5):
    """L1 waveform + multi-resolution STFT, balanced by FIXED per-term
    scales so the two parts contribute comparably. ``w_l1 + w_stft`` sums to
    1 (default 0.5 / 0.5).

    Without balancing, the raw STFT term is ~66x larger than L1 and
    dominates the gradient; since magnitude STFT is phase-blind, the
    optimiser then settles on a magnitude-matched but phase-garbage
    (anti-correlated -> negative SI-SNR) waveform, and the phase-fixing L1
    term can't prevent it. Normalizing each part by its measured typical
    magnitude restores L1's authority over the waveform while STFT shapes
    the spectrum. Returns a scalar (~1 at the operating point) to MINIMISE."""
    l1 = (recon - clean).abs().mean()
    st = mr_stft_loss(recon, clean)
    return w_l1 * (l1 / _L1_SCALE) + w_stft * (st / _STFT_SCALE)


def si_snr_loss(ests, egs):
    # spks x n x S
    refs = egs["ref"]
    num_spks = len(refs)

    def sisnr_loss(permute):
        # for one permute
        return sum(
            [sisnr(ests[s], refs[t])
             for s, t in enumerate(permute)]) / len(permute)
        # average the value

    # P x N
    N = egs["mix"].size(0)
    sisnr_mat = torch.stack(
        [sisnr_loss(p) for p in permutations(range(num_spks))])
    max_perutt, _ = torch.max(sisnr_mat, dim=0)
    # si-snr
    return -torch.sum(max_perutt) / N
