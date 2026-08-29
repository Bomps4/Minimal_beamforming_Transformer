"""End-to-end evaluation simulator for the Mudv4-Transformer pipeline.

This module exposes a single class — :class:`Mudv4DeploymentSim` — that
mirrors the numeric behaviour of the deployed model on the GAP9:

* CNN mask estimator runs from the exported ONNX graph through NNTool with
  scaled-int (NE16) quantization on the conv nodes and float16 elsewhere.
* Transformer correction runs as a pure-PyTorch ``nn.Module`` cast to
  float16 (every parameter *and* every floating-point buffer).
* STFT, MVDR, beamforming and iSTFT stay in PyTorch float32.

The class supports three workflows:

1. ``sim(x)`` / ``sim.evaluate(loader, max_workers=1)`` — sample-by-sample
   inference in the main process (PyTorch handles its own threading).
2. ``sim.evaluate(loader, max_workers=N>1)`` — STFT + MVDR + transformer +
   iSTFT stay in main; only the slow NNTool CNN call is fanned out to
   loky worker processes (one CNN runtime is built per worker on first
   use, then re-used).
3. ``sim.collect_stats(loader, out_pkl)`` — runs the un-quantized CNN
   graph on calibration audio, gathers activation statistics with
   NNTool's ``collect_statistics`` and pickles them so they can be passed
   to ``cnn_stats_pkl`` for the next quantization run.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dataclasses import dataclass
from typing import Dict, Any, Optional

from joblib import Parallel, delayed
from tqdm import tqdm

import torch
import pickle
import numpy as np
import h5py
import librosa
import random
import soundfile as sf
import nntool
from nntool.api import NNGraph
from nntool.api.types import ConvFusionNode, Conv2DNode,MatMulOpNode,ExpressionFusionNode
from nntool.api.utils import quantization_options
from torch.utils.data import Dataset, DataLoader
from pprint import pprint

# ---------------------------------------------------------------------------
# Dataset (kept here so the script stays self-contained)
# ---------------------------------------------------------------------------

def norm_mc_noise(x, noise, verbose, rng=None):
    if rng is None:
        rng = np.random
    ret = np.zeros_like(x)
    all_noise = np.zeros_like(x)
    valori_snr = [2.5, 7.5, 12.5, 17.5]
    snr = rng.choice(valori_snr)
    pow_noise = np.mean((noise - np.mean(noise)) ** 2.)
    noise /= np.sqrt(pow_noise) + 1e-12
    for i in range(x.shape[0]):
        sig = x[i]
        sig -= np.mean(sig)
        pow_sig = np.mean(sig ** 2.)
        factor = np.sqrt(pow_sig / (10 ** (snr / 10.)))
        ret[i] = x[i] + noise * factor
        all_noise[i] = noise * factor
    if verbose:
        return ret, all_noise
    return ret


class MudNoise(Dataset):
    def __init__(self, path, noisedir, task='tr', seed=42, max_len=32000,
                 verbose=False, n_ch=6, sr=8000):
        super().__init__()
        random.seed(seed)
        np.random.seed(seed)
        self.seed = seed
        # One RNG for the whole dataset, seeded once. With shuffle=False
        # and num_workers=0 the iteration order is fixed, so draws stay
        # deterministic across runs without paying the per-item
        # RandomState construction cost.
        self.rng = np.random.RandomState(seed)
        self.sr = sr
        self.task = task
        self.max_len = max_len
        data = h5py.File(path, 'r')

        if task == 'tr':
            self.data = [data['{}{}'.format(task, j)] for j in range(10)]
            self.len = 20000
        if task == 'val':
            self.data = [data['{}{}'.format(task, j)] for j in range(5)]
            self.len = 1000
        if task == 'test':
            self.data = [data['{}{}'.format(task, j)] for j in range(1)]
            self.len = 800
        if task == 'rt_test':
            self.data = [data['{}{}'.format(task, j)] for j in range(1)]
            self.len = 209

        noises = []
        wav_files = [f for f in os.listdir(noisedir) if 'wav' in f]
        for name in wav_files:
            s, _ = librosa.load(noisedir + '/' + name, sr=self.sr)
            noises.append(s / np.max(np.abs(s)))

        self.noises = noises
        self.verbose = verbose
        self.n_ch = n_ch

    def __getitem__(self, index):
        if self.task == 'tr':     divider = 2000
        if self.task == 'val':    divider = 1000
        if self.task == 'test':   divider = 800
        if self.task == 'rt_test': divider = 209

        rng = self.rng

        subset = index // divider
        ii = index % divider
        s = self.data[subset]["{}".format(ii)][:self.n_ch, :self.max_len]
        while np.mean(np.abs(s[0])) == 0:
            index = rng.choice(self.len)
            subset = index // divider
            ii = index % divider
            s = self.data[subset][ii][:self.n_ch, :self.max_len]

        # Pad short clips to ≥ 8000 samples (= 65 STFT frames at hop=125)
        # so the CNN, which is exported and quantized for a fixed
        # n_frames=65, never sees fewer frames than expected.
        _MIN_LEN = 8000
        if s.shape[1] < _MIN_LEN:
            s = np.concatenate(
                [s, np.zeros((s.shape[0], _MIN_LEN - s.shape[1]), dtype=s.dtype)],
                axis=1,
            )

        s /= np.max(np.abs(s)) + 1e-15
        idx_noise = rng.choice(range(len(self.noises)))
        offset = rng.randint(10, len(self.noises[idx_noise]) - s.shape[1] - 1)
        mix = norm_mc_noise(s, self.noises[idx_noise][offset:offset + s.shape[1]],
                             self.verbose, rng=rng)
        if self.verbose:
            mix, n = mix
        mix_tensor = torch.from_numpy(mix.astype('float32'))
        s1_tensor = torch.from_numpy(s.astype('float32'))
        if self.verbose:
            return mix_tensor, s1_tensor, n
        return mix_tensor, s1_tensor

    def __len__(self):
        return self.len


# ---------------------------------------------------------------------------
# CNN runtime (NNTool) — picklable config + per-process lazy build
# ---------------------------------------------------------------------------

@dataclass
class SeqCnnCfg:
    cnn_onnx_path: str
    cnn_stats_pkl: Optional[str] = None
    quantize: bool = True
    dequantize: bool = True
    # The CNN ONNX is exported with a fixed time-axis length (default 65
    # frames = 1 s @ hop=125) and NNTool quantises against that exact
    # shape. Variable-length inputs are handled by chunking along L in
    # _cnn_chunked_inference; carry the value through cfg so worker
    # processes see it too.
    cnn_n_frames: int = 65


_SEQ_CNN_RUNTIME: "Dict[str, Any] | None" = None
_SEQ_CNN_KEY: "tuple | None" = None


def _build_cnn_runtime(cfg: SeqCnnCfg) -> Dict[str, Any]:
    """Load + (optionally) quantize the CNN ONNX with NNTool."""
    

    G = NNGraph.load_graph(cfg.cnn_onnx_path)
    

    G["input_1"].fixed_order = True
    G["output_1"].fixed_order = True
    G["output_2"].fixed_order = True
    G.adjust_order()
    G.fusions("scaled_match_group")
    G.fusions("expression_matcher")

    # print(help(quantization_options))

    graph_opts = quantization_options(scheme="scaled", use_ne16_im2col=True,hwc=True)

    # conv_nodes = G.nodes(ConvFusionNode) + G.nodes(Conv2DNode)
    # node_opts = {n._name: quantization_options(scheme="scaled",
    #                                             use_ne16_im2col=True)
    #              for n in conv_nodes}

    stats = None
    if cfg.cnn_stats_pkl is not None:
        with open(cfg.cnn_stats_pkl, "rb") as f:
            stats = pickle.load(f)

    # for n in G.nodes(ExpressionFusionNode):
    #     print(n._name)

    # print(help(quantization_options))
    # input()

    int16 = quantization_options(scheme="scaled", sq_bits=16,force_output_size=16,bits=32,
                                     hwc=False, use_ne16_im2col=False)

    # io_float16 = quantization_options(scheme="FLOAT", float_type="float16",
    #                                  hwc=True, use_ne16_im2col=False)

    G.quantize(stats, graph_options=graph_opts,
               node_options = 
               {
                    # **{node._name:quantization_options(**{"scheme": "scaled"}) for node in G.nodes(ExpressionFusionNode)},
                # 'expr_3':quantization_options(scheme="pow2", use_ne16_im2col=False,hwc=True,force_same_in_q=True),
                
                'input_1':quantization_options(**{"scheme": "FLOAT", "float_type": "float32", "hwc":False, "use_ne16_im2col":False}),
                'output_1':quantization_options(**{"scheme": "FLOAT", "float_type": "float32", "hwc":False, "use_ne16_im2col":False}),
                'output_2':quantization_options(**{"scheme": "FLOAT", "float_type": "float32", "hwc":False, "use_ne16_im2col":False}),
                # **{n._name:int16 for n in G.nodes() if ('ReduceMean'in n._name  and 'fusion'  in n._name)},
                })

    # print(G.qshow())
    # input()

    
    return dict(
        cnn=G,
        out_id_speech=G["output_1"]._step_idx,
        out_id_noise=G["output_2"]._step_idx,
    )


def _get_seq_cnn_runtime(cfg: SeqCnnCfg) -> Dict[str, Any]:
    """Per-process cache: build the runtime once, reuse for every call."""
    global _SEQ_CNN_RUNTIME, _SEQ_CNN_KEY
    key = (cfg.cnn_onnx_path, cfg.cnn_stats_pkl)
    if _SEQ_CNN_RUNTIME is not None and _SEQ_CNN_KEY == key:
        return _SEQ_CNN_RUNTIME
    _SEQ_CNN_RUNTIME = _build_cnn_runtime(cfg)
    _SEQ_CNN_KEY = key
    return _SEQ_CNN_RUNTIME


def _unwrap_nntool_output(o):
    """NNTool's execute returns each step's output as a list (one entry per
    tensor produced by that node). Unwrap the single-element list and strip
    the leading batch dim that NNTool preserves from the exported graph,
    so the caller sees the per-sample tensor shape it expects."""
    if isinstance(o, (list, tuple)):
        o = o[0]
    o = np.asarray(o)
    if o.ndim >= 1 and o.shape[0] == 1:
        o = o[0]
    return o


def _cnn_chunked_inference(x_stft_np, rt, cnn_n_frames=65,
                            quantize=True, dequantize=True):
    """Run the fixed-shape CNN on a (2, F, L) input of arbitrary L.

    The NNTool-quantized graph executes one ``cnn_n_frames``-frame chunk
    per call. Strategy: zero-pad the time axis at the END to the next
    multiple of cnn_n_frames so every chunk is full-size, execute the
    graph one chunk at a time, concatenate the per-chunk masks, then
    trim the result back to the original L — this strips the zero
    padding off the last chunk's mask. Because the CNN is causal in
    time, the zero frames added after the real signal cannot leak into
    earlier mask values, so the trim recovers exactly the masks an
    un-padded run would have produced.

    The returned masks have the SAME length as the input ``x_stft_np``
    (the un-padded L), so the caller can pair them with the un-padded
    STFT / all_mics_stft directly — the Transformer and MVDR never see
    the zero-padded tail.
    """
    _, F_dim, L = x_stft_np.shape
    nF = cnn_n_frames

    def _execute(chunk):
        chunk = chunk.transpose([1, 2, 0])
        outs = rt["cnn"].execute(chunk, quantize=quantize, dequantize=dequantize)
        return (_unwrap_nntool_output(outs[rt["out_id_speech"]]),
                _unwrap_nntool_output(outs[rt["out_id_noise"]]))

    pad = (-L) % nF                          # 0 when L is already a multiple of nF
    if pad > 0:
        x_stft_np = np.concatenate(
            [x_stft_np,
             np.zeros((x_stft_np.shape[0], F_dim, pad), dtype=x_stft_np.dtype)],
            axis=-1)
    L_padded = x_stft_np.shape[-1]
    n_chunks = L_padded // nF

    speech_chunks = []
    noise_chunks  = []
    for c in range(n_chunks):
        s_idx = c * nF
        e_idx = s_idx + nF
        ms, mn = _execute(x_stft_np[:, :, s_idx:e_idx])
        speech_chunks.append(ms)
        noise_chunks.append(mn)
    mask_speech = np.concatenate(speech_chunks, axis=-1)[..., :L]
    mask_noise  = np.concatenate(noise_chunks,  axis=-1)[..., :L]
    return mask_speech, mask_noise


def _seq_cnn_predict_np(x_stft_np: "np.ndarray", cfg: SeqCnnCfg):
    """Worker-side: run the CNN on a single (2, F, L) sample.
    Variable L is handled via _cnn_chunked_inference."""
    rt = _get_seq_cnn_runtime(cfg)
    return _cnn_chunked_inference(
        x_stft_np, rt, cnn_n_frames=cfg.cnn_n_frames,
        quantize=cfg.quantize, dequantize=cfg.dequantize)


# ---------------------------------------------------------------------------
# Transformer-only loader (filters tf.* keys out of a Mudv4 checkpoint)
# ---------------------------------------------------------------------------

def _cast_module_(module, dtype):
    """In-place cast of *every* floating-point parameter and buffer."""
    for p in module.parameters():
        p.data = p.data.to(dtype)
    for _, b in module.named_buffers():
        if b.is_floating_point():
            b.data = b.data.to(dtype)
    return module


def load_transformer_only(ckpt_path, stft_nfft=512, transformer_n_ch=6,
                          window_size=2, dropout=0.0):
    """Build a Transformer and load *only* its weights from a checkpoint.

    Accepts either a full Mudv4 state_dict (keys prefixed with ``tf.``) or
    a transformer-only state_dict; CNN-side keys are dropped silently.
    """
    from Mudv4_transformer import Transformer

    n_fft_bins = stft_nfft // 2 + 1
    d_model = 2 * transformer_n_ch * window_size
    tf = Transformer(freq_bins=n_fft_bins, d_model=d_model,
                     dropout=dropout, n_ch=transformer_n_ch)

    sd = torch.load(ckpt_path, map_location="cpu")['model']
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k[len("_orig_mod."):]: v for k, v in sd.items()}

    if any(k.startswith("tf.") for k in sd):
        tf_sd = {k[len("tf."):]: v for k, v in sd.items() if k.startswith("tf.")}
    else:
        tf_sd = sd

    missing, unexpected = tf.load_state_dict(tf_sd, strict=False)
    if missing:
        print(f"[load_transformer_only] missing keys: {missing}")
    if unexpected:
        non_cnn = [k for k in unexpected
                   if not (k.startswith("conv.") or k.startswith("BN.")
                           or k.startswith("enc_LN.")
                           or k.startswith("reshape_speech."))]
        if non_cnn:
            print(f"[load_transformer_only] unexpected keys: {non_cnn}")
    tf.eval()
    return tf


# ---------------------------------------------------------------------------
# Metric helpers (re-using train_test.py's batch_* + sSDR)
# ---------------------------------------------------------------------------

def _zero_acc():
    return dict(sdr=0., sdr_n=0,
                stoi=0., stoi_n=0, estoi=0., estoi_n=0,
                pesq_nb=0., pesq_nb_n=0, pesq_wb=0., pesq_wb_n=0,
                haspi=0., haspi_n=0, sisnr=0., sisnr_n=0)


def _add_metrics(acc, recon, clean, sr=8000, use_haspi=False):
    """recon, clean: torch (B, T) on cpu."""
    from train_test import _compute_all_metrics, sSDR
    n = recon.shape[0]
    acc["sdr"]   += sSDR(recon, clean).item() * n
    acc["sdr_n"] += n
    (ss, sc), (es, ec), (ps, pc), (ws, wc), (hs, hc), (rs, rc) = \
        _compute_all_metrics(recon, clean, sr=sr, use_haspi=use_haspi)
    acc["stoi"]    += ss; acc["stoi_n"]    += sc
    acc["estoi"]   += es; acc["estoi_n"]   += ec
    acc["pesq_nb"] += ps; acc["pesq_nb_n"] += pc
    acc["pesq_wb"] += ws; acc["pesq_wb_n"] += wc
    acc["haspi"]   += hs; acc["haspi_n"]   += hc
    acc["sisnr"]   += rs; acc["sisnr_n"]   += rc


def _finalise(acc):
    def d(s, n): return s / n if n else 0.0
    return dict(
        sdr     = d(acc["sdr"],     acc["sdr_n"]),
        stoi    = d(acc["stoi"],    acc["stoi_n"]),
        estoi   = d(acc["estoi"],   acc["estoi_n"]),
        pesq_nb = d(acc["pesq_nb"], acc["pesq_nb_n"]),
        pesq_wb = d(acc["pesq_wb"], acc["pesq_wb_n"]),
        haspi   = d(acc["haspi"],   acc["haspi_n"]),
        sisnr   = d(acc["sisnr"],   acc["sisnr_n"]),
    )


def _print_results(label, m):
    print(("  {:<10s} | SDR {:.4f} | STOI {:.2f}% | ESTOI {:.2f}% | "
           "PESQ-NB {:.3f} | PESQ-WB {:.3f} | HASPI {:.2f}% | SI-SNR {:.4f}"
           ).format(label, m["sdr"], m["stoi"], m["estoi"],
                    m["pesq_nb"], m["pesq_wb"], m["haspi"], m["sisnr"]))


def _to_1d_float32(audio):
    """Tensor/ndarray of arbitrary shape → 1-D float32 (B=1 squeezed out)."""
    if torch.is_tensor(audio):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).squeeze()


def _save_triplet(out_dir, idx, noisy, enh, clean, sr):
    """Write noisy / enhanced / clean WAVs for one sample.

    Peak-normalises only if any signal exceeds ±1.0 (avoids WAV clipping
    without altering already-bounded audio). Filenames carry the sample
    index so a directory listing keeps everything paired.
    """
    os.makedirs(out_dir, exist_ok=True)
    

    sigs = {"noisy": _to_1d_float32(noisy),
            "enhanced": _to_1d_float32(enh),
            "clean": _to_1d_float32(clean)}
    peak = max((float(np.max(np.abs(s))) if s.size else 0.0) for s in sigs.values())
    scale = 1.0 / peak if peak > 1.0 else 1.0
    for tag, sig in sigs.items():
        sf.write(os.path.join(out_dir, "sample_{:04d}_{}.wav".format(idx, tag)),
                 (sig * scale).astype(np.float32), sr)


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------

class Mudv4DeploymentSim:
    """Single-class simulator for the deployed Mudv4 pipeline.

    Forward is split into ``stft`` -> ``cnn_inference`` -> ``post`` so the
    NNTool stage can be parallelised across processes by ``evaluate``;
    ``__call__`` chains them for single-process use.

    See :meth:`evaluate` and :meth:`collect_stats` for the high-level
    workflows.
    """

    def __init__(self, transformer_ckpt, cnn_onnx_path, cnn_stats_pkl=None,
                 stft_nfft=512, stft_hop=125, transformer_n_ch=6,
                 window_size=2, cnn_n_frames=65,
                 quantize_cnn=True, dequantize_cnn=True, load_cnn=True,
                 cnn_delay_hops=0, transformer_only=False,
                 zero_tf=False, tf_dtype="fp16", stft_center=True):
        import torch.nn.functional as F
        from Mudv4_transformer import (complex_psd, condition_covariance,
                                        trace, my_istft)

        self._F = F
        self._complex_psd = complex_psd
        self._condition_covariance = condition_covariance
        self._trace = trace
        self._my_istft = my_istft

        self.FFT = stft_nfft
        self.HOP = stft_hop
        self.M = 6
        self.transformer_n_ch = transformer_n_ch
        self.window_size = window_size
        # CNN latency in *STFT hops*. The Transformer runs in real-time
        # (one window per output frame) while the CNN's mask is held
        # stale for `cnn_delay_hops` consecutive frames at a time — i.e.
        # the mask computed at frame t is reused for frames t .. t+N-1,
        # then refreshed at frame t+N. 0 disables the delay simulation.
        self.cnn_delay_hops = int(cnn_delay_hops)
        # Transformer-only mode: the CNN / MVDR contribution is zeroed
        # (h_re = h_im = 0) so the beamforming weights come purely from
        # the Transformer correction. The CNN is never loaded or run.
        self.transformer_only = bool(transformer_only)
        # Ablation: zero the Transformer correction (a_w = h_re,
        # b_w = -h_im) — the Transformer is never run.
        self.zero_tf = bool(zero_tf)
        # center=True (default): standard symmetric STFT, frame i centered
        # at sample i*hop (n_fft/2 future lookahead). center=False: causal
        # STFT, frame i = input[i*hop : i*hop+n_fft] (no future samples).
        # Both the analysis STFT and the iSTFT crop must agree on this, and
        # the calibration STFT too — they're all routed through this flag.
        self.stft_center = bool(stft_center)
        # Dtype the Transformer runs in. fp32 keeps it in full precision
        # (paired with --no_quantize this runs the whole pipeline in
        # float32); fp16 / bf16 emulate the reduced-precision deployment.
        _tf_dtype_map = {"fp32": torch.float32,
                         "fp16": torch.float16,
                         "bf16": torch.bfloat16}
        if tf_dtype not in _tf_dtype_map:
            raise ValueError(
                f"tf_dtype must be one of {tuple(_tf_dtype_map)}, got {tf_dtype!r}")
        self.tf_torch_dtype = _tf_dtype_map[tf_dtype]
        # Numerical floor for the (a_w, b_w) L2 normalization.
        self.eps = 1e-8

        # Transformer weights in reduced precision (tf_dtype), frozen.
        # The checkpoint stores fp32 weights — every parameter and every
        # floating-point buffer is explicitly downcast so the ops inside
        # the transformer actually run in the chosen dtype (matching
        # deployment). Skipped entirely in zero_tf mode: post() never
        # touches self.tf_fp16 there, so no checkpoint is required.
        if self.zero_tf:
            self.tf_fp16 = None
        else:
            tf = load_transformer_only(
                transformer_ckpt,
                stft_nfft=stft_nfft,
                transformer_n_ch=transformer_n_ch,
                window_size=window_size,
            )
            self.tf_fp16 = _cast_module_(tf, self.tf_torch_dtype)
            for p in self.tf_fp16.parameters():
                p.requires_grad_(False)

            bad = [n for n, p in self.tf_fp16.named_parameters()
                   if p.dtype != self.tf_torch_dtype]
            bad += [n for n, b in self.tf_fp16.named_buffers()
                    if b.is_floating_point() and b.dtype != self.tf_torch_dtype]
            self.tf_fp16.cuda()
            if bad:
                raise RuntimeError(
                    f"Transformer cast to {tf_dtype} left these tensors "
                    f"in fp32: {bad}")

        # CNN config (used by main-process and worker-process runtimes).
        self.cnn_cfg = SeqCnnCfg(
            cnn_onnx_path=cnn_onnx_path,
            cnn_stats_pkl=cnn_stats_pkl,
            quantize=quantize_cnn,
            dequantize=dequantize_cnn,
            cnn_n_frames=cnn_n_frames,
        )

        self._cnn_rt = None
        if load_cnn and cnn_onnx_path is not None and not self.transformer_only:
            self._cnn_rt = _get_seq_cnn_runtime(self.cnn_cfg)

        self.win = torch.hann_window(self.FFT)

    # ----- Stage 1: STFT (PyTorch, float32) ------------------------------
    @torch.no_grad()
    def stft(self, x):
        """(B, M, T) float tensor -> (all_mics_stft, x_stft_np)."""
        x = x.float().cpu()
        B, M = x.shape[0], x.shape[1]
        all_mics = x.view(B * M, -1)
        all_mics_stft = torch.stft(all_mics, self.FFT, self.HOP,
                                    window=self.win, center=self.stft_center,
                                    return_complex=False)
        all_mics_stft = all_mics_stft.view(B, M, all_mics_stft.shape[1],
                                            all_mics_stft.shape[2], 2)
        x_stft = all_mics_stft[:, 0].permute(0, 3, 1, 2).contiguous().numpy()
        return all_mics_stft, x_stft

    # ----- Stage 2: CNN mask estimator (NNTool, quant + dequant) ----------
    def cnn_inference(self, x_stft_np):
        """(B, 2, F, L) numpy -> (mask_speech, mask_noise) torch tensors.

        Variable L is handled inside _cnn_chunked_inference: short
        inputs are zero-padded to cnn_n_frames, longer ones split into
        non-overlapping cnn_n_frames-frame chunks and stitched back."""
        if self._cnn_rt is None:
            self._cnn_rt = _get_seq_cnn_runtime(self.cnn_cfg)
        speech_masks = []
        noise_masks = []

        
        for b in range(x_stft_np.shape[0]):

            ms, mn = _cnn_chunked_inference(
                x_stft_np[b], self._cnn_rt,
                cnn_n_frames=self.cnn_cfg.cnn_n_frames,
                quantize=self.cnn_cfg.quantize,
                dequantize=self.cnn_cfg.dequantize)
            speech_masks.append(torch.from_numpy(ms).float())
            noise_masks.append(torch.from_numpy(mn).float())

            
        

        return torch.stack(speech_masks, dim=0), torch.stack(noise_masks, dim=0)

    # ----- Stage 3: MVDR + Transformer (fp16) + beamform + iSTFT --------
    @torch.no_grad()
    def _mvdr_solve(self, psd_speech, psd_noise):
        """Standard MVDR solve shared by the global and per-block paths.

        Takes batched PSDs of shape ``(B', F, 2, M, M)`` and returns the
        trace-normalised reference-mic complex filter ``(h_re, h_im)``,
        each of shape ``(B', F, M)``.
        """
        condition_covariance = self._condition_covariance
        trace = self._trace
        M = psd_speech.shape[-1]

        psd_noise_cond = condition_covariance(psd_noise, 1e-6)
        psd_noise_norm = psd_noise_cond / trace(
            psd_noise_cond, dim1=-1, dim2=-2, keepdim=True
        )[:, :, 0].unsqueeze(2)

        re_a = psd_speech[:, :, 0]
        im_a = psd_speech[:, :, 1]
        re_b = psd_noise_norm[:, :, 0]
        im_b = psd_noise_norm[:, :, 1]

        a = torch.cat([torch.cat([re_a, -im_a], -1),
                       torch.cat([im_a,  re_a], -1)], -2).float()
        b = torch.cat([torch.cat([re_b, -im_b], -1),
                       torch.cat([im_b,  re_b], -1)], -2).float()
        eps = 1e-6
        eye = torch.eye(a.size(-1)).expand_as(a)
        a_reg = (a + (eps * trace(a) * eye)) / (1 + eps)
        try:
            h = torch.linalg.solve(a_reg, b)
        except RuntimeError:
            h = torch.linalg.lstsq(a_reg, b).solution
        h_norm = h / trace(h, keepdim=True)
        return h_norm[..., :M, 0], h_norm[..., M:, 0]

    @torch.no_grad()
    def _mvdr_delayed(self, observation, mask_speech, mask_noise, N, L_total):
        """MVDR weights refreshed every N hops, no left-padding.

        ``N == -1`` is a special case: the MVDR weights are computed
        once from the first ``cnn_n_frames`` window and held for the
        whole signal (the CNN runs a single time, never refreshed).

        Otherwise, simulation of a CNN whose mask refreshes every N hops
        while always seeing a ``cnn_n_frames``-long (≈1 s) slice of the input.
        Unlike the padded variant, the first refresh-window is the
        natural ``[0, cnn_n_frames - 1]`` slice of the input (no zeros
        prepended). Subsequent windows are obtained by sliding with
        ``step = N``. With ``window k`` covering original frames
        ``[k*N, k*N + cnn_n_frames - 1]``, its MVDR weights drive the N
        consecutive output frames starting at the end of that window —
        i.e. original frames ``[k*N + cnn_n_frames - 1, k*N + cnn_n_frames
        - 1 + N - 1]`` — so the weight applied at any output frame is at
        most ``N - 1`` hops older than that frame.

        The first ``cnn_n_frames - 1`` frames of the clip have no full
        look-back and are dropped from the analysis; the caller must
        trim its STFT / observation by the same amount before combining
        the returned weights with the Transformer correction.

        Returns ``(h_re, h_im, skip)`` with ``h_re`` / ``h_im`` shaped
        ``(B, F, M, L_total - skip)`` and ``skip = cnn_n_frames - 1``.
        """

        from Mudv4_transformer import complex_psd_no_mask

        complex_psd = complex_psd_no_mask

        # print(mask_speech.shape)
        # print(mask_noise.shape)
        # print(observation.shape)
        # input()

        ob_noise = observation * mask_noise
        ob_speech = observation * mask_speech

        window_size = self.cnn_cfg.cnn_n_frames

        h_re = []
        h_im = []
        skip = 0

        # N == -1: compute the MVDR weights once from the first
        # cnn_n_frames window and reuse them for the whole signal (the
        # CNN runs a single time, no refresh). Broadcast that single
        # (B, F, M) weight across all L_total output frames.
        if N < 0:
            psd_noise  = complex_psd(observation[..., :window_size], ob_noise[..., :window_size],  mask_noise[..., :window_size], normalize=False)
            psd_speech = complex_psd(observation[..., :window_size], ob_speech[..., :window_size], mask_speech[..., :window_size], condition=True)
            h_re_blk, h_im_blk = self._mvdr_solve(psd_speech, psd_noise)
            L = observation.shape[-1]
            h_re = h_re_blk.unsqueeze(-1).expand(*h_re_blk.shape, L)
            h_im = h_im_blk.unsqueeze(-1).expand(*h_im_blk.shape, L)
            return h_re, h_im, 0

        # print(N)
        # print(window_size)
        # input()

        # print(observation.shape)
        final = 0


        for i in range(0,observation.shape[-1],N if N!=0 else window_size):


            if i + window_size > observation.shape[-1]:
                final = i
                break

            psd_noise  = complex_psd(observation[...,i:i+window_size], ob_noise[...,i:i+window_size],mask_noise[...,i:i+window_size], normalize=False)
            psd_speech = complex_psd(observation[...,i:i+window_size], ob_speech[...,i:i+window_size],mask_speech[...,i:i+window_size], condition=True)
            h_re_blk, h_im_blk = self._mvdr_solve(psd_speech, psd_noise)
            if i == 0 or N == 0:
                h_re+=[h_re_blk for _ in range(window_size+N)]
                h_im+=[h_im_blk for _ in range(window_size+N)]
            else:
                h_re+=[h_re_blk for _ in range(N)]
                h_im+=[h_im_blk for _ in range(N)]

        
        if (N==0):
            psd_noise  = complex_psd(observation[...,-window_size:], ob_noise[...,-window_size:],mask_noise[...,-window_size:], normalize=False)
            psd_speech = complex_psd(observation[...,-window_size:], ob_speech[...,-window_size:],mask_speech[...,-window_size:], condition=True)
            h_re_blk, h_im_blk = self._mvdr_solve(psd_speech, psd_noise)

        # Fill the tail only if the loop didn't already over-cover, then
        # trim defensively to L_total. Together this guarantees h_re /
        # h_im have exactly observation.shape[-1] entries: the loop's
        # over-fill (the iteration at i = i_break - N produces N weights
        # for output positions that go past L_total) is dropped by the
        # final slice, and clips where the loop stopped short get
        # extended with the last computed window's weights.
        n_tail = observation.shape[-1] - len(h_re)
        if n_tail > 0:
            h_re += [h_re_blk for _ in range(n_tail)]
            h_im += [h_im_blk for _ in range(n_tail)]

        h_re = torch.stack(h_re, dim=-1)[..., :observation.shape[-1]]
        h_im = torch.stack(h_im, dim=-1)[..., :observation.shape[-1]]

        skip = observation.shape[-1] - h_re.shape[-1]    # always 0 after the trim

        # print(h_re.shape)
        # print(h_im.shape)
        # print(skip)
        # input()
        # B = observation.shape[0]
        # F_dim = observation.shape[1]
        # M = observation.shape[3]
        

        # skip = window_size - 1
        # L_out = L_total - skip

        # obs_u = observation.unfold(dimension=-1, size=window_size, step=N)
        # ms_u  = mask_speech.unfold(dimension=-1, size=window_size, step=N)
        # mn_u  = mask_noise.unfold(dimension=-1, size=window_size, step=N)
        # # obs_u: (B, F, 2, M, n_refresh, window_size)
        # n_refresh = obs_u.shape[-2]

        # obs_b = obs_u.permute(0, 4, 1, 2, 3, 5).reshape(
        #     B * n_refresh, F_dim, 2, M, window_size)
        # ms_b  = ms_u.permute(0, 4, 1, 2, 3, 5).reshape(
        #     B * n_refresh, F_dim, 1, 1, window_size)
        # mn_b  = mn_u.permute(0, 4, 1, 2, 3, 5).reshape(
        #     B * n_refresh, F_dim, 1, 1, window_size)

        
        # h_re_blk, h_im_blk = self._mvdr_solve(psd_speech, psd_noise)
        # # (B*n_refresh, F, M) -> (B, F, M, n_refresh)
        # h_re_blk = h_re_blk.reshape(B, n_refresh, F_dim, M).permute(0, 2, 3, 1)
        # h_im_blk = h_im_blk.reshape(B, n_refresh, F_dim, M).permute(0, 2, 3, 1)
        # # Hold each refresh's weight for N consecutive frames, then trim
        # # to the number of valid output frames (L_total - skip). The
        # # repeat_interleave produces n_refresh * N >= L_out columns, so
        # # the trim only ever drops trailing excess from the last window.
        # h_re = h_re_blk.repeat_interleave(N, dim=-1)[..., :L_out]
        # h_im = h_im_blk.repeat_interleave(N, dim=-1)[..., :L_out]
        return h_re, h_im, skip

    @torch.no_grad()
    def post(self, all_mics_stft, mask_speech, mask_noise):
        F_ = self._F
        complex_psd = self._complex_psd
        my_istft = self._my_istft

        B = all_mics_stft.shape[0]
        M = all_mics_stft.shape[1]
        F_dim = all_mics_stft.shape[2]
        L_total = all_mics_stft.shape[3]
        n_tf = self.transformer_n_ch
        ws = self.window_size
        N = self.cnn_delay_hops

        observation = all_mics_stft.permute(0, 2, 4, 1, 3)  # (B, F, 2, M, L_total)

        # MVDR weights from the CNN mask. With cnn_delay_hops > 1 the
        # weights are refreshed every N hops from a 1 s (cnn_n_frames)
        # mask window without zero-padding; the first cnn_n_frames - 1
        # frames have no full look-back and are dropped from the
        # analysis here so the Transformer / beamform / iSTFT all
        # operate on the same trimmed time axis. With N <= 1, or when
        # the clip is too short for the delayed scheme to leave a
        # usable output (L_total <= cnn_n_frames would mean the iSTFT
        # gets <= 1 frame and produces zero samples), the MVDR weights
        # are computed once over the whole clip and broadcast across
        # time. Either way the downstream combination with the
        # Transformer correction is per frame, so h_re / h_im have
        # shape (B, F, M, L_total).
        # cnn_nF = self.cnn_cfg.cnn_n_frames
        # if N > 1 and L_total > cnn_nF:
        #     h_re, h_im, skip = self._mvdr_delayed(
        #         observation, mask_speech, mask_noise, N, L_total)
        #     if skip > 0:
        #         all_mics_stft = all_mics_stft[:, :, :, :-skip, :].contiguous()
        #         observation = all_mics_stft.permute(0, 2, 4, 1, 3)
        #         L_total = L_total - skip
        # else:
        #     psd_noise  = complex_psd(observation, mask_noise,  normalize=False)
        #     psd_speech = complex_psd(observation, mask_speech, condition=True)
        #     h_re_glob, h_im_glob = self._mvdr_solve(psd_speech, psd_noise)
        #     # (B, F, M) -> (B, F, M, L_total) by broadcasting over time.
        #     h_re = h_re_glob.unsqueeze(-1).expand(-1, -1, -1, L_total)
        #     h_im = h_im_glob.unsqueeze(-1).expand(-1, -1, -1, L_total)
        if self.transformer_only:
            # No CNN / MVDR base: the Transformer correction alone is
            # the beamforming weight (broadcasting takes care of the
            # scalar in a_w = h_re + real_tf below).
            h_re = 0.
            h_im = 0.
        else:
            h_re, h_im, skip = self._mvdr_delayed(
                    observation, mask_speech, mask_noise, N, L_total)
            if skip > 0:
                all_mics_stft = all_mics_stft[:, :, :, :-skip, :].contiguous()
                observation = all_mics_stft.permute(0, 2, 4, 1, 3)
                L_total = L_total - skip

        # print("h_re, h_im",h_re, h_im)
        # print(torch.mean(mask_noise))
        # print(torch.mean(mask_speech))
        # input()

        if self.zero_tf:
            # Ablation: no Transformer correction — the beamforming
            # weight is the (possibly delayed) MVDR base alone.
            # Broadcasting handles the scalars in a_w = h_re + real_tf.
            real_tf = 0.
            imag_tf = 0.
        else:
            # Causal sliding-window Transformer: pad ws-1 zero frames at
            # the START of time, then unfold(kernel=ws, step=1) so frame
            # t only sees frames (t-ws+1, ..., t). Mirrors Mudv4.forward.
            tf_mics = all_mics_stft[:, :n_tf].contiguous()       # (B, n_tf, F, L_total, 2)
            tf_mics = F_.pad(tf_mics, (0, 0, ws - 1, 0))         # (B, n_tf, F, L_total+ws-1, 2)
            tf_mics = tf_mics.unfold(dimension=3, size=ws, step=1)  # (B, n_tf, F, L_total, 2, ws)
            tf_mics = tf_mics.permute(0, 3, 4, 1, 5, 2)          # (B, L_total, 2, n_tf, ws, F)
            tf_in = tf_mics.reshape(B * L_total, 2 * n_tf * ws, F_dim)

            tf_out = self.tf_fp16(
                tf_in.to(self.tf_torch_dtype).cuda()).float().cpu()
            tf_out = tf_out.squeeze(-1).reshape(B, L_total, F_dim, n_tf, 2)
            tf_out = tf_out.permute(0, 2, 3, 4, 1)               # (B, F, n_tf, 2, L_total)
            real_tf = tf_out[:, :, :, 0, :]                       # (B, F, n_tf, L_total)
            imag_tf = tf_out[:, :, :, 1, :]

            if n_tf < self.M:
                factor = (self.M + n_tf - 1) // n_tf
                real_tf = real_tf.repeat(1, 1, factor, 1)[:, :, :self.M, :]
                imag_tf = imag_tf.repeat(1, 1, factor, 1)[:, :, :self.M, :]

        # MVDR base (possibly stale via cnn_delay_hops) + real-time
        # Transformer correction, then L2-normalise the combined complex
        # filter across the mic axis at every (B, F, t) — matches
        # Mudv4.forward, where this anchors the filter magnitude under
        # the scale-invariant SI-SDR loss. The normalization is skipped
        # when the Transformer is out of the loop:
        #   * transformer_only — MudTransformerOnly.forward applies the
        #     raw Transformer output as the beamforming weight.
        #   * zero_tf — MudCNNOnly.forward applies the trace-normalised
        #     MVDR weights directly (no L2 anchor), so the CNN-only eval
        #     must match by not re-normalising.
        a_w = h_re + real_tf                                   # (B, F, M, L_total)
        b_w = -(h_im + imag_tf)

        if not self.transformer_only and not self.zero_tf:
            w_l2 = torch.sqrt(
                a_w.pow(2).sum(dim=2, keepdim=True)
                + b_w.pow(2).sum(dim=2, keepdim=True)
                + self.eps
            )
            a_w = a_w / w_l2
            b_w = b_w / w_l2

        # Per-frame beamforming.
        c = observation[:, :, 0].permute(0, 2, 1, 3).contiguous()  # (B, M, F, L_total)
        d = observation[:, :, 1].permute(0, 2, 1, 3).contiguous()

        real = (torch.einsum("bfmt,bmft->bft", a_w, c)
                - torch.einsum("bfmt,bmft->bft", b_w, d))
        imag = (torch.einsum("bfmt,bmft->bft", a_w, d)
                + torch.einsum("bfmt,bmft->bft", b_w, c))

        filtered = torch.cat([real.unsqueeze(-1), imag.unsqueeze(-1)], -1)
        return my_istft(filtered, hop_length=self.HOP, cuda=False,
                        center=self.stft_center)

    # ----- Convenience: full sample-by-sample pipeline -------------------
    def __call__(self, x):
        """Single-pass pipeline: STFT the whole input, run the CNN
        (internally chunked along the time axis to honour the fixed
        export shape — see _cnn_chunked_inference), then run MVDR /
        Transformer / iSTFT on the *full* STFT in one shot.

        The CNN's chunking drops any trailing partial cnn_n_frames-frame
        block, so the mask is shorter than the STFT whenever
        ``L_stft % cnn_n_frames != 0``. The full-stream STFT is trimmed
        to the mask length before being handed to ``post()`` so all
        downstream tensors share the same time axis. The MVDR solve and
        the Transformer see the *whole remaining sequence* as a single
        block — exactly the behaviour the long-input evaluation is
        meant to exercise.
        """
        all_mics_stft, x_stft_np = self.stft(x)
        if self.transformer_only:
            # CNN never runs; post() zeroes the MVDR base and the masks
            # are unused.
            return self.post(all_mics_stft, None, None)
        mask_speech, mask_noise = self.cnn_inference(x_stft_np)
        L_mask = mask_speech.shape[-1]
        if all_mics_stft.shape[3] != L_mask:
            all_mics_stft = all_mics_stft[:, :, :, :L_mask, :]
        return self.post(all_mics_stft, mask_speech, mask_noise)

    # ----- Stats collection (for NNTool quantization) --------------------
    def _calibration_stats_gen(self, calibration_dir, ref_mic_idx=0,
                                 max_len=8000, glob_pattern="*.npy",
                                 max_samples=None, desc="Calibration STFT"):
        """Generator yielding the CNN input ``(2, F, L)`` numpy array for
        each calibration file — the format expected by
        ``NNGraph.collect_statistics``.

        Mirrors ``deploying.py::stats_gen``: load each ``.npy``, take mic
        ``ref_mic_idx``, truncate to ``max_len`` samples, run STFT,
        permute to ``(2, F, L)`` (matches the export_onnx.py input).
        """
        import glob
        files = sorted(glob.glob(os.path.join(calibration_dir, glob_pattern)))
        if not files:
            raise RuntimeError(
                f"No calibration files found in {calibration_dir!r} "
                f"matching {glob_pattern!r}")
        if max_samples is not None:
            files = files[:max_samples]

        for fname in tqdm(files, desc=desc):
            mix = np.load(fname)              # (M, T)  or  (T,)
            if mix.ndim < 2:
                ref = mix[:max_len]
            else:
                ref = mix[ref_mic_idx, :max_len]
            ref_t = torch.from_numpy(ref).float()
            st = torch.stft(ref_t, self.FFT, self.HOP,
                             window=self.win, center=self.stft_center,
                             return_complex=False)  # (F, L, 2)
            x_stft_np = st.permute(2, 0, 1).contiguous().numpy().astype(np.float32)
            
            x_stft_np = x_stft_np.transpose(1,2,0)
            # print(x_stft_np.shape)
            # input()
            yield x_stft_np[None]

    def collect_stats(self, calibration_dir, output_pkl,
                       ref_mic_idx=0, max_len=8000, glob_pattern="*.npy",
                       max_samples=None, desc="Collecting stats"):
        """Run the un-quantized CNN ONNX on calibration audio, gather
        activation statistics with NNTool and pickle them.

        ``calibration_dir`` should contain multi-mic ``.npy`` files
        (default in the CLI: the --calibration_dir argument);
        each file is converted via ``stft -> (2, F, L)`` exactly like the
        inference path, then streamed through a generator into
        ``NNGraph.collect_statistics`` (which expects a generator, not a
        materialised list).

        ``output_pkl`` can later be passed back as ``cnn_stats_pkl`` to the
        constructor (or to ``--cnn_stats_pkl`` on the CLI).
        """

        # Build a fresh, *un-quantized* graph (the simulator's own runtime
        # is already quantized and can't be reused for stats).
        
        G = NNGraph.load_graph(self.cnn_cfg.cnn_onnx_path)
        G["input_1"].fixed_order = True
        G["output_2"].fixed_order = True # fisso l'ordine delle dimensioni dell'ultimo layer del grafo
        G["output_1"].fixed_order = True
        G.adjust_order()

        G.fusions("scaled_match_group")
        G.fusions("expression_matcher")

        print(vars(G['input_1']))


        gen = self._calibration_stats_gen(
            calibration_dir, ref_mic_idx=ref_mic_idx, max_len=max_len,
            glob_pattern=glob_pattern, max_samples=max_samples,
            desc=f"{desc} (STFT)",
        )
        
        stats = G.collect_statistics(gen)

        with open(output_pkl, "wb") as f:
            pickle.dump(stats, f)
        print(f"[collect_stats] saved to {output_pkl}")
        return stats

    # ----- Evaluation (sequential or parallel CNN) -----------------------
    def evaluate(self, dataloader, max_workers=1, chunk_size=None,
                  sr=8000, use_haspi=False, desc=None,
                  save_audio_dir=None, save_audio_count=0):
        """Run the simulator on ``dataloader`` and return enhanced /
        noisy metric dicts plus the failure count.

        ``max_workers <= 1`` runs everything in main; ``max_workers > 1``
        keeps STFT and post-processing in main and parallelises only the
        NNTool CNN call across loky worker processes.

        If ``save_audio_dir`` is given, the first ``save_audio_count``
        samples (channel 0 of the mic array for noisy; the network output
        for enhanced; channel 0 of ``true_value`` for clean) are written as
        WAV files into that directory.
        """
        if max_workers <= 1 or self.transformer_only:
            # transformer_only has no CNN stage to parallelise — the
            # loky fan-out only exists for the NNTool call.
            return self._eval_sequential(
                dataloader, sr=sr, use_haspi=use_haspi,
                desc=desc or "Sequential sim",
                save_audio_dir=save_audio_dir,
                save_audio_count=save_audio_count)
        return self._eval_parallel_cnn(
            dataloader, max_workers=max_workers, chunk_size=chunk_size,
            sr=sr, use_haspi=use_haspi,
            desc=desc or f"Sequential sim (//CNN x{max_workers})",
            save_audio_dir=save_audio_dir,
            save_audio_count=save_audio_count)

    # ----- Sequential evaluation ----------------------------------------
    def _eval_sequential(self, dataloader, sr=8000, use_haspi=False, desc="",
                          save_audio_dir=None, save_audio_count=0):
        enh_acc = _zero_acc()
        noisy_acc = _zero_acc()
        failed = 0
        saved = 0  # how many WAV triplets written so far

        for batch in tqdm(dataloader, desc=desc):
            all_mics, true_value = batch
            if not torch.is_tensor(all_mics):
                all_mics = torch.from_numpy(all_mics)
            if not torch.is_tensor(true_value):
                true_value = torch.from_numpy(true_value)

            clean = true_value[:, 0].float()
            recon = None
            
            try:
                with torch.no_grad():
                    recon = self(all_mics)
            except Exception as e:
                print(f"[seq] failed sample: {e}")
                failed += 1

            noisy = all_mics[:, 0].float()

            # Noisy baseline: full audio, no model-side trim — mirrors
            # trainer.noisy_baseline() which never goes through a model.
            n_noisy = min(noisy.shape[-1], clean.shape[-1])
            _add_metrics(noisy_acc, noisy[..., :n_noisy], clean[..., :n_noisy],
                          sr=sr, use_haspi=use_haspi)

            if recon is not None:
                # Enhanced metric: align noisy / clean to recon's window
                # (recon is shorter than the original audio by the iSTFT
                # boundary loss).
                n_enh = min(recon.shape[-1], clean.shape[-1], noisy.shape[-1])
                clean_trim = clean[..., :n_enh]
                noisy_trim = noisy[..., :n_enh]
                recon_trim = recon[..., :n_enh]
                _add_metrics(enh_acc, recon_trim, clean_trim,
                              sr=sr, use_haspi=use_haspi)

                if (save_audio_dir is not None and saved < save_audio_count):
                    _save_triplet(save_audio_dir, saved,
                                  noisy=noisy_trim, enh=recon_trim,
                                  clean=clean_trim, sr=sr)
                    saved += 1

        if save_audio_dir is not None:
            print(f"[seq] wrote {saved} audio triplet(s) to {save_audio_dir}")

        return _finalise(enh_acc), _finalise(noisy_acc), failed

    # ----- Parallel-CNN evaluation --------------------------------------
    def _eval_parallel_cnn(self, dataloader, max_workers=8, chunk_size=None,
                            sr=8000, use_haspi=False, desc="",
                            save_audio_dir=None, save_audio_count=0):
        if chunk_size is None:
            chunk_size = max(max_workers * 2, 8)

        cnn_cfg = self.cnn_cfg
        enh_acc = _zero_acc()
        noisy_acc = _zero_acc()
        failed = 0
        total = len(dataloader.dataset) if hasattr(dataloader, "dataset") else None
        parallel = Parallel(n_jobs=max_workers, backend="loky", batch_size="auto")

        pbar = tqdm(total=total, desc=desc)
        chunk = []
        saved = 0  # how many WAV triplets written so far

        def _flush(chunk):
            nonlocal failed, saved
            if not chunk:
                return
            # Stage 1: STFT each full sample in main (no audio-level
            # chunking — the long-input evaluation should see the whole
            # signal as a single MVDR / Transformer pass).
            stfts = []
            cleans = []
            noisies = []
            for all_mics, true_value in chunk:
                if not torch.is_tensor(all_mics):
                    all_mics = torch.from_numpy(all_mics)
                if not torch.is_tensor(true_value):
                    true_value = torch.from_numpy(true_value)
                with torch.no_grad():
                    all_mics_stft, x_stft_np = self.stft(all_mics)
                stfts.append((all_mics_stft, x_stft_np))
                cleans.append(true_value[:, 0].float())
                noisies.append(all_mics[:, 0].float())

            # Stage 2: parallel CNN — one task per (sample, batch_idx).
            # The worker routes through _cnn_chunked_inference, which
            # splits the time axis into cnn_n_frames-frame chunks and
            # drops any trailing partial. Masks therefore have length
            # floor(L_stft / cnn_n_frames) * cnn_n_frames.
            flat_inputs = []
            owners = []
            for s_idx, (_, x_stft_np) in enumerate(stfts):
                for b in range(x_stft_np.shape[0]):
                    flat_inputs.append(x_stft_np[b])
                    owners.append((s_idx, b))

            masks_np = parallel(
                delayed(_seq_cnn_predict_np)(x, cnn_cfg) for x in flat_inputs
            )

            per_sample_s = [[None] * stfts[s][1].shape[0] for s in range(len(stfts))]
            per_sample_n = [[None] * stfts[s][1].shape[0] for s in range(len(stfts))]
            for (s_idx, b), (ms, mn) in zip(owners, masks_np):
                per_sample_s[s_idx][b] = torch.from_numpy(ms).float()
                per_sample_n[s_idx][b] = torch.from_numpy(mn).float()
            speech_masks_torch = [torch.stack(m_list, dim=0) for m_list in per_sample_s]
            noise_masks_torch  = [torch.stack(m_list, dim=0) for m_list in per_sample_n]

            # Stage 3: post + metrics in main. Trim STFT to mask length
            # so the MVDR / Transformer / iSTFT see consistent shapes,
            # and trim clean / noisy to recon length so the enhanced and
            # the noisy-baseline metrics are computed on the same audio.
            for (all_mics_stft, _), mask_speech, mask_noise, clean, noisy in zip(
                    stfts, speech_masks_torch, noise_masks_torch, cleans, noisies):
                recon = None
                try:
                    with torch.no_grad():
                        L_mask = mask_speech.shape[-1]
                        if all_mics_stft.shape[3] != L_mask:
                            all_mics_stft = all_mics_stft[:, :, :, :L_mask, :]
                        recon = self.post(all_mics_stft, mask_speech, mask_noise)
                except Exception as e:
                    print(f"[seq//] failed sample: {e}")
                    failed += 1

                # Noisy baseline: full audio, no model-side trim —
                # mirrors trainer.noisy_baseline().
                n_noisy = min(noisy.shape[-1], clean.shape[-1])
                _add_metrics(noisy_acc, noisy[..., :n_noisy], clean[..., :n_noisy],
                              sr=sr, use_haspi=use_haspi)

                if recon is not None:
                    n_enh = min(recon.shape[-1], clean.shape[-1], noisy.shape[-1])
                    clean_trim = clean[..., :n_enh]
                    noisy_trim = noisy[..., :n_enh]
                    recon_trim = recon[..., :n_enh]
                    _add_metrics(enh_acc, recon_trim, clean_trim,
                                  sr=sr, use_haspi=use_haspi)

                    if (save_audio_dir is not None and saved < save_audio_count):
                        _save_triplet(save_audio_dir, saved,
                                      noisy=noisy_trim, enh=recon_trim,
                                      clean=clean_trim, sr=sr)
                        saved += 1

            pbar.update(len(chunk))

        for batch in dataloader:
            chunk.append(batch)
            if len(chunk) >= chunk_size:
                _flush(chunk)
                chunk = []
        _flush(chunk)
        pbar.close()

        if save_audio_dir is not None:
            print(f"[seq//] wrote {saved} audio triplet(s) to {save_audio_dir}")

        return _finalise(enh_acc), _finalise(noisy_acc), failed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--action", choices=["evaluate", "collect-stats"],
                    default="evaluate",
                    help="evaluate the simulator on the test set, "
                         "or collect calibration stats and pickle them")

    # Model paths
    p.add_argument("--transformer_ckpt", "--mudv4_ckpt", dest="transformer_ckpt",
                    default=None,
                    help="Checkpoint for the transformer weights (full Mudv4 "
                         ".pth or transformer-only state_dict; only tf.* keys "
                         "are loaded). Required unless --zero_tf (the "
                         "Transformer is then never loaded).")
    p.add_argument("--cnn_onnx", default=None,
                    help="CNN ONNX exported by export_onnx.py "
                         "(required unless --transformer_only)")
    p.add_argument("--transformer_only", action="store_true",
                    help="Run with the CNN / MVDR base zeroed: the "
                         "beamforming weights come purely from the "
                         "Transformer correction. The CNN is never "
                         "loaded, so --cnn_onnx is not needed. Use a "
                         "transformer-only checkpoint for "
                         "--transformer_ckpt.")
    p.add_argument("--zero_tf", action="store_true",
                    help="Ablation: zero the Transformer correction so "
                         "the beamforming weight is the (possibly "
                         "delayed) MVDR base alone. The Transformer is "
                         "never run. Mutually exclusive with "
                         "--transformer_only.")
    p.add_argument("--tf_dtype", choices=["fp32", "fp16", "bf16"], default="fp16",
                    help="Dtype the Transformer weights and activations "
                         "run in (default fp16). fp32 + --no_quantize "
                         "runs the whole pipeline in float32.")
    p.add_argument("--causal_stft", action="store_true",
                    help="Use a causal STFT/iSTFT (center=False): frame i "
                         "= input[i*hop : i*hop+n_fft], no future-sample "
                         "lookahead. Default is the standard symmetric "
                         "(center=True) STFT. NOTE: the CNN was exported on "
                         "center=True frames, so a center=False eval includes "
                         "a train/test framing mismatch — the resulting drop "
                         "is an upper bound on the true causal-STFT cost.")
    p.add_argument("--cnn_stats_pkl", default=None,
                    help="Calibration stats pickle for NNTool quantization "
                         "(produced by --action collect-stats)")

    # Geometry
    p.add_argument("--transformer_n_ch", type=int, default=6)
    p.add_argument("--window_size", type=int, default=2,
                    help="Transformer window size (frames per shared block); "
                         "must match the trained Mudv4")
    p.add_argument("--cnn_n_frames", type=int, default=65,
                    help="STFT-frame length the CNN ONNX was exported with "
                         "(default 65 = 1 s @ hop=125). Variable-length "
                         "inputs are chunked in groups of this size before "
                         "being fed to NNTool, then stitched back together.")
    p.add_argument("--cnn_delay_hops", type=int, default=0,
                    help="Simulate a delayed CNN: refresh the MVDR weights "
                         "every N hops, computing complex_psd over a 1-second "
                         "(cnn_n_frames) mask window and holding the "
                         "resulting weights for N output frames before the "
                         "next refresh. The Transformer correction stays "
                         "real-time (one window per output frame). 0 = "
                         "block-wise (refresh every cnn_n_frames). "
                         "-1 = compute the MVDR weights once from the first "
                         "cnn_n_frames window and reuse them for the whole "
                         "signal (CNN runs a single time, never refreshed).")
    p.add_argument("--stft_nfft", type=int, default=512)
    p.add_argument("--stft_hop", type=int, default=125)

    # Dataset
    p.add_argument("--dataset",
                    default=None, required=False)
    p.add_argument("--noisedir",
                    default=None)
    p.add_argument("--task", default="test",
                    help="MudNoise dataset task: tr / val / test / rt_test")
    p.add_argument("--n_ch", type=int, default=6)
    p.add_argument("--sr", type=int, default=8000)
    p.add_argument("--max_len", type=int, default=1000000)

    # Evaluation knobs
    p.add_argument("--max_workers", type=int, default=1,
                    help="1 = single-process; >1 = NNTool CNN parallelised "
                         "across this many loky workers")
    p.add_argument("--chunk_size", type=int, default=None,
                    help="Samples buffered between parallel-CNN flushes "
                         "(default: max_workers*2)")
    p.add_argument("--haspi", action="store_true",
                    help="Enable HASPI metric (slow)")
    p.add_argument("--no_quantize", action="store_true",
                    help="Disable NNTool quantize/dequantize (run CNN in float)")
    p.add_argument("--save_audio_dir", type=str, default=None,
                    help="Directory in which to dump noisy / enhanced / clean "
                         ".wav triplets for the first --save_audio_count "
                         "samples of the evaluation set. Default: disabled.")
    p.add_argument("--save_audio_count", type=int, default=5,
                    help="Number of samples to write when --save_audio_dir is "
                         "set. Default: 5. Files are named "
                         "sample_<idx>_{noisy,enhanced,clean}.wav.")

    # Stats collection
    p.add_argument("--calibration_dir",
                    default=None,
                    help="Directory of multi-mic .npy files for --action collect-stats")
    p.add_argument("--calibration_glob", default="*.npy",
                    help="Glob inside --calibration_dir")
    p.add_argument("--ref_mic_idx", type=int, default=0,
                    help="Which microphone to keep from each calibration file")
    p.add_argument("--calibration_max_len", type=int, default=8000,
                    help="Truncate each calibration clip to this many samples "
                         "before the STFT (matches deploying.py::stats_gen)")
    p.add_argument("--out_pkl", default="cnn_stats.pkl",
                    help="Output pickle path for --action collect-stats")
    p.add_argument("--max_samples", type=int, default=None,
                    help="Cap the number of calibration samples used for stats")

    args = p.parse_args()

    if args.cnn_onnx is None and not args.transformer_only:
        p.error("--cnn_onnx is required unless --transformer_only is set")
    if args.zero_tf and args.transformer_only:
        p.error("--zero_tf and --transformer_only together zero the "
                "whole beamforming weight (silent output)")
    if args.transformer_ckpt is None and not args.zero_tf:
        p.error("--transformer_ckpt is required unless --zero_tf is set "
                "(the Transformer is then never loaded)")

    # Dataset is only needed for evaluate; collect-stats reads from the
    # calibration directory directly.
    if args.action == "evaluate":
        dataset = MudNoise(args.dataset, args.noisedir, task=args.task, seed=42,
                           verbose=False, n_ch=args.n_ch, sr=args.sr,
                           max_len=None)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    else:
        dataset = None
        dataloader = None

    # When does the *main* process need a quantized CNN runtime?
    # - collect-stats:        NO — collect_stats() builds its own fresh,
    #                              un-quantized graph (and stats may not
    #                              even exist yet on the very first run).
    # - evaluate, 1 worker:   YES — main does the inference itself.
    # - evaluate, >1 workers: NO — each worker owns its own copy.
    load_cnn_main = (args.action == "evaluate") and (args.max_workers <= 1) \
        and not args.transformer_only

    sim = Mudv4DeploymentSim(
        transformer_ckpt=args.transformer_ckpt,
        cnn_onnx_path=args.cnn_onnx,
        cnn_stats_pkl=args.cnn_stats_pkl,
        stft_nfft=args.stft_nfft, stft_hop=args.stft_hop,
        transformer_n_ch=args.transformer_n_ch,
        window_size=args.window_size,
        cnn_n_frames=args.cnn_n_frames,
        quantize_cnn=not args.no_quantize,
        dequantize_cnn=not args.no_quantize,
        load_cnn=load_cnn_main,
        cnn_delay_hops=args.cnn_delay_hops,
        transformer_only=args.transformer_only,
        zero_tf=args.zero_tf,
        tf_dtype=args.tf_dtype,
        stft_center=not args.causal_stft,
    )

    if args.action == "collect-stats":
        sim.collect_stats(args.calibration_dir, args.out_pkl,
                           ref_mic_idx=args.ref_mic_idx,
                           max_len=args.calibration_max_len,
                           glob_pattern=args.calibration_glob,
                           max_samples=args.max_samples)
    else:
        enh, noisy, failed = sim.evaluate(
            dataloader, max_workers=args.max_workers,
            chunk_size=args.chunk_size,
            sr=args.sr, use_haspi=args.haspi,
            save_audio_dir=args.save_audio_dir,
            save_audio_count=args.save_audio_count)
        tag = ("Sequential (1 proc)" if args.max_workers <= 1
                else f"Sequential (//CNN x{args.max_workers})")
        print(f"\n=== Evaluation [{tag}]  HASPI={'on' if args.haspi else 'off'} ===")
        _print_results("Noisy",    noisy)
        _print_results("Enhanced", enh)
        print(f"  failed samples: {failed}")
