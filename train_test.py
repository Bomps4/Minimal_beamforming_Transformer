import time
import warnings
import torch
import sdr
from pystoi import stoi
from pesq import pesq
import numpy as np
from torchmetrics.audio.snr import ScaleInvariantSignalNoiseRatio
from scipy.signal import resample_poly

from clarity.evaluator.haspi.haspi import (
    haspi_v2 as _haspi_fn,
    Audiogram,
    HASPI_AUDIOGRAM_FREQUENCIES,
)

# Flat audiogram: no hearing loss at any frequency
_FLAT_AUDIOGRAM = Audiogram(
    levels=np.zeros(len(HASPI_AUDIOGRAM_FREQUENCIES)),
    frequencies=HASPI_AUDIOGRAM_FREQUENCIES,
)

CONST = 1

snr_metric = ScaleInvariantSignalNoiseRatio()


def sSDR(output, clean):
    return torch.mean(sdr.calc_sdr_torch(output, clean))


def _enh_loss(recon, clean, args):
    """Enhancement training loss. Conv-TasNet uses the paper's objective —
    a weighted 0.5*L1 (time) + 0.5*STFT loss (n_fft=512, hop=125 = the
    project's 64 ms / 15.6 ms framing). Both terms are scale-sensitive, so
    the output amplitude is pinned (avoids the ~20x gain drift that
    scale-invariant SI-SNR produced). Every other model keeps the SDR loss
    the pipeline was built around. All branches return a scalar to minimise."""
    if getattr(args, 'convtasnet', False) or getattr(args, 'convtasnet_stft', False):
        from convtasnet_loss import l1_stft_loss
        return l1_stft_loss(recon, clean)
    return -sSDR(recon, clean)




def _stoi_safe(ref, deg, sr, extended):
    """Run pystoi; return None when the signal is too short (suppresses warning)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.filterwarnings("always", message=".*too short.*")
        score = stoi(ref, deg, sr, extended=extended)
        return None if w else score


# ---------------------------------------------------------------------------
# All batch_* functions return (sum_of_scores, n_valid_samples).
# Callers accumulate sums and counts across the full epoch, dividing once at
# the end — avoids the double-averaging bug from mean-of-means.
# ---------------------------------------------------------------------------

def batch_stoi(output, clean, sr=8000):
    output = output.detach().cpu().numpy()
    clean  = clean.detach().cpu().numpy()
    scores = [_stoi_safe(clean[i], output[i], sr, False) for i in range(output.shape[0])]
    scores = [s for s in scores if s is not None]
    return float(sum(scores)) * 100.0, len(scores)


def batch_estoi(output, clean, sr=8000):
    output = output.detach().cpu().numpy()
    clean  = clean.detach().cpu().numpy()
    scores = [_stoi_safe(clean[i], output[i], sr, True) for i in range(output.shape[0])]
    scores = [s for s in scores if s is not None]
    return float(sum(scores)) * 100.0, len(scores)


def batch_pesq_nb(output, clean, sr=8000):
    output = output.detach().cpu().numpy()
    clean  = clean.detach().cpu().numpy()
    scores = []
    for i in range(output.shape[0]):
        out = np.clip(output[i], -1.0, 1.0)
        c   = np.clip(clean[i],  -1.0, 1.0)
        try:
            scores.append(pesq(sr, c, out, 'nb'))
        except Exception:
            scores.append(0.0)
    return float(np.sum(scores)), len(scores)


def batch_pesq_wb(output, clean, sr=8000, target_sr=16000):
    """WB-PESQ requires 16 kHz; resamples if needed."""
    output = output.detach().cpu().numpy()
    clean  = clean.detach().cpu().numpy()
    scores = []
    for i in range(output.shape[0]):
        out = np.clip(output[i], -1.0, 1.0)
        c   = np.clip(clean[i],  -1.0, 1.0)
        if sr != target_sr:
            factor = target_sr // sr
            out = resample_poly(out, factor, 1)
            c   = resample_poly(c,   factor, 1)
        try:
            scores.append(pesq(target_sr, c, out, 'wb'))
        except Exception:
            scores.append(0.0)
    return float(np.sum(scores)), len(scores)


def batch_haspi(output, clean, sr=8000):
    """HASPI v2 score in % for a flat audiogram (no hearing loss)."""
    output = output.detach().cpu().numpy()
    clean  = clean.detach().cpu().numpy()
    scores = []
    for i in range(output.shape[0]):
        try:
            score, _ = _haspi_fn(clean[i], float(sr), output[i], float(sr), _FLAT_AUDIOGRAM)
            scores.append(score * 100.0)
        except Exception as e:
            print("HASPI error:", e)
            scores.append(0.0)
    return float(np.sum(scores)), len(scores)


def batch_sisnr(output, clean):
    """Returns (sum, count) so callers can accumulate correctly."""
    device = output.device
    snr_metric.to(device)
    n = output.shape[0]
    return snr_metric(output, clean).item() * n, n


def _compute_all_metrics(recon, clean, sr=8000, use_haspi=False):
    """Returns (sum, count) tuples for each metric. STOI/ESTOI/HASPI sums are in %."""
    with torch.no_grad():
        stoi_sc    = batch_stoi(recon, clean, sr)
        estoi_sc   = batch_estoi(recon, clean, sr)
        pesq_nb_sc = batch_pesq_nb(recon, clean, sr)
        pesq_wb_sc = batch_pesq_wb(recon, clean, sr)
        haspi_sc   = batch_haspi(recon, clean, sr) if use_haspi else (0.0, 1)
        sisnr_sc   = batch_sisnr(recon, clean)
    return stoi_sc, estoi_sc, pesq_nb_sc, pesq_wb_sc, haspi_sc, sisnr_sc


def _div(total, count):
    return total / count if count else 0.0


def train(model, train_loader, optimizer, epoch, args, scaler=None):
    start_time = time.time()
    model.train()
    train_loss = 0.

    sisnr_sum = 0.;  sisnr_n = 0
    stoi_sum  = 0.;  stoi_n  = 0
    estoi_sum = 0.;  estoi_n = 0
    pnb_sum   = 0.;  pnb_n   = 0
    pwb_sum   = 0.;  pwb_n   = 0
    haspi_sum = 0.;  haspi_n = 0

    for batch_idx, data in enumerate(train_loader):
        batch_infeat = data[0].contiguous()
        clean        = data[1][:, 0].contiguous()
        if args.cuda:
            batch_infeat = batch_infeat.cuda(non_blocking=True)
            clean        = clean.cuda(non_blocking=True)

        optimizer.zero_grad()

        if args.use_amp:
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
                recon = model(batch_infeat)
                loss  = _enh_loss(recon, clean, args)
        else:
            recon = model(batch_infeat)
            loss  = _enh_loss(recon, clean, args)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        train_loss += loss.data.detach().item() * CONST
        s, c = batch_sisnr(recon.detach(), clean)
        sisnr_sum += s; sisnr_n += c

        # Slow CPU metrics (STOI/PESQ) only at log_step cadence to avoid GPU stalls
        if (batch_idx + 1) % args.log_step == 0:
            (ss, sc), (es, ec), (ps, pc), (ws, wc), (hs, hc), _ = _compute_all_metrics(
                recon.detach(), clean, use_haspi=args.haspi)
            stoi_sum  += ss; stoi_n  += sc
            estoi_sum += es; estoi_n += ec
            pnb_sum   += ps; pnb_n   += pc
            pwb_sum   += ws; pwb_n   += wc
            haspi_sum += hs; haspi_n += hc

            elapsed = time.time() - start_time
            print('| epoch {:3d} | {:5d}/{:5d} batches | ms/batch {:5.2f} | SDR {:5.4f} |'.format(
                epoch, batch_idx + 1, len(train_loader),
                elapsed * 1000 / (batch_idx + 1), -train_loss / (batch_idx + 1)))

    n = batch_idx + 1
    train_loss    /= n
    train_sisnr    = _div(sisnr_sum, sisnr_n)
    train_stoi     = _div(stoi_sum,  stoi_n)
    train_estoi    = _div(estoi_sum, estoi_n)
    train_pesq_nb  = _div(pnb_sum,   pnb_n)
    train_pesq_wb  = _div(pwb_sum,   pwb_n)
    train_haspi    = _div(haspi_sum, haspi_n)

    print('-' * 115)
    print('  TRAIN epoch {:3d} | time: {:5.2f}s | SDR {:.4f} | '
          'STOI {:.2f}% | ESTOI {:.2f}% | PESQ-NB {:.3f} | PESQ-WB {:.3f} | '
          'HASPI {:.2f}% | SI-SNR {:.4f}'.format(
          epoch, time.time() - start_time, -train_loss,
          train_stoi, train_estoi, train_pesq_nb, train_pesq_wb,
          train_haspi, train_sisnr))

    return train_loss, train_stoi, train_estoi, train_pesq_nb, train_pesq_wb, train_haspi, train_sisnr


def test(model, validation_loader, epoch, args):
    start_time = time.time()
    model.eval()
    val_loss = 0.

    sisnr_sum = 0.;  sisnr_n = 0
    stoi_sum  = 0.;  stoi_n  = 0
    estoi_sum = 0.;  estoi_n = 0
    pnb_sum   = 0.;  pnb_n   = 0
    pwb_sum   = 0.;  pwb_n   = 0
    haspi_sum = 0.;  haspi_n = 0

    with torch.no_grad():
        for batch_idx, data in enumerate(validation_loader):
            batch_infeat = data[0].contiguous()
            clean        = data[1][:, 0].contiguous()
            if args.cuda:
                batch_infeat = batch_infeat.cuda(non_blocking=True)
                clean        = clean.cuda(non_blocking=True)

            if args.use_amp:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
                    recon = model(batch_infeat)
            else:
                recon = model(batch_infeat)

            # Same objective as training (via _enh_loss): L1+STFT for
            # Conv-TasNet, -sSDR otherwise. Keeps train/val loss consistent
            # in sign and scale, and best-model selection tracks the actual
            # training objective.
            val_loss += _enh_loss(recon, clean, args).item() * CONST

            (ss, sc), (es, ec), (ps, pc), (ws, wc), (hs, hc), (rs, rc) = _compute_all_metrics(
                recon, clean, use_haspi=args.haspi)
            stoi_sum  += ss; stoi_n  += sc
            estoi_sum += es; estoi_n += ec
            pnb_sum   += ps; pnb_n   += pc
            pwb_sum   += ws; pwb_n   += wc
            haspi_sum += hs; haspi_n += hc
            sisnr_sum += rs; sisnr_n += rc

    n = batch_idx + 1
    val_loss    /= n
    val_sisnr    = _div(sisnr_sum, sisnr_n)
    val_stoi     = _div(stoi_sum,  stoi_n)
    val_estoi    = _div(estoi_sum, estoi_n)
    val_pesq_nb  = _div(pnb_sum,   pnb_n)
    val_pesq_wb  = _div(pwb_sum,   pwb_n)
    val_haspi    = _div(haspi_sum, haspi_n)

    print('  VALID epoch {:3d} | time: {:5.2f}s | SDR {:.4f} | '
          'STOI {:.2f}% | ESTOI {:.2f}% | PESQ-NB {:.3f} | PESQ-WB {:.3f} | '
          'HASPI {:.2f}% | SI-SNR {:.4f}'.format(
          epoch, time.time() - start_time, -val_loss,
          val_stoi, val_estoi, val_pesq_nb, val_pesq_wb,
          val_haspi, val_sisnr))
    print('-' * 115)

    return val_loss, val_stoi, val_estoi, val_pesq_nb, val_pesq_wb, val_haspi, val_sisnr


def noisy_baseline(validation_loader, args):
    """Compute quality metrics for the unprocessed noisy input (mic 0) before training."""
    start_time = time.time()
    sdr_sum  = 0.; sdr_n   = 0
    sisnr_sum = 0.; sisnr_n = 0
    stoi_sum  = 0.; stoi_n  = 0
    estoi_sum = 0.; estoi_n = 0
    pnb_sum   = 0.; pnb_n   = 0
    pwb_sum   = 0.; pwb_n   = 0
    haspi_sum = 0.; haspi_n = 0

    with torch.no_grad():
        for batch_idx, data in enumerate(validation_loader):
            batch_infeat = data[0].contiguous()
            clean        = data[1][:, 0].contiguous()
            if args.cuda:
                batch_infeat = batch_infeat.cuda(non_blocking=True)
                clean        = clean.cuda(non_blocking=True)

            noisy = batch_infeat[:, 0]
            n = noisy.shape[0]
            sdr_sum  += sSDR(noisy, clean).item() * n; sdr_n += n

            (ss, sc), (es, ec), (ps, pc), (ws, wc), (hs, hc), (rs, rc) = _compute_all_metrics(
                noisy, clean, use_haspi=args.haspi)
            stoi_sum  += ss; stoi_n  += sc
            estoi_sum += es; estoi_n += ec
            pnb_sum   += ps; pnb_n   += pc
            pwb_sum   += ws; pwb_n   += wc
            haspi_sum += hs; haspi_n += hc
            sisnr_sum += rs; sisnr_n += rc

    print('  NOISY BASELINE | time: {:5.2f}s | SDR {:.4f} | '
          'STOI {:.2f}% | ESTOI {:.2f}% | PESQ-NB {:.3f} | PESQ-WB {:.3f} | '
          'HASPI {:.2f}% | SI-SNR {:.4f}'.format(
          time.time() - start_time,
          _div(sdr_sum, sdr_n),
          _div(stoi_sum, stoi_n), _div(estoi_sum, estoi_n),
          _div(pnb_sum, pnb_n),   _div(pwb_sum,   pwb_n),
          _div(haspi_sum, haspi_n), _div(sisnr_sum, sisnr_n)))
    print('-' * 115)


def evaluate_pretrained(model, test_loader, args, use_delay=False, cnn_update_ms=300, n_runs=1):
    """Evaluate a pretrained model on the test set.

    n_runs=1  → single pass, print result directly.
    n_runs>1  → iterate the DataLoader n_runs times (worker RNGs advance naturally
                between passes giving different noise realizations) and report mean±std.
    """
    if use_delay and not hasattr(model, 'forward_with_delay'):
        print("Warning: this model does not support delay simulation. Running normal evaluation.")
        use_delay = False

    model.eval()
    mode = "DELAY ({}ms)".format(cnn_update_ms) if use_delay else "NORMAL"

    def _zero():
        return dict(sdr=0., sdr_n=0,
                    stoi=0., stoi_n=0, estoi=0., estoi_n=0,
                    pesq_nb=0., pesq_nb_n=0, pesq_wb=0., pesq_wb_n=0,
                    haspi=0., haspi_n=0, sisnr=0., sisnr_n=0)

    def _add(acc, recon, clean):
        n = recon.shape[0]
        acc['sdr']   += sSDR(recon, clean).item() * CONST * n
        acc['sdr_n'] += n
        (ss, sc), (es, ec), (ps, pc), (ws, wc), (hs, hc), (rs, rc) = _compute_all_metrics(
            recon, clean, use_haspi=args.haspi)
        acc['stoi']    += ss; acc['stoi_n']    += sc
        acc['estoi']   += es; acc['estoi_n']   += ec
        acc['pesq_nb'] += ps; acc['pesq_nb_n'] += pc
        acc['pesq_wb'] += ws; acc['pesq_wb_n'] += wc
        acc['haspi']   += hs; acc['haspi_n']   += hc
        acc['sisnr']   += rs; acc['sisnr_n']   += rc

    def _finalise(acc):
        return dict(
            sdr     = _div(acc['sdr'],     acc['sdr_n']),
            stoi    = _div(acc['stoi'],    acc['stoi_n']),
            estoi   = _div(acc['estoi'],   acc['estoi_n']),
            pesq_nb = _div(acc['pesq_nb'], acc['pesq_nb_n']),
            pesq_wb = _div(acc['pesq_wb'], acc['pesq_wb_n']),
            haspi   = _div(acc['haspi'],   acc['haspi_n']),
            sisnr   = _div(acc['sisnr'],   acc['sisnr_n']),
        )

    def _single_pass():
        enh_acc = _zero(); noisy_acc = _zero()
        with torch.no_grad():
            for data in test_loader:
                batch_infeat = data[0].contiguous()
                clean        = data[1][:, 0].contiguous()
                if args.cuda:
                    batch_infeat = batch_infeat.cuda(non_blocking=True)
                    clean        = clean.cuda(non_blocking=True)
                if use_delay:
                    recon, delay_s = model.forward_with_delay(
                        batch_infeat, cnn_update_ms=cnn_update_ms)
                    # drop the initial delay period — mask had no valid reference there
                    recon         = recon[:, delay_s:]
                    noisy         = batch_infeat[:, 0, delay_s:delay_s + recon.shape[-1]]
                    clean_trimmed = clean[:, delay_s:delay_s + recon.shape[-1]]
                else:
                    recon = model(batch_infeat)
                    noisy         = batch_infeat[:, 0, :recon.shape[-1]]
                    clean_trimmed = clean[:, :recon.shape[-1]]
                if getattr(args, 'convtasnet', False) or getattr(args, 'convtasnet_stft', False):
                    # Conv-TasNet is trained with the scale-invariant SI-SNR
                    # loss and uses an unbounded ReLU mask, so its output gain
                    # is arbitrary (empirically ~15-20x). PESQ clips to
                    # [-1, 1] and would be destroyed by that gain, so rescale
                    # each estimate to the reference level (SI-SDR-optimal
                    # least-squares scale) before metrics — the standard eval
                    # step for SI-SNR models. SI-SNR/STOI are already
                    # scale-robust; this only rescues PESQ. The beamformer
                    # paths (linear, already in-scale) are untouched.
                    alpha = (recon * clean_trimmed).sum(-1, keepdim=True) / (
                        recon.pow(2).sum(-1, keepdim=True) + 1e-8)
                    recon = recon * alpha
                _add(enh_acc,   recon, clean_trimmed)
                _add(noisy_acc, noisy, clean_trimmed)
        return _finalise(enh_acc), _finalise(noisy_acc)

    start_time = time.time()
    enh_runs   = []
    noisy_runs = []
    for _ in range(n_runs):
        e, n = _single_pass()
        enh_runs.append(e)
        noisy_runs.append(n)

    print('\n=== Evaluation [{}] ==='.format(mode))
    print('Time: {:.2f}s'.format(time.time() - start_time))

    keys = ['sdr', 'stoi', 'estoi', 'pesq_nb', 'pesq_wb', 'haspi', 'sisnr']

    if n_runs == 1:
        enh = enh_runs[0]; noisy = noisy_runs[0]
        fmt = ('  {:<10s} | SDR {:.4f} | STOI {:.2f}% | ESTOI {:.2f}% | '
               'PESQ-NB {:.3f} | PESQ-WB {:.3f} | HASPI {:.2f}% | SI-SNR {:.4f}')
        print(fmt.format('Noisy',    noisy['sdr'], noisy['stoi'], noisy['estoi'],
                         noisy['pesq_nb'], noisy['pesq_wb'], noisy['haspi'], noisy['sisnr']))
        print(fmt.format('Enhanced', enh['sdr'],   enh['stoi'],   enh['estoi'],
                         enh['pesq_nb'],   enh['pesq_wb'],   enh['haspi'],   enh['sisnr']))
        return enh, noisy

    # Multi-run: report mean ± std
    print('  (mean ± std over {} runs)'.format(n_runs))
    fmt = ('  {:<10s} | SDR {:.4f}±{:.4f} | STOI {:.2f}±{:.2f}% | ESTOI {:.2f}±{:.2f}% | '
           'PESQ-NB {:.3f}±{:.3f} | PESQ-WB {:.3f}±{:.3f} | HASPI {:.2f}±{:.2f}% | SI-SNR {:.4f}±{:.4f}')
    for label, runs in [('Noisy', noisy_runs), ('Enhanced', enh_runs)]:
        v = {k: (float(np.mean([r[k] for r in runs])),
                 float(np.std([r[k] for r in runs]))) for k in keys}
        print(fmt.format(label,
            v['sdr'][0],     v['sdr'][1],
            v['stoi'][0],    v['stoi'][1],
            v['estoi'][0],   v['estoi'][1],
            v['pesq_nb'][0], v['pesq_nb'][1],
            v['pesq_wb'][0], v['pesq_wb'][1],
            v['haspi'][0],   v['haspi'][1],
            v['sisnr'][0],   v['sisnr'][1]))

    mean_enh   = {k: float(np.mean([r[k] for r in enh_runs]))   for k in keys}
    mean_noisy = {k: float(np.mean([r[k] for r in noisy_runs])) for k in keys}
    return mean_enh, mean_noisy
