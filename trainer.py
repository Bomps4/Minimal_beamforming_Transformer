import argparse
import csv
import os
from datetime import datetime

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from data_utils import MudNoise, worker_init_fn, eval_worker_init_fn
from train_test import train, test, evaluate_pretrained, noisy_baseline

# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="MUD noise-reduction trainer / evaluator.")
parser.add_argument("--cuda", action="store_true", help="Use GPU if available.")
parser.add_argument("--log_step", type=int, default=10, help="Logging interval in batches.")
parser.add_argument("--use_amp", action="store_true", help="Enable mixed-precision training (bfloat16, no GradScaler required).")
parser.add_argument("--haspi", action="store_true", help="Enable HASPI metric computation (slow).")
parser.add_argument("--transformer_only", action="store_true",
                    help="Train/evaluate the Transformer-only variant (no CNN).")
parser.add_argument("--cnn_only", action="store_true",
                    help="Train/evaluate the CNN-only variant (no Transformer).")
parser.add_argument("--convtasnet", action="store_true",
                    help="Train/evaluate a Conv-TasNet single-channel enhancer "
                         "(reference mic 0 in, one enhanced signal out).")
parser.add_argument("--convtasnet_stft", action="store_true",
                    help="Train/evaluate the STFT-domain Conv-TasNet (StreamEase / "
                         "TinyDenoiser setup): STFT magnitude in, sigmoid gain mask, "
                         "iSTFT with noisy phase. Reference mic 0 in, one signal out.")
parser.add_argument("--transformer_n_ch", type=int, default=6,
                    help="Input channels fed to the Transformer (1 or 6, default: 6).")
parser.add_argument("--eval", action="store_true",
                    help="Run evaluation on the test set with a pretrained model.")
parser.add_argument("--simulate_delay", action="store_true",
                    help="Also evaluate with simulated CNN latency (requires --eval, full model only).")
parser.add_argument("--model_path", type=str, default=None,
                    help="Path to pretrained model .pth file (required for --eval).")
parser.add_argument("--num_epochs", type=int, default=100, help="Number of training epochs.")
parser.add_argument("--batch_size", type=int, default=4, help="Batch size for data loaders.")
parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate.")
parser.add_argument("--cnn_update_ms", type=int, default=300,
                    help="CNN refresh period in ms used for delay simulation (default: 300).")
parser.add_argument("--num_workers", type=int, default=4,
                    help="DataLoader worker processes for parallel data loading (default: 4).")
parser.add_argument("--voicebank", action="store_true",
                    help="Use VoiceBank (exp2) dataset instead of LibriSpeech (exp1).")
parser.add_argument("--n_eval_runs", type=int, default=10,
                    help="Number of evaluation passes; >1 reports mean±std (default: 10).")
parser.add_argument("--amp_transformer", action="store_true",
                    help="Autocast only the Transformer block inside Mudv4 to bf16 "
                         "(rest of the model stays in fp32). bf16 keeps fp32's exponent "
                         "range, so no GradScaler is required. Independent from --use_amp.")
parser.add_argument("--resume", type=str, default=None,
                    help="Path to a checkpoint .pth saved by this trainer. Restores model, "
                         "optimizer, scheduler, scaler, epoch and best val-loss, and reuses "
                         "the original checkpoint dir / CSV / TensorBoard run.")
parser.add_argument("--cnn_weights", type=str, default=None,
                    help="Path to a checkpoint (MudCNNOnly or full Mudv4) to initialise the "
                         "CNN sub-network of the full Mudv4 model. When set, the CNN weights "
                         "are loaded and the CNN sub-network is frozen — only the Transformer "
                         "is trained on top of the pretrained CNN. Default: None (no loading).")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Dataset paths — set these to your own data before running.
# *_TR = training set, *_VAL = validation set, *_TEST = evaluation/test set
# (multi-mic HDF5 clips); *_NOISE_DIR = directory of noise .wav files mixed in
# at train / test time. The VB_* set is used with --voicebank, the other
# otherwise.
# ---------------------------------------------------------------------------
# 4-second clips, use max_len=32000
TR_DATA        = "<path>/train/mud_dataset.h5"
VAL_DATA       = "<path>/val/mud_dataset.h5"
TEST_DATA      = "<path>/test/mud_test_dataset.h5"

# VoiceBank (--voicebank) — 1-second clips, use max_len=8000
VB_TR_DATA   = "<path>/VoiceBank_tr/mud_test_dataset.h5"
VB_VAL_DATA  = "<path>/VoiceBank_val/mud_test_dataset.h5"
VB_TEST_DATA = "<path>/VoiceBank_test/mud_test_dataset.h5"

TRAIN_NOISE_DIR = "<path>/noise/train_noise"
TEST_NOISE_DIR  = "<path>/noise/test_noise"

# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
device = torch.device("cuda" if args.cuda else "cpu")
dataset_tag = "voicebank" if args.voicebank else "librispeech"

if args.convtasnet_stft:
    from Conv_TasNet import ConvTasNetSTFT
    # STFT-domain Conv-TasNet (StreamEase / TinyDenoiser): 8 kHz defaults
    # (win 200, hop 50, n_fft 512 -> 257 bins), R=5 X=3 H=128, cLN + causal,
    # sigmoid gain mask + noisy phase.
    model = ConvTasNetSTFT()
    model_tag = "convtasnet_stft"
elif args.convtasnet:
    from Conv_TasNet import ConvTasNet
    # Single-channel enhancement: reference mic in, one signal out
    # (num_spks=1). R=5 repeats, X=3 conv blocks/repeat, H=128 conv channels.
    model = ConvTasNet(R=5, X=3, H=128, num_spks=1)
    model_tag = "convtasnet"
elif args.cnn_only:
    from Mudv4_transformer import MudCNNOnly
    model = MudCNNOnly()
    model_tag = "cnn_only"
elif args.transformer_only:
    from Mudv4_transformer import MudTransformerOnly
    model = MudTransformerOnly(transformer_n_ch=args.transformer_n_ch)
    model_tag = "transformer_only_{}ch".format(args.transformer_n_ch)
else:
    from Mudv4_transformer import Mudv4
    model = Mudv4(transformer_n_ch=args.transformer_n_ch)
    model_tag = "full_{}ch_tf".format(args.transformer_n_ch)

model.to(device)
# Set BEFORE torch.compile so the flag is captured as a constant in the trace.
if hasattr(model, 'amp_transformer'):
    model.amp_transformer = args.amp_transformer

# Optionally initialise + freeze the CNN sub-network of the full Mudv4 model.
# Done BEFORE torch.compile so we modify the original module directly.
if args.cnn_weights is not None:
    if args.cnn_only or args.transformer_only:
        raise ValueError("--cnn_weights only applies to the full Mudv4 model "
                         "(not --cnn_only / --transformer_only).")
    loaded = model.load_cnn_weights(args.cnn_weights, map_location=device)
    model.freeze_cnn()
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print("Loaded {} CNN tensors from {} and froze CNN sub-network "
          "({} parameters frozen).".format(len(loaded), args.cnn_weights, n_frozen))
    # Tag the run so checkpoint dir / CSV / TensorBoard paths don't collide
    # with vanilla full-model runs that train the CNN from scratch.
    model_tag = model_tag + '_cnninit'

if args.cuda and not args.eval:
    # Compile only when training. Eval reads variable-length VoiceBank
    # clips (batch_size=1), and the inductor's reduce-overhead cuda
    # graphs don't handle per-clip shape changes well — skipping the
    # compile keeps the eval loop simple. Training has fixed shapes,
    # so the default (non-dynamic) compile gives the best throughput.
    model = torch.compile(model, mode='reduce-overhead')


def _bare(m):
    """Unwrap torch.compile to get the original module for state-dict I/O."""
    return m._orig_mod if hasattr(m, '_orig_mod') else m


def _extract_state_dict(blob):
    """Accept either a plain state_dict or a full-state checkpoint dict."""
    if isinstance(blob, dict) and 'model' in blob and isinstance(blob['model'], dict) \
       and not all(isinstance(v, torch.Tensor) for v in blob.values()):
        return blob['model']
    return blob


def _load(m, path, map_location):
    """Load a checkpoint regardless of whether it was saved from a compiled model
    or as a full training-state dict."""
    blob = torch.load(path, map_location=map_location)
    sd = _extract_state_dict(blob)
    if any(k.startswith('_orig_mod.') for k in sd):
        sd = {k[len('_orig_mod.'):]: v for k, v in sd.items()}
    _bare(m).load_state_dict(sd)


# ---------------------------------------------------------------------------
# Parameter count breakdown (runs for both eval and training modes).
# Transformer is self-contained in `self.tf`, so CNN = total - transformer.
# Reported as (total / trainable).
# ---------------------------------------------------------------------------
_bm = _bare(model)
_ptot = sum(p.numel() for p in _bm.parameters())
_ptr  = sum(p.numel() for p in _bm.parameters() if p.requires_grad)
if hasattr(_bm, 'tf'):
    _tf_tot = sum(p.numel() for p in _bm.tf.parameters())
    _tf_tr  = sum(p.numel() for p in _bm.tf.parameters() if p.requires_grad)
else:
    _tf_tot = _tf_tr = 0
_cnn_tot = _ptot - _tf_tot
_cnn_tr  = _ptr  - _tf_tr
print('Model parameters:')
print('  Total      : {:>12,}  (trainable {:>12,})'.format(_ptot, _ptr))
print('  CNN        : {:>12,}  (trainable {:>12,})'.format(_cnn_tot, _cnn_tr))
print('  Transformer: {:>12,}  (trainable {:>12,})'.format(_tf_tot, _tf_tr))

# ---------------------------------------------------------------------------
# Evaluation mode
# ---------------------------------------------------------------------------
if args.eval:
    if args.model_path is None:
        raise ValueError("--model_path is required when using --eval")

    _load(model, args.model_path, map_location=device)
    print("Loaded weights from {}".format(args.model_path))

    if args.voicebank:
        # VoiceBank test h5 holds full-length clips (1.26 – 11.59 s);
        # max_len=None tells MudNoise to slice through to the end and
        # return every sample at its actual length.
        test_set = MudNoise(VB_TEST_DATA, TEST_NOISE_DIR, task='vb_test', seed=42, max_len=None, verbose=False, n_ch=6)
    else:
        test_set = MudNoise(VAL_DATA,    TEST_NOISE_DIR, task='val',    seed=42, max_len=None, verbose=False, n_ch=6)
    # Force batch_size=1 in eval: variable-length samples can't be stacked
    # by default_collate (would raise "Trying to resize storage that is
    # not resizable"). The model itself runs fine at any length thanks to
    # ``dynamic=True`` in torch.compile above.
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=args.cuda,
        persistent_workers=args.num_workers > 0, worker_init_fn=eval_worker_init_fn)

    model.eval()
    noisy_baseline(test_loader, args)
    evaluate_pretrained(model, test_loader, args, use_delay=False, n_runs=args.n_eval_runs)

    if args.simulate_delay:
        evaluate_pretrained(model, test_loader, args, use_delay=True,
                            cnn_update_ms=args.cnn_update_ms, n_runs=args.n_eval_runs)

# ---------------------------------------------------------------------------
# Training mode
# ---------------------------------------------------------------------------
else:
    # Resume reads timestamp/best_vloss/epoch from the checkpoint so we can reuse
    # the original checkpoint dir, CSV, and TensorBoard run.
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location=device)
        if not (isinstance(resume_state, dict) and 'model' in resume_state and 'epoch' in resume_state):
            raise ValueError(
                "--resume expects a full training-state checkpoint produced by this trainer "
                "(must contain 'model' and 'epoch' keys). Got: {}".format(args.resume))
        timestamp   = resume_state.get('timestamp', datetime.now().strftime('%Y%m%d_%H%M%S'))
        start_epoch = resume_state['epoch'] + 1
        best_vloss  = resume_state.get('best_vloss', float("inf"))
        sd = resume_state['model']
        if any(k.startswith('_orig_mod.') for k in sd):
            sd = {k[len('_orig_mod.'):]: v for k, v in sd.items()}
        _bare(model).load_state_dict(sd)
        print("Resuming from {} at epoch {} (best val loss so far: {:.4f})".format(
            args.resume, start_epoch, best_vloss))
    else:
        timestamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
        start_epoch = 0
        best_vloss  = float("inf")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5)
    # All autocast paths now use bf16, which keeps fp32's exponent range
    # and does NOT require gradient scaling. GradScaler is kept here as a
    # no-op (enabled=False) so callers downstream that always invoke
    # scaler.scale/step/update don't have to special-case its absence.
    scaler    = torch.amp.GradScaler('cuda', enabled=False)
    if resume_state is not None:
        optimizer.load_state_dict(resume_state['optimizer'])
        scheduler.load_state_dict(resume_state['scheduler'])
        if resume_state.get('scaler') is not None:
            scaler.load_state_dict(resume_state['scaler'])
    tb_writer = SummaryWriter('runs/mud_{}_{}_{}'.format(model_tag, dataset_tag, timestamp))

    # CSV log (separate variable to avoid naming collision with SummaryWriter)
    csv_path = 'training_log_{}_{}_{}.csv'.format(model_tag, dataset_tag, timestamp)
    csv_header = [
        'Epoch', 'Train Loss', 'Val Loss',
        'Train STOI%', 'Val STOI%',
        'Train ESTOI%', 'Val ESTOI%',
        'Train PESQ-NB', 'Val PESQ-NB',
        'Train PESQ-WB', 'Val PESQ-WB',
        'Train HASPI%', 'Val HASPI%',
        'Train SI-SNR', 'Val SI-SNR',
    ]
    if resume_state is None or not os.path.exists(csv_path):
        with open(csv_path, mode='w', newline='') as f:
            csv.writer(f).writerow(csv_header)

    if args.voicebank:
        training_set   = MudNoise(VB_TR_DATA,  TRAIN_NOISE_DIR, task='vb_tr',  seed=42, max_len=8000,  verbose=False, n_ch=6)
        validation_set = MudNoise(VB_VAL_DATA, TRAIN_NOISE_DIR,  task='vb_val', seed=42, max_len=8000,  verbose=False, n_ch=6)
    else:
        training_set   = MudNoise(TR_DATA,  TRAIN_NOISE_DIR, task='tr',  seed=42, max_len=32000, verbose=False, n_ch=6)
        validation_set = MudNoise(VAL_DATA, TRAIN_NOISE_DIR,  task='val', seed=42, max_len=32000, verbose=False, n_ch=6)

    training_loader   = torch.utils.data.DataLoader(
        training_set,   batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=args.cuda,
        persistent_workers=args.num_workers > 0, worker_init_fn=worker_init_fn)
    validation_loader = torch.utils.data.DataLoader(
        validation_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=args.cuda,
        persistent_workers=args.num_workers > 0, worker_init_fn=worker_init_fn)

    checkpoint_dir = 'checkpoints_{}_{}_{}'.format(model_tag, dataset_tag, timestamp)
    os.makedirs(checkpoint_dir, exist_ok=True)

    if resume_state is None:
        print('\nNOISY BASELINE:')
        model.eval()
        noisy_baseline(validation_loader, args)

    def _save_full_state(path, epoch):
        torch.save({
            'model':       _bare(model).state_dict(),
            'optimizer':   optimizer.state_dict(),
            'scheduler':   scheduler.state_dict(),
            'scaler':      scaler.state_dict() if (args.use_amp) else None,
            'epoch':       epoch,
            'best_vloss':  best_vloss,
            'timestamp':   timestamp,
            'model_tag':   model_tag,
            'dataset_tag': dataset_tag,
        }, path)

    for epoch in range(start_epoch, args.num_epochs):
        print('\nEPOCH {}:'.format(epoch))

        model.train(True)
        (tr_loss, tr_stoi, tr_estoi, tr_pesq_nb,
         tr_pesq_wb, tr_haspi, tr_sisnr) = train(model, training_loader, optimizer, epoch, args, scaler=scaler)

        model.eval()
        (val_loss, val_stoi, val_estoi, val_pesq_nb,
         val_pesq_wb, val_haspi, val_sisnr) = test(model, validation_loader, epoch, args)

        # NaN/Inf guard: if anything from train or validation went non-finite
        # (typical fp16 divergence symptom), abort training instead of
        # silently producing garbage checkpoints for the rest of the run.
        # Single vectorised torch.isfinite call, no per-value transfer.
        _metric_names = ('tr_loss', 'tr_stoi', 'tr_estoi', 'tr_pesq_nb',
                         'tr_pesq_wb', 'tr_haspi', 'tr_sisnr',
                         'val_loss', 'val_stoi', 'val_estoi', 'val_pesq_nb',
                         'val_pesq_wb', 'val_haspi', 'val_sisnr')
        _metric_vals = torch.tensor([tr_loss, tr_stoi, tr_estoi, tr_pesq_nb,
                                     tr_pesq_wb, tr_haspi, tr_sisnr,
                                     val_loss, val_stoi, val_estoi, val_pesq_nb,
                                     val_pesq_wb, val_haspi, val_sisnr])
        _finite = torch.isfinite(_metric_vals)
        if not _finite.all():
            _bad = {n: v for n, v, ok in zip(_metric_names,
                                             _metric_vals.tolist(),
                                             _finite.tolist()) if not ok}
            print('Stopping training at epoch {}: non-finite metric(s) {}. '
                  'Last best checkpoint is preserved.'.format(epoch, _bad))
            break

        # TensorBoard
        tb_writer.add_scalars('Loss',    {'Train': tr_loss,    'Val': val_loss},    epoch)
        tb_writer.add_scalars('STOI%',   {'Train': tr_stoi,    'Val': val_stoi},    epoch)
        tb_writer.add_scalars('ESTOI%',  {'Train': tr_estoi,   'Val': val_estoi},   epoch)
        tb_writer.add_scalars('PESQ-NB', {'Train': tr_pesq_nb, 'Val': val_pesq_nb}, epoch)
        tb_writer.add_scalars('PESQ-WB', {'Train': tr_pesq_wb, 'Val': val_pesq_wb}, epoch)
        tb_writer.add_scalars('HASPI%',  {'Train': tr_haspi,   'Val': val_haspi},   epoch)
        tb_writer.add_scalars('SI-SNR',  {'Train': tr_sisnr,   'Val': val_sisnr},   epoch)
        tb_writer.flush()

        # CSV
        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                epoch + 1, tr_loss, val_loss,
                tr_stoi, val_stoi,
                tr_estoi, val_estoi,
                tr_pesq_nb, val_pesq_nb,
                tr_pesq_wb, val_pesq_wb,
                tr_haspi, val_haspi,
                tr_sisnr, val_sisnr,
            ])

        # Save best model (tracked by validation loss)
        if val_loss < best_vloss:
            best_vloss = val_loss
            best_path = os.path.join(checkpoint_dir, 'best_model_epoch_{}.pth'.format(epoch))
            _save_full_state(best_path, epoch)
            print('  -> Saved best model: {}'.format(best_path))

        # Periodic checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(checkpoint_dir, 'checkpoint_epoch_{}.pth'.format(epoch + 1))
            _save_full_state(ckpt_path, epoch)

        # Rolling "last" checkpoint, overwritten every epoch — pass this to --resume.
        _save_full_state(os.path.join(checkpoint_dir, 'train_state_last.pth'), epoch)

        scheduler.step(val_loss)
