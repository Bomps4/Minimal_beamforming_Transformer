# Multi-mic speech enhancement — minimal code

Beamforming (CNN + Transformer + MVDR) and single-channel Conv-TasNet
baselines, trained/evaluated on the same multi-mic dataset.

## Files

| file | role |
|---|---|
| `trainer.py` | entry point: model selection, training loop, eval mode |
| `train_test.py` | train/test/eval loops, losses, metrics (STOI, PESQ, SI-SNR, HASPI) |
| `data_utils.py` | `MudNoise` dataset (HDF5 clips + DEMAND noise mixing) |
| `Mudv4_transformer.py` | `Mudv4` (CNN+Transformer+MVDR), `MudCNNOnly`, `MudTransformerOnly` |
| `Conv_TasNet.py` | `ConvTasNet` (waveform) and `ConvTasNetSTFT` (STFT gain-mask) baselines |
| `convtasnet_loss.py` | SI-SNR and L1 + multi-resolution STFT losses |
| `sdr.py` | scale-invariant SDR |
| `export_onnx.py` | export the CNN mask estimator to ONNX *(optional)* |
| `deployment_accuracy_parallel_delay.py` | GAP9 deployment simulator *(optional, needs nntool)* |

## Setup

```bash
pip install torch numpy scipy h5py librosa soundfile \
            pystoi pesq torchmetrics tensorboard tqdm joblib
# HASPI metric (only needed with --haspi)
pip install pyclarity
```

## Dataset

Not included. Set the paths at the top of `trainer.py` (training / validation /
evaluation sets and the noise directories):

```python
VB_TR_DATA / VB_VAL_DATA / VB_TEST_DATA   # VoiceBank HDF5 (--voicebank)
TR_DATA / VAL_DATA / TEST_DATA            # LibriSpeech HDF5 (default)
TRAIN_NOISE_DIR / TEST_NOISE_DIR          # DEMAND noise .wav dirs
```

Each HDF5 holds groups of `(n_mic, samples)` clips; `MudNoise` mixes in a
random DEMAND noise at an SNR drawn from {2.5, 7.5, 12.5, 17.5} dB and
returns `(noisy, clean)`, both `(n_mic, T)`. Mic 0 is the reference.

## Training

```bash
# full model: CNN + Transformer + MVDR (6-mic beamformer)
python trainer.py --cuda --voicebank --num_epochs 100 --batch_size 4 --lr 1e-4

# ablations
python trainer.py --cuda --voicebank --cnn_only          # CNN mask + MVDR
python trainer.py --cuda --voicebank --transformer_only  # Transformer only

# single-channel baselines (mic 0 in, one signal out)
python trainer.py --cuda --voicebank --convtasnet_stft \
    --num_epochs 200 --batch_size 64 --lr 3e-4     # STFT gain-mask (StreamEase)
python trainer.py --cuda --voicebank --convtasnet   # waveform Conv-TasNet
```

Useful flags: `--num_workers N`, `--resume <ckpt>`, `--amp_transformer`,
`--cnn_weights <ckpt>` (load + freeze the CNN, train only the Transformer).

Outputs: `checkpoints_<tag>_<dataset>_<timestamp>/` (best + periodic +
`train_state_last.pth`), a `training_log_*.csv`, and TensorBoard in `runs/`.

## Evaluation

```bash
python trainer.py --cuda --voicebank --eval \
    --model_path checkpoints_<...>/best_model_epoch_<N>.pth --n_eval_runs 1
```

Add the same model flag used for training (`--convtasnet_stft`, `--cnn_only`, …).
Prints a noisy baseline and the enhanced metrics; `--n_eval_runs > 1` reports
mean±std. `--simulate_delay` evaluates with a stale CNN mask (full model only).

Note: the printed **`SDR` column is `-loss`**. For the Conv-TasNet variants the
loss is the positive L1+STFT distance, so that column reads negative — judge
quality from the SI-SNR / PESQ / STOI columns.

## Deployment (needs the `nntool` from Greenwaves)

```bash
python export_onnx.py --model cnn_only --checkpoint <ckpt> --output cnn.onnx
python deployment_accuracy_parallel_delay.py --action collect-stats \
    --cnn_onnx cnn.onnx --calibration_dir <dir> --out_pkl stats.pkl --zero_tf
python deployment_accuracy_parallel_delay.py --transformer_ckpt <ckpt> \
    --cnn_onnx cnn.onnx --cnn_stats_pkl stats.pkl --cnn_delay_hops 1
```

Simulates the GAP9 pipeline: NNTool-quantized CNN, reduced-precision
Transformer (`--tf_dtype fp32|fp16|bf16`), fp32 MVDR/beamforming.
`--cnn_delay_hops N` refreshes the MVDR weights every N hops (`-1` = compute
once and hold); `--zero_tf` / `--transformer_only` isolate either branch.
