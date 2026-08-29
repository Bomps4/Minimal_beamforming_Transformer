import os
import random
import time

import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

import h5py
import numpy as np
import gc
import soundfile as sf

from scipy.signal import resample_poly as resample
from scipy.io import wavfile
import librosa



def worker_init_fn(worker_id):
    """Re-seed numpy/random per worker so augmentation is not correlated."""
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def eval_worker_init_fn(worker_id):
    """Fixed per-worker seed for reproducible evaluation.

    With persistent_workers=True and shuffle=False, worker IDs are stable so
    worker i always owns the same batch indices.  Run 1 is fully reproducible
    (fresh process); runs 2..N naturally explore different noise realizations
    because the worker RNGs advance between DataLoader iterations.
    """
    seed = 42 + worker_id
    np.random.seed(seed)
    random.seed(seed)


def norm_power(sig):
    sig -= np.mean(sig, -1, keepdims=True)
    power = np.std(sig, -1, keepdims=True)
    sig /= power
    return sig


def envelope(x, frame_step=125, noise=0.0, compression=0.3):
    x = np.hstack([np.zeros((frame_step,)), x])

    low_pass = np.abs(x) ** compression
    low_pass = resample_poly(low_pass, 1, frame_step)

    return low_pass


def load_wav(filename, max_len=None, fsample=8000):
    old_fs, w = wavfile.read(filename)
    if len(w.shape) > 1:
        w = w[:, 0]  # only channel 0
    w = w.astype('float32')

    if max_len is not None:
        # f_ratio = old_fs / FSAMPLE
        # new_len = max_len * f_ratio
        if max_len < w.shape[0]:
            i = np.random.randint(0, len(w) - max_len - 1)
            w = w[i:i + max_len + 1]

    if old_fs != fsample:
        if old_fs > fsample:
            factor = old_fs // fsample
            w = resample(w, 1, factor)
        else:
            factor = fsample // old_fs
            w = resample(w, factor, 1)

    # return norm_power_wav(w)
    return true_SNR(w)


def true_SNR(sig):
    snr = np.random.rand() * 5. - 2.5
    # first I zero mean
    sig -= np.mean(sig)
    # unit power
    sig /= np.sqrt(np.mean(sig ** 2.)) + 1e-12
    factor = np.sqrt(10 ** (snr / 10.))
    sig *= factor
    if(np.isnan(np.sum(sig))):
        print("!!!nan in true SNR!!!")
    return sig


def unit_power(sig):
    sig -= np.mean(sig)
    # unit power
    sig /= np.sqrt(np.mean(sig ** 2.)) + 1e-12
    if(np.isnan(np.sum(sig))):
        print("!!!nan in unit power!!!")
    return sig


def norm_power_wav(sig):
    sig -= np.mean(sig)
    power = np.max(np.abs(sig))
    sig /= power + 1e-12
    if(np.isnan(np.sum(sig))):
        print("!!!nan in norm wav!!!")
    return sig


def pad_sequences(sequences, dtype='float32', padding='pre', truncating='pre', value=0.):
    max_len = np.max([len(item) for item in sequences])
    # (nb_samples, max_sample_length (samples shorter than this are padded with zeros at the end), input_dim)
    nb_samples = len(sequences)
    x = (np.ones((nb_samples, max_len)) * value).astype(dtype)
    mask = (np.ones((nb_samples, max_len)) * value).astype('bool')
    # Check for 2D Audio Histograms or 4D Videos

    # if len(sequences[0].shape) == 2:
    #     x = (np.ones((nb_samples, max_len, sequences[0].shape[1])) * value).astype(dtype)
    #     mask = (np.ones((nb_samples, max_len)) * value).astype('bool')
    # elif len(sequences[0].shape) == 4:
    #     x = (np.ones((nb_samples, max_len,
    #                   sequences[0].shape[1], sequences[0].shape[2], sequences[0].shape[3])) * value).astype(dtype)
    #     mask = (np.ones((nb_samples, max_len)) * value).astype('bool')
    # Loop through and pad
    for idx, s in enumerate(sequences):
        if truncating == 'pre':
            trunc = s[-max_len:]
        elif truncating == 'post':
            trunc = s[:max_len]
        if padding == 'post':
            x[idx, :len(trunc)] = trunc
            mask[idx, :len(trunc)] = 1
        elif padding == 'pre':
            x[idx, -len(trunc):] = trunc
            mask[idx, -len(trunc):] = 1
    return x, mask


def norm_mc_noise(x, noise, verbose, snr_choices=None):
    ret = np.zeros_like(x)
    all_noise = np.zeros_like(x)
    if snr_choices is not None:
        snr = float(np.random.choice(snr_choices))
    else:
        snr = np.random.rand() * 7.5 - 5.0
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
    else:
        return ret


class MudNoise(Dataset):
    def __init__(self, path, noisedir, task='tr', seed=42, max_len=32000, verbose=False, n_ch=6, sr=8000):
        super(MudNoise, self).__init__()

        random.seed(seed)
        np.random.seed(seed)
        self.sr = sr
        self.task = task
        self.max_len = max_len
        self.path = path  # h5 opened lazily per worker to support num_workers > 0

        # SNR choices: None → continuous U[-5, 2.5] dB (LibriSpeech)
        #              list → discrete uniform (VoiceBank)
        _VB_SNR = [0., 5., 10., 15.]
        _VB_SNR_Test = [2.5, 7.5, 12.5, 17.5]

        if task == 'tr':
            self._n_groups = 10
            self._group_prefix = 'tr'
            self.len = 20000
            self._snr_choices = _VB_SNR
        elif task == 'val':
            self._n_groups = 5
            self._group_prefix = 'val'
            self.len = 5000
            self._snr_choices = _VB_SNR
        elif task == 'test':
            self._n_groups = 1
            self._group_prefix = 'test'
            self.len = 800
            self._snr_choices = _VB_SNR_Test
        elif task == 'post_val':
            self._n_groups = 5
            self._group_prefix = 'post_val'
            self.len = 1000
            self._snr_choices = _VB_SNR
        # VoiceBank (exp2): 1-second clips, discrete SNR schedule
        elif task == 'vb_tr':
            self._n_groups = 3
            self._group_prefix = 'tr'
            self.len = 9000
            self._snr_choices = _VB_SNR
        elif task == 'vb_val':
            self._n_groups = 1
            self._group_prefix = 'val'
            self.len = 1000
            self._snr_choices = _VB_SNR
        elif task == 'vb_test':
            self._n_groups = 1
            self._group_prefix = 'test'
            self.len = 800
            self._snr_choices = _VB_SNR_Test
        else:
            raise ValueError('Unknown task: {}'.format(task))

        noises = []
        wav_files = sorted(f for f in os.listdir(noisedir) if 'wav' in f)
        for name in wav_files:
            s, _ = librosa.load(os.path.join(noisedir, name), sr=self.sr)
            noises.append(s / np.max(np.abs(s)))

        self.noises = noises
        self.verbose = verbose
        self.n_ch = n_ch

    def _get_groups(self):
        # Each DataLoader worker opens its own file handle on first access.
        if not hasattr(self, '_h5groups'):
            self._h5file = h5py.File(self.path, 'r')
            self._h5groups = [self._h5file['{}{}'.format(self._group_prefix, j)]
                              for j in range(self._n_groups)]
        return self._h5groups

    def __getitem__(self, index):
        divider = self.len // self._n_groups

        data = self._get_groups()
        subset = index // divider
        ii = index % divider
        s = data[subset]["{}".format(ii)][:self.n_ch, :self.max_len]
        while np.mean(np.abs(s[0])) == 0:
            index = np.random.choice(self.len)
            subset = index // divider
            ii = index % divider
            s = data[subset]["{}".format(ii)][:self.n_ch, :self.max_len]

        # Pad short clips to the minimum STFT window count expected by the
        # (NNTool-quantized) CNN, which was exported with n_frames=65 —
        # i.e. 8000 samples at hop=125. Variable-length test h5 can hold
        # clips a hair under that; without padding the STFT would produce
        # fewer frames than the network expects.
        _MIN_LEN = 8000
        if s.shape[1] < _MIN_LEN:
            s = np.concatenate(
                [s, np.zeros((s.shape[0], _MIN_LEN - s.shape[1]), dtype=s.dtype)],
                axis=1,
            )

        s /= np.max(np.abs(s)) + 1e-15
        idx_noise = np.random.choice(range(len(self.noises)))
        #print("Index", idx_noise)
        # offset = np.random.choice(range(len(self.noises[idx_noise]) - s.shape[1] - 1))
        #
        offset = np.random.randint(10, len(self.noises[idx_noise]) - s.shape[1] - 1)
        mix = norm_mc_noise(s, self.noises[idx_noise][offset:offset + s.shape[1]],
                            self.verbose, snr_choices=self._snr_choices)

        if self.verbose:
            mix, n = mix

        mix_tensor = torch.from_numpy(mix.astype('float32'))
        s1_tensor = torch.from_numpy(s.astype('float32'))
        
        if self.verbose:
            return mix_tensor, s1_tensor, n
        else:
            return mix_tensor, s1_tensor

    def __len__(self):
        return self.len
