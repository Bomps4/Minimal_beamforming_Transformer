import time
import soundfile as sf
import torch
import numpy as np
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F

def my_istft(stft, hop_length, cuda=False, center=True):
    # B, F, T
    if  torch.onnx.is_in_onnx_export():
        batch_size = 1
        n_fft = 512
        n_frames = 257
        F = 257
    else:  
        batch_size = stft.shape[0]
        n_fft = 2 * (stft.shape[1] - 1)
        n_frames = stft.shape[2]
        F = stft.shape[1]

    ifft_window = torch.hann_window(n_fft)
    if cuda:
        ifft_window = ifft_window.cuda()
    win_length = n_fft

    if hop_length is None:
        hop_length = int(win_length // 4)

    expected_signal_len = n_fft + hop_length * (n_frames - 1)

    y = torch.zeros(batch_size, expected_signal_len, dtype=torch.float32)
    if cuda:
        y = y.cuda()
    ifft_window_sum = torch.zeros(batch_size, expected_signal_len, dtype=torch.float32)
    if cuda:
        ifft_window_sum = ifft_window_sum.cuda()
    ifft_window_square = ifft_window * ifft_window
    
    for i in range(n_frames):
        sample = i * hop_length
        spec = stft[:, :, i] # [B,F,2]
        #spec_complex = torch.cat((spec, spec.flip(dims=[1])[:, 1:, :]), dim=1)
        #----------------------------------------------------------------------

        spec_complex = torch.view_as_complex(spec.float())
        y_tmp = torch.fft.irfft(spec_complex, n=n_fft, dim=1)

        #y_tmp = torch.irfft(spec, signal_ndim=1, signal_sizes=(n_fft,))
        if cuda:
            y_tmp = y_tmp.cuda()

        y[:, sample:(sample + n_fft)] = y[:, sample:(sample + n_fft)] + y_tmp
        ifft_window_sum[:, sample:(sample + n_fft)] += ifft_window_square

    # center=True STFT reflect-pads the input by n_fft//2 on each side, so
    # the OLA reconstruction must crop that padding back off to realign
    # output sample t with input sample t. center=False applies NO input
    # padding (frame i = input[i*hop : i*hop+n_fft]), so the OLA already
    # starts at sample 0 — cropping would introduce a n_fft//2 shift and
    # wreck the alignment with the clean/noisy reference. Either way the
    # /2 normalises the ~75%-overlap Hann COLA sum.
    if center:
        y = y[:, int(n_fft // 2):-int(n_fft // 2)] / 2
    else:
        y = y / 2

    return y

def trace(x, dim1=-1, dim2=-2, keepdim=True):
    #x.shape = (2, 257, 2, 6, 6)
    if x.shape[dim1] != x.shape[dim2]:
        raise ValueError("Matrix should be square")
    n = len(x.shape) - 2
    ones = torch.eye(x.shape[dim1])[(None,) * n]  # [..., dim1, dim2]
    if x.is_cuda:
        ones = ones.cuda()
    filt = ones * x
    return filt.sum((dim1, dim2), keepdim=keepdim)


def condition_covariance(x, gamma):
    """see https://stt.msu.edu/users/mauryaas/Ashwini_JPEN.pdf (2.3)"""
    #scale = gamma * trace_1(x, keepdim=True) / x.shape[-1]  # [...]
    scale = gamma * trace(x, keepdim=True) / x.shape[-1]  # [...]
    if torch.onnx.is_in_onnx_export():
        n=3
        x_shape_meno1 = 6
        eye = torch.eye(x_shape_meno1)[(None,) * n]
    else: 
        n = len(x.shape) - 2
        #print("Condition covariance. len(x.shape): {}, n: {}, x.shape[-1]: {}".format(len(x.shape), n, x.shape[-1]))
        eye = torch.eye(x.shape[-1])[(None,) * n]
    if x.is_cuda:
        eye = eye.cuda()
    scaled_eye = (eye * scale)
    return (x + scaled_eye) / (1 + gamma)


def einsum(a, b, s='...dt,...et->...de'):
    return torch.einsum(s, a, b)


def complex_psd(x, mask, normalize=True, condition=True, eps=1e-15):
    # x: (B, M, 2, F, T)
    masked = x * mask  # (B, M, 2, F, L)
    #print("masked shape", masked.shape)
    a = masked[:, :, 0].unsqueeze(2)  # re x
    b = masked[:, :, 1].unsqueeze(2)  # im x


    # print(a.shape)
    # print(b.shape)
    # print(x.shape)
    # input()

    c = x[:, :, 0].unsqueeze(2)
    d = x[:, :, 1].unsqueeze(2) * (-1)  # im y has been conjugated

    real = einsum(a, c) - einsum(b, d)
    imag = einsum(a, d) + einsum(b, c)

    psd = torch.cat([real, imag], 2)

    if normalize:
        normalization = mask.sum(-1).unsqueeze(-1)
        psd /= normalization + eps

    return psd       

def complex_psd_no_mask(x, masked,mask, normalize=True, condition=True, eps=1e-15):
    # x: (B, M, 2, F, T)
    
    #print("masked shape", masked.shape)
    a = masked[:, :, 0].unsqueeze(2)  # re x
    b = masked[:, :, 1].unsqueeze(2)  # im x


    # print(a.shape)
    # print(b.shape)
    # print(x.shape)
    # input()

    c = x[:, :, 0].unsqueeze(2)
    d = x[:, :, 1].unsqueeze(2) * (-1)  # im y has been conjugated

    real = einsum(a, c) - einsum(b, d)
    imag = einsum(a, d) + einsum(b, c)

    psd = torch.cat([real, imag], 2)

    if normalize:
        normalization = mask.sum(-1).unsqueeze(-1)
        psd /= normalization + eps

    return psd    


class tLN(nn.Module):
    def __init__(self, dimension, eps=1e-8, trainable=True):
        super(tLN, self).__init__()

        self.eps = eps
        if trainable:
            self.gain = nn.Parameter(torch.ones(1, dimension, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, dimension, 1, 1))
        else:
            self.gain = Variable(torch.ones(1, dimension, 1, 1), requires_grad=False)
            self.bias = Variable(torch.zeros(1, dimension, 1, 1), requires_grad=False)

    def forward(self, inp):
        # input size: (Batch, Ch, Freq, Time)

        batch_size = inp.size(0)
        mean = torch.mean(inp, 3, keepdim=True) 
        # std = torch.sqrt(torch.var(inp, 3, keepdim=True) + self.eps)
        std = torch.sqrt(torch.mean((inp - mean) ** 2 + self.eps, 3, keepdim=True))

        x = (inp - mean) / std
        return x * self.gain.expand_as(x).type(x.type()) + self.bias.expand_as(x).type(x.type())

class CausalConv2d(torch.nn.Conv2d):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=(1, 1),
                 dilation=(1, 1),
                 groups=1,
                 bias=True):
        _pad = (int(np.log2((kernel_size[1] - 1) / 2)))
        padding_2 = int(2 ** (np.log2(dilation[1]) + _pad))
        self.__padding = ((kernel_size[0] - 1) * dilation[0], padding_2)

        super(CausalConv2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=self.__padding,
            dilation=dilation,
            groups=groups,
            bias=bias)

    def forward(self, input):
        result = super(CausalConv2d, self).forward(input)
        if self.__padding[0] != 0:
            result = result[:, :, :-self.__padding[0]]
            return result
        return result

class DepthConv2dv2(nn.Module):
    def __init__(self, input_channel, hidden_channel, kernel,
                 dilation=(1, 1), stride=(1, 1), padding=(0, 0), causal=False):
        super(DepthConv2dv2, self).__init__()

        self.padding = padding

        if causal:
            self.conv1d = CausalConv2d(input_channel, hidden_channel, kernel,
                                       stride=stride,
                                       dilation=dilation)
        else:
            self.conv1d = nn.Conv2d(input_channel, hidden_channel, kernel,
                                    stride=stride, padding=self.padding,
                                    dilation=dilation)

        self.nonlinearity1 = nn.PReLU()

        self.reg1 = tLN(hidden_channel)

    def forward(self, input):
        output = self.reg1(self.nonlinearity1(self.conv1d(input)))

        return output


class Transformer(nn.Module):
    def __init__(self, freq_bins=257, d_model=780, dropout=0.1, n_ch=6):
        super().__init__()
        self.freq_bins = freq_bins
        self.d_model = d_model
        self.dropout = dropout
        self.M = n_ch
        self.num_heads = 2 * n_ch  # one head per (mic, component) pair
        self.L = d_model // (2 * self.M)
        self.Conv1d = nn.Conv1d(in_channels=d_model,out_channels=d_model, kernel_size=3, padding=1)
        self.BatchNorm1 = nn.BatchNorm1d(d_model)

        self.keys = nn.Linear(d_model, d_model, bias=False) 
        self.queries = nn.Linear(d_model, d_model, bias=False)
        self.values = nn.Linear(d_model, d_model, bias=False)
        
        self.Multihead_Attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=self.num_heads, dropout=dropout, batch_first=True)


        self.Feed_Forward = nn.Sequential(
            nn.Linear(self.L, self.L),
            nn.ReLU(),
            nn.Linear(self.L, 1),
            nn.Dropout(dropout)
        )


    def forward(self, x):
        # x shape: (batch_size, seq_length, freq_bins)
        #B, Seq, F = x.shape  # d_model = 2*6*65 = 780
        B, DM, freq = x.shape
        x = self.Conv1d(x) # (batch, d_model, seq_len)
        x = F.relu(x)
        x = x.permute(0, 2, 1) # (batch, seq_len, d_model)

        # Multi-head Attention
        Q = self.queries(x)
        K = self.keys(x)
        V = self.values(x)
        attn_output, _ = self.Multihead_Attention(Q, K, V)

        x = (x + attn_output).permute(0,2,1)  # Residual connection

        x = self.BatchNorm1(x) # (batch, seq_len, d_model)

        x = x.permute(0, 2, 1)  # (B, d_model, seq_len)

        x = x.view(B, freq, self.M, 2, self.L)   # (B, F, M, 2, L)
        # Feed Forward: cambia le dimensioni rendendole B,F,M,2,L e poi applicagli il layer lineare
        x = self.Feed_Forward(x)

        return x

class Mudv4(nn.Module):
    def __init__(self, n_fft=512, hop=125, bn_ch=16, kernel=(3, 3), causal=True, layers=4,
                 stacks=2, verbose=True, transformer_n_ch=6):
        super(Mudv4, self).__init__()
        if verbose:
            print("NFFT IS: {}".format(n_fft))
        self.n_fft = (n_fft // 2 + 1)
        self.FFT = n_fft
        self.HOP = hop
        self.BN_channel = bn_ch
        self.kernel = kernel
        self.conv_pad = (int(np.log2((self.kernel[0] - 1) / 2)), int(np.log2((self.kernel[1] - 1) / 2)))

        self.enc_LN = tLN(2)
        self.BN = nn.Conv2d(2, self.BN_channel, (1, 1))

        self.layer = layers
        self.stack = stacks



        self.receptive_field_time = 0
        self.receptive_field_freq = 0
        self.conv = nn.ModuleList([])
        for s in range(self.stack):
            for i in range(self.layer):
                self.conv.append(DepthConv2dv2(self.BN_channel, self.BN_channel,
                                             self.kernel, dilation=(2 ** i, 2 ** i), causal=causal,
                                             padding=(2 ** (i + self.conv_pad[0]), 2 ** (i + self.conv_pad[1]))))
                if s == 0 and i == 0:
                    self.receptive_field_time += self.kernel[0]
                    self.receptive_field_freq += self.kernel[1]
                else:
                    self.receptive_field_time += (self.kernel[0] - 1) * 2 ** i
                    self.receptive_field_freq += (self.kernel[1] - 1) * 2 ** i

        if verbose:
            print('Receptive field TIME: {:1d} samples.'.format(self.receptive_field_time))
            print('Receptive field FREQ: {:1d} samples.'.format(self.receptive_field_freq))
            print("Hop lenght: ",self.HOP)

        self.M = 6                       # microfoni (MVDR always uses all 6)
        self.transformer_n_ch = transformer_n_ch
        self.window_size = 2             # frames per Transformer window (same weights shared)
        d_model = 2 * transformer_n_ch * self.window_size
        self.tf = Transformer(freq_bins=self.n_fft, d_model=d_model, dropout=0.1, n_ch=transformer_n_ch)

        # When True, the self.tf(...) call is wrapped in bf16 autocast while
        # the rest of the model (STFT, CNN, MVDR solve, iSTFT) stays in fp32.
        # bf16 keeps fp32's exponent range, so no GradScaler is needed.
        self.amp_transformer = False
        

        self.reshape_speech = nn.Sequential(nn.Conv2d(self.BN_channel, 1, (1, 1)), nn.Sigmoid())

        self.cnn_frozen = False
        self.eps = 1e-8

    # Modules that make up the CNN mask-estimator sub-network. Used to
    # selectively load and freeze the CNN when fine-tuning the Transformer
    # on top of a pretrained CNN (e.g. from a MudCNNOnly checkpoint).
    CNN_PREFIXES = ('enc_LN.', 'BN.', 'conv.', 'reshape_speech.')

    def load_cnn_weights(self, path, map_location=None):
        """Load only the CNN sub-network weights from a checkpoint.

        Lenient loader. For every CNN key expected by the current model
        (i.e. starting with one of CNN_PREFIXES):
          1. Try the exact key in the checkpoint.
          2. If absent, strip the CNN prefix and look up the bare suffix in
             the checkpoint — older checkpoints saved before the current
             prefix layout existed are stored without that leading module
             name. When found, the prefix is re-attached when writing the
             tensor into the model's state dict.
        Any expected CNN key that still cannot be matched is reported as a
        warning and keeps its current initialisation (no exception raised).
        Accepts a plain state dict or a full-state checkpoint (dict with
        'model' key), and strips the '_orig_mod.' prefix left by
        torch.compile. Returns the list of (model-side) keys that were
        actually loaded.
        """
        blob = torch.load(path, map_location=map_location)
        if isinstance(blob, dict) and 'model' in blob and isinstance(blob['model'], dict) \
           and not all(isinstance(v, torch.Tensor) for v in blob.values()):
            sd = blob['model']
        else:
            sd = blob
        if any(k.startswith('_orig_mod.') for k in sd):
            sd = {k[len('_orig_mod.'):]: v for k, v in sd.items()}

        own = self.state_dict()
        cnn_keys = [k for k in own if k.startswith(self.CNN_PREFIXES)]

        cnn_sd = {}
        for k in cnn_keys:
            if k in sd and sd[k].shape == own[k].shape:
                cnn_sd[k] = sd[k]
                continue
            # Fallback: the checkpoint may not carry the CNN module prefix
            # at the start of the key. Look the bare suffix up and re-attach
            # the prefix when writing into the model's state dict.
            for prefix in self.CNN_PREFIXES:
                if k.startswith(prefix):
                    bare = k[len(prefix):]
                    if bare in sd and sd[bare].shape == own[k].shape:
                        cnn_sd[k] = sd[bare]
                    break

        missing = [k for k in cnn_keys if k not in cnn_sd]
        if missing:
            print("Warning: {} CNN keys not found in checkpoint, "
                  "keeping current init: {}".format(len(missing), missing))
        own.update(cnn_sd)
        self.load_state_dict(own)
        return list(cnn_sd.keys())

    def freeze_cnn(self):
        """Freeze the CNN sub-network parameters (requires_grad=False)."""
        for m in (self.enc_LN, self.BN, self.conv, self.reshape_speech):
            for p in m.parameters():
                p.requires_grad = False
        self.cnn_frozen = True



    def forward(self, x):

        if torch.onnx.is_in_onnx_export():
            # During ONNX export the input is the reference-mic STFT shaped
            # (F, L, 2); reshape to (1, 2, F, L) for the CNN. STFT/MVDR/
            # Transformer/iSTFT all live on the host so we only export the
            # CNN mask estimator.
            x_stft = x.permute(2, 0, 1).unsqueeze(0)

        if not torch.onnx.is_in_onnx_export():

            # x = (B, M, T)
            _x = x[:, 0]  # (B, T)

            batch_size = x.shape[0]
            n_mic = x.shape[1]

            win = torch.hann_window(self.FFT)

            if _x.is_cuda:
                win = win.cuda()

            all_mics = x.view(batch_size * n_mic, -1)  # (BxM, T)
            all_mics_stft = torch.stft(all_mics, self.FFT, self.HOP,
                                        window=win, return_complex=False)  # (BxM, F, L, 2)

            all_mics_stft = all_mics_stft.contiguous().view(
                batch_size, n_mic, all_mics_stft.shape[1],
                all_mics_stft.shape[2], 2)  # (B, M, F, L, 2)

            x_stft = all_mics_stft[:, 0]                 # (B, F, L, 2)
            x_stft = x_stft.permute(0, 3, 1, 2)          # (B, 2, F, L)


        feat = self.BN(self.enc_LN(x_stft))  # (B, BN, F, L)
        # mask estimation

        this_input = feat
        skip_connection = 0.
        for i in range(len(self.conv)):
            this_output = self.conv[i](this_input)
            skip_connection = skip_connection + this_output
            this_input = this_input + this_output

        mask_speech = self.reshape_speech(skip_connection).permute(0, 2, 1, 3).unsqueeze(2)  # B, F, 1, 1, T
        mask_noise = 1. - mask_speech

        if torch.onnx.is_in_onnx_export():
            return mask_speech, mask_noise


        observation = all_mics_stft.permute(0, 2, 4, 1, 3)  # (B, F, 2, M, L)
        # calculate psds
        psd_noise = complex_psd(observation, mask_noise, normalize=False)  # (B, F, 2, M, M)
        psd_speech = complex_psd(observation, mask_speech, condition=True)  # (B, F, 2, M, M)

        psd_noise_cond = condition_covariance(psd_noise, 1e-6)
        psd_noise_norm = psd_noise_cond / trace(psd_noise_cond, dim1=-1, dim2=-2, keepdim=True)[:, :, 0].unsqueeze(2)

        # calculate weights
        # speech A
        # speech A
        # noise B
        re_a = psd_speech[:, :, 0]
        im_a = psd_speech[:, :, 1]
        re_b = psd_noise_norm[:, :, 0]
        im_b = psd_noise_norm[:, :, 1]

        a = torch.cat([torch.cat([re_a, -im_a], -1), torch.cat([im_a, re_a], -1)], -2)
        b = torch.cat([torch.cat([re_b, -im_b], -1), torch.cat([im_b, re_b], -1)], -2)
        a = a.float()
        b = b.float()

        # mat_batch = a[0,:,:,:]
        # print("mat_batch shape", mat_batch.shape)
        # for i in range(mat_batch.shape[0]):
        #     matrix = mat_batch[i]  # matrix ha shape (12, 12)
        #     rank = torch.linalg.matrix_rank(matrix).item()
        #     if rank < 12:
        #         print(f"Matrice {i} è singolare")
        #         print("Matrice singolare:", matrix)
        #         found_singular = True
        #         break
        eps = 1e-6
        eye = torch.eye(a.size(-1), device=a.device).expand_as(a)
        a_reg = (a + (eps*trace(a) * eye))/(1 + eps)

        try:
            h = torch.linalg.solve(a_reg, b)  # (B, F, 2, M, M)
        except RuntimeError:
            print("Singular matrix encountered during torch.linalg.solve")    # aggiunto per risolvere singolarità matrice
            h = torch.linalg.lstsq(a_reg, b).solution                                                
        #h = torch.linalg.solve(a, b)  # (B, F, 2, M, M)

        trace_h = trace(h, keepdim=True)  # (B, F, 2, 1, 1)
        h_norm = h / trace_h  # (B, F, 2, M, M)

        
        h_re, h_im = h_norm[..., :n_mic, 0], h_norm[..., n_mic:, 0]

        # Causal sliding-window Transformer: pad (ws-1) zero frames at the
        # START of the time dim, then unfold with kernel=ws, step=1. Frame
        # t now sees only frames (t-ws+1, ..., t) — never future. With
        # ws=2 this means frame 0 sees (zero, frame 0) and frame t sees
        # (frame t-1, frame t). n_win = L_total (one window per output
        # frame); the Transformer's Feed_Forward(L→1) collapses the
        # in-window ws axis to a single weight per (B, F, M, frame).
        n_tf    = self.transformer_n_ch
        ws      = self.window_size
        F_dim   = all_mics_stft.shape[2]
        L_total = all_mics_stft.shape[3]

        tf_mics = all_mics_stft[:, :n_tf].contiguous()           # (B, n_tf, F, L_total, 2)
        # pad order is (last-dim, ..., dim3): pad ws-1 at the start of time
        tf_mics = F.pad(tf_mics, (0, 0, ws - 1, 0))              # (B, n_tf, F, L_total+ws-1, 2)
        tf_mics = tf_mics.unfold(dimension=3, size=ws, step=1)   # (B, n_tf, F, L_total, 2, ws)
        # Reorder for the Transformer: d_model = 2 * n_tf * ws with
        # (complex, n_tf, ws) ordering and ws as the innermost axis.
        tf_mics = tf_mics.permute(0, 3, 4, 1, 5, 2)              # (B, L_total, 2, n_tf, ws, F)
        tf_in   = tf_mics.reshape(batch_size * L_total, 2 * n_tf * ws, F_dim)

        with torch.amp.autocast('cuda', enabled=self.amp_transformer, dtype=torch.bfloat16):
            tf_out = self.tf(tf_in)                              # (B*L_total, F, n_tf, 2, 1)
        tf_out = tf_out.float()
        tf_out = tf_out.squeeze(-1).reshape(batch_size, L_total, F_dim, n_tf, 2)
        tf_out = tf_out.permute(0, 2, 3, 4, 1)                   # (B, F, n_tf, 2, L_total)
        real_tf = tf_out[:, :, :, 0, :]                           # (B, F, n_tf, L_total)
        imag_tf = tf_out[:, :, :, 1, :]

        # Repeat correction to cover all M mics if n_tf < M
        if n_tf < self.M:
            factor = (self.M + n_tf - 1) // n_tf
            real_tf = real_tf.repeat(1, 1, factor, 1)[:, :, :self.M, :]
            imag_tf = imag_tf.repeat(1, 1, factor, 1)[:, :, :self.M, :]

        # MVDR weight (B,F,M) + per-frame Transformer correction (B,F,M,L_total)
        a_w = h_re.unsqueeze(-1) + real_tf                        # (B, F, M, L_total)
        b_w = -(h_im.unsqueeze(-1) + imag_tf)

        # L2-normalise the combined complex filter across the mic dim at
        # every (B, F, t), so ||w||^2 = sum_m (a_w[m]^2 + b_w[m]^2) = 1.
        # SI-SDR is scale-invariant → without this anchor either the MVDR
        # base or the Transformer correction (or both, in opposite
        # directions) can drift unchecked, and frozen-CNN runs in
        # particular collapse because the Transformer is the only knob
        # left and the loss does not penalise its magnitude. Applied
        # unconditionally (also stabilises joint training).
        w_l2 = torch.sqrt(
            a_w.pow(2).sum(dim=2, keepdim=True)
            + b_w.pow(2).sum(dim=2, keepdim=True)
            + self.eps
        )
        a_w = a_w / w_l2
        b_w = b_w / w_l2

        # Per-frame beamforming (one weight per output frame, no broadcast).
        c = observation[:, :, 0].permute(0, 2, 1, 3).contiguous()  # (B, M, F, L_total)
        d = observation[:, :, 1].permute(0, 2, 1, 3).contiguous()

        real = torch.einsum('bfmt,bmft->bft', a_w, c) - torch.einsum('bfmt,bmft->bft', b_w, d)
        imag = torch.einsum('bfmt,bmft->bft', a_w, d) + torch.einsum('bfmt,bmft->bft', b_w, c)

        filtered = torch.cat([real.unsqueeze(-1), imag.unsqueeze(-1)], -1)  # (B, F, L_total, 2)
        with torch.amp.autocast('cuda', enabled=False):
            output = my_istft(filtered, hop_length=self.HOP, cuda=filtered.is_cuda)  # (B, T)

        return output

    def forward_with_delay(self, x, cnn_update_ms=300, sr=8000):
        """Simulate streaming with CNN latency = cnn_update_ms.

        Delay = cnn_update_frames hops = cnn_update_frames * HOP samples.
        Block b uses the mask from block b-1; block 0 cold-starts at frame 0.
        Returns (output, delay_samples) so the caller can crop the cold-start
        region from the enhanced signal and its reference before computing metrics.
        """
        cnn_update_frames = max(1, int(cnn_update_ms / 1000 * sr / self.HOP))

        B, M, T = x.shape
        device = x.device

        win = torch.hann_window(self.FFT).to(device)
        all_mics = x.view(B * M, -1)
        all_mics_stft = torch.stft(all_mics, self.FFT, self.HOP, window=win, return_complex=False)
        all_mics_stft = all_mics_stft.view(B, M, all_mics_stft.shape[1], all_mics_stft.shape[2], 2)

        L = all_mics_stft.shape[3]
        F_dim = all_mics_stft.shape[2]
        observation = all_mics_stft.permute(0, 2, 4, 1, 3)  # (B, F_dim, 2, M, L)

        # Run CNN to get per-frame speech mask
        x_stft_perm = all_mics_stft[:, 0].permute(0, 3, 1, 2)  # (B, 2, F, L)
        feat = self.BN(self.enc_LN(x_stft_perm))
        this_input = feat
        skip_connection = 0.
        for i in range(len(self.conv)):
            this_output = self.conv[i](this_input)
            skip_connection = skip_connection + this_output
            this_input = this_input + this_output
        mask_speech_full = self.reshape_speech(skip_connection).squeeze(1)  # (B, F, L)

        # Block b uses the mask from block b-1 (one block = cnn_update_frames hops of delay).
        # Block 0 cold-starts at frame 0 (no prior reference available).
        n_blocks = (L + cnn_update_frames - 1) // cnn_update_frames
        mask_delayed = torch.empty_like(mask_speech_full)
        for b in range(n_blocks):
            t0 = b * cnn_update_frames
            t1 = min(t0 + cnn_update_frames, L)
            ref_frame = 0 if b == 0 else min((b - 1) * cnn_update_frames, L - 1)
            mask_delayed[:, :, t0:t1] = mask_speech_full[:, :, ref_frame:ref_frame + 1].expand(-1, -1, t1 - t0)

        # Reshape delayed mask for PSD computation: (B, F, 1, 1, L)
        mask_speech = mask_delayed.unsqueeze(1).permute(0, 2, 1, 3).unsqueeze(2)
        mask_noise = 1.0 - mask_speech

        psd_noise = complex_psd(observation, mask_noise, normalize=False)
        psd_speech = complex_psd(observation, mask_speech, condition=True)

        psd_noise_cond = condition_covariance(psd_noise, 1e-6)
        psd_noise_norm = psd_noise_cond / trace(psd_noise_cond, dim1=-1, dim2=-2, keepdim=True)[:, :, 0].unsqueeze(2)

        re_a = psd_speech[:, :, 0]
        im_a = psd_speech[:, :, 1]
        re_b = psd_noise_norm[:, :, 0]
        im_b = psd_noise_norm[:, :, 1]

        a = torch.cat([torch.cat([re_a, -im_a], -1), torch.cat([im_a, re_a], -1)], -2).float()
        b = torch.cat([torch.cat([re_b, -im_b], -1), torch.cat([im_b, re_b], -1)], -2).float()

        eps = 1e-6
        eye = torch.eye(a.size(-1), device=device).expand_as(a)
        a_reg = (a + eps * trace(a) * eye) / (1 + eps)

        try:
            h = torch.linalg.solve(a_reg, b)
        except RuntimeError:
            h = torch.linalg.lstsq(a_reg, b).solution

        trace_h = trace(h, keepdim=True)
        h_norm = h / trace_h
        h_re = h_norm[..., :M, 0]
        h_im = h_norm[..., M:, 0]

        # Windowed Transformer (fast path – no delay)
        n_tf = self.transformer_n_ch
        ws = self.window_size
        L_total = L
        n_win = (L_total + ws - 1) // ws
        L_pad = n_win * ws

        tf_mics = all_mics_stft[:, :n_tf].contiguous()  # (B, n_tf, F_dim, L, 2)
        if L_pad > L_total:
            tf_mics = torch.nn.functional.pad(tf_mics, (0, 0, 0, L_pad - L_total))

        tf_mics = tf_mics.reshape(B, n_tf, F_dim, n_win, ws, 2)
        tf_mics = tf_mics.permute(0, 3, 5, 1, 4, 2)           # (B, n_win, 2, n_tf, ws, F_dim)
        tf_in = tf_mics.reshape(B * n_win, 2 * n_tf * ws, F_dim)

        with torch.amp.autocast('cuda', enabled=self.amp_transformer, dtype=torch.bfloat16):
            tf_out = self.tf(tf_in)                            # (B*n_win, F_dim, n_tf, 2, 1)
        tf_out = tf_out.float()
        tf_out = tf_out.squeeze(-1).reshape(B, n_win, F_dim, n_tf, 2)
        tf_out = tf_out.permute(0, 2, 3, 4, 1)                # (B, F_dim, n_tf, 2, n_win)
        real_tf = tf_out[:, :, :, 0, :]                        # (B, F_dim, n_tf, n_win)
        imag_tf = tf_out[:, :, :, 1, :]

        if n_tf < M:
            factor = (M + n_tf - 1) // n_tf
            real_tf = real_tf.repeat(1, 1, factor, 1)[:, :, :M, :]
            imag_tf = imag_tf.repeat(1, 1, factor, 1)[:, :, :M, :]

        a_w = h_re.unsqueeze(-1) + real_tf   # (B, F_dim, M, n_win)
        b_w = -(h_im.unsqueeze(-1) + imag_tf)

        c = observation[:, :, 0].permute(0, 2, 1, 3).contiguous()  # (B, M, F_dim, L)
        d = observation[:, :, 1].permute(0, 2, 1, 3).contiguous()
        if L_pad > L_total:
            c = torch.nn.functional.pad(c, (0, L_pad - L_total))
            d = torch.nn.functional.pad(d, (0, L_pad - L_total))
        c = c.reshape(B, M, F_dim, n_win, ws)
        d = d.reshape(B, M, F_dim, n_win, ws)

        real = torch.einsum('bfmw,bmfwt->bfwt', a_w, c) - torch.einsum('bfmw,bmfwt->bfwt', b_w, d)
        imag = torch.einsum('bfmw,bmfwt->bfwt', a_w, d) + torch.einsum('bfmw,bmfwt->bfwt', b_w, c)
        real = real.reshape(B, F_dim, L_pad)[:, :, :L_total]
        imag = imag.reshape(B, F_dim, L_pad)[:, :, :L_total]

        filtered = torch.cat([real.unsqueeze(-1), imag.unsqueeze(-1)], -1)
        with torch.amp.autocast('cuda', enabled=False):
            output = my_istft(filtered, hop_length=self.HOP, cuda=filtered.is_cuda)

        delay_samples = cnn_update_frames * self.HOP
        return output, delay_samples


class MudTransformerOnly(nn.Module):
    """Transformer-only beamformer (no CNN, no MVDR).

    Structurally identical to Mudv4's transformer block: a small shared
    Transformer (``d_model = 2 * M * window_size``, default 24 for M=6,
    ws=2; ~5K parameters) is applied at every output frame.  Causal
    sliding-window layout: the time dim is padded with ``ws-1`` zeros at
    the start, then unfolded with kernel=ws and step=1, so the window
    feeding frame t spans only frames (t-ws+1, ..., t). The Transformer's
    output IS the per-frame complex beamforming weight — no MVDR base,
    no CNN mask.
    """

    def __init__(self, n_fft=512, hop=125, verbose=True, transformer_n_ch=6, window_size=2):
        super().__init__()
        self.FFT = n_fft
        self.HOP = hop
        self.n_fft = n_fft // 2 + 1
        self.M = transformer_n_ch
        self.window_size = window_size
        self.amp_transformer = False

        # Same sizing as Mudv4.tf: d_model scales with window length, not
        # the whole clip. Same set of parameters reused at every block.
        d_model = 2 * self.M * window_size
        self.tf = Transformer(freq_bins=self.n_fft, d_model=d_model,
                              dropout=0.1, n_ch=self.M)

        # Mirrors Mudv4 — trainer.py looks up this attribute via hasattr
        # and overrides it from --amp_transformer. Without this declaration
        # the autocast guard in forward() would AttributeError on access.
        self.amp_transformer = False

        if verbose:
            print('MudTransformerOnly: n_fft={}, hop={}, M={}, ws={}, d_model={}'.format(
                n_fft, hop, self.M, window_size, d_model))

    def forward(self, x):
        # x: (B, M_in, T) — Transformer uses first self.M channels;
        # weights expanded to all M_in mics.
        B, M_in, T = x.shape
        device = x.device
        ws = self.window_size

        win = torch.hann_window(self.FFT).to(device)
        all_mics_stft = torch.stft(x.reshape(B * M_in, -1), self.FFT, self.HOP,
                                    window=win, return_complex=False)
        all_mics_stft = all_mics_stft.view(B, M_in, all_mics_stft.shape[1],
                                            all_mics_stft.shape[2], 2)
        # (B, M_in, F, L_total, 2)

        observation = all_mics_stft.permute(0, 2, 4, 1, 3)  # (B, F, 2, M_in, L_total)
        F_dim   = all_mics_stft.shape[2]
        L_total = all_mics_stft.shape[3]
        n_tf    = self.M

        tf_mics = all_mics_stft[:, :n_tf].contiguous()      # (B, n_tf, F, L_total, 2)
        # Causal sliding window: pad (ws-1) zero frames at the START of
        # time, then unfold(kernel=ws, step=1) so frame t only sees
        # frames (t-ws+1 .. t). n_win = L_total — one window per output
        # frame, no broadcast.
        tf_mics = F.pad(tf_mics, (0, 0, ws - 1, 0))         # (B, n_tf, F, L_total+ws-1, 2)
        tf_mics = tf_mics.unfold(dimension=3, size=ws, step=1)  # (B, n_tf, F, L_total, 2, ws)
        tf_mics = tf_mics.permute(0, 3, 4, 1, 5, 2)         # (B, L_total, 2, n_tf, ws, F)
        tf_in   = tf_mics.reshape(B * L_total, 2 * n_tf * ws, F_dim)
        with torch.amp.autocast('cuda', enabled=self.amp_transformer, dtype=torch.bfloat16):
            tf_out = self.tf(tf_in)                              # (B*L_total, F, n_tf, 2, 1)
        # Cast back to fp32 outside the autocast region. Without this,
        # tf_out stays in bf16 and the downstream einsum / beamforming
        # mixes it with fp32 STFT tensors — torch.compile's inductor
        # pad_mm benchmark trips on the dtype mismatch.
        tf_out = tf_out.float()
        tf_out = tf_out.squeeze(-1).reshape(B, L_total, F_dim, n_tf, 2)
        tf_out = tf_out.permute(0, 2, 3, 4, 1)               # (B, F, n_tf, 2, L_total)
        h_re = tf_out[:, :, :, 0, :]                          # (B, F, n_tf, L_total)
        h_im = tf_out[:, :, :, 1, :]

        # Broadcast across M_in mics if the Transformer only saw n_tf < M_in
        if n_tf < M_in:
            factor = (M_in + n_tf - 1) // n_tf
            h_re = h_re.repeat(1, 1, factor, 1)[:, :, :M_in, :]
            h_im = h_im.repeat(1, 1, factor, 1)[:, :, :M_in, :]

        # Per-frame beamforming (one weight per output frame, no MVDR base).
        a_w = h_re                                            # (B, F, M_in, L_total)
        b_w = -h_im

        c = observation[:, :, 0].permute(0, 2, 1, 3).contiguous()  # (B, M_in, F, L_total)
        d = observation[:, :, 1].permute(0, 2, 1, 3).contiguous()

        real = torch.einsum('bfmt,bmft->bft', a_w, c) - torch.einsum('bfmt,bmft->bft', b_w, d)
        imag = torch.einsum('bfmt,bmft->bft', a_w, d) + torch.einsum('bfmt,bmft->bft', b_w, c)

        filtered = torch.cat([real.unsqueeze(-1), imag.unsqueeze(-1)], -1)
        with torch.amp.autocast('cuda', enabled=False):
            output = my_istft(filtered, hop_length=self.HOP, cuda=filtered.is_cuda)

        return output


class MudCNNOnly(nn.Module):
    """CNN-only beamformer: MVDR weights from CNN mask, no Transformer correction."""

    def __init__(self, n_fft=512, hop=125, bn_ch=16, kernel=(3, 3), causal=True,
                 layers=4, stacks=2, verbose=True):
        super().__init__()
        self.n_fft = n_fft // 2 + 1
        self.FFT = n_fft
        self.HOP = hop
        self.BN_channel = bn_ch
        self.kernel = kernel
        self.conv_pad = (int(np.log2((kernel[0] - 1) / 2)), int(np.log2((kernel[1] - 1) / 2)))

        self.enc_LN = tLN(2)
        self.BN = nn.Conv2d(2, bn_ch, (1, 1))

        self.conv = nn.ModuleList([])
        for s in range(stacks):
            for i in range(layers):
                self.conv.append(DepthConv2dv2(bn_ch, bn_ch, kernel,
                                               dilation=(2 ** i, 2 ** i), causal=causal,
                                               padding=(2 ** (i + self.conv_pad[0]),
                                                        2 ** (i + self.conv_pad[1]))))

        self.reshape_speech = nn.Sequential(nn.Conv2d(bn_ch, 1, (1, 1)), nn.Sigmoid())
        self.M = 6
        self.eps = 1e-8

        if verbose:
            print('MudCNNOnly: n_fft={}, hop={}, bn_ch={}'.format(n_fft, hop, bn_ch))

    def forward(self, x):
        if torch.onnx.is_in_onnx_export():
            # During ONNX export the input is the reference-mic STFT
            # shaped (F, L, 2); reshape to (1, 2, F, L) for the CNN and
            # return only the mask estimator outputs (mask_speech,
            # mask_noise). Same export contract as Mudv4.forward, so the
            # exported graph is interchangeable in the deployment sim.
            x_stft = x.permute(2, 0, 1).unsqueeze(0)
            feat = self.BN(self.enc_LN(x_stft))
            this_input = feat
            skip_connection = 0.
            for conv in self.conv:
                this_output = conv(this_input)
                skip_connection = skip_connection + this_output
                this_input = this_input + this_output
            mask_speech = self.reshape_speech(skip_connection).permute(0, 2, 1, 3).unsqueeze(2)
            mask_noise = 1. - mask_speech
            return mask_speech, mask_noise

        # x: (B, M, T)
        batch_size = x.shape[0]
        n_mic = x.shape[1]

        win = torch.hann_window(self.FFT)
        if x.is_cuda:
            win = win.cuda()

        all_mics = x.view(batch_size * n_mic, -1)
        all_mics_stft = torch.stft(all_mics, self.FFT, self.HOP, window=win, return_complex=False)
        all_mics_stft = all_mics_stft.view(batch_size, n_mic,
                                            all_mics_stft.shape[1], all_mics_stft.shape[2], 2)

        x_stft = all_mics_stft[:, 0].permute(0, 3, 1, 2)  # (B, 2, F, L)
        feat = self.BN(self.enc_LN(x_stft))

        this_input = feat
        skip_connection = 0.
        for conv in self.conv:
            this_output = conv(this_input)
            skip_connection = skip_connection + this_output
            this_input = this_input + this_output

        mask_speech = self.reshape_speech(skip_connection).permute(0, 2, 1, 3).unsqueeze(2)
        mask_noise = 1. - mask_speech

        observation = all_mics_stft.permute(0, 2, 4, 1, 3)  # (B, F, 2, M, L)
        psd_noise = complex_psd(observation, mask_noise, normalize=False)
        psd_speech = complex_psd(observation, mask_speech, condition=True)

        psd_noise_cond = condition_covariance(psd_noise, 1e-6)
        psd_noise_norm = psd_noise_cond / trace(psd_noise_cond, dim1=-1, dim2=-2, keepdim=True)[:, :, 0].unsqueeze(2)

        re_a = psd_speech[:, :, 0]
        im_a = psd_speech[:, :, 1]
        re_b = psd_noise_norm[:, :, 0]
        im_b = psd_noise_norm[:, :, 1]

        a = torch.cat([torch.cat([re_a, -im_a], -1), torch.cat([im_a, re_a], -1)], -2).float()
        b = torch.cat([torch.cat([re_b, -im_b], -1), torch.cat([im_b, re_b], -1)], -2).float()

        eps = 1e-6
        eye = torch.eye(a.size(-1), device=a.device).expand_as(a)
        a_reg = (a + eps * trace(a) * eye) / (1 + eps)

        try:
            h = torch.linalg.solve(a_reg, b)
        except RuntimeError:
            h = torch.linalg.lstsq(a_reg, b).solution

        trace_h = trace(h, keepdim=True)
        h_norm = h / trace_h
        h_re = h_norm[..., :n_mic, 0]
        h_im = h_norm[..., n_mic:, 0]

        a_w = h_re
        b_w = -h_im
        c = observation[:, :, 0].permute(0, 2, 1, 3)  # (B, M, F, L)
        d = observation[:, :, 1].permute(0, 2, 1, 3)

        real = einsum(a_w, c, '...ab,...bac->...ac') - einsum(b_w, d, '...ab,...bac->...ac')
        imag = einsum(a_w, d, '...ab,...bac->...ac') + einsum(b_w, c, '...ab,...bac->...ac')

        filtered = torch.cat([real.unsqueeze(-1), imag.unsqueeze(-1)], -1)
        with torch.amp.autocast('cuda', enabled=False):
            output = my_istft(filtered, hop_length=self.HOP, cuda=filtered.is_cuda)

        return output