from __future__ import annotations
from typing import NamedTuple, Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn, cat, stack, pi, tensor, is_tensor, Tensor
from torch.nn import Module, ModuleList, Sequential

from x_transformers import Encoder, CrossAttender, Attention, FeedForward

from x_mlps_pytorch import create_mlp

from d4rt.world_rope import (
    WorldRoPE,
    build_camera_cache,
    camera_to_local_rays,
    combine_view_time_mask,
    safe_row_mask
)

# ein notation

import einx
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch_einops_utils import pack_with_inverse, lens_to_mask, maybe, pad_right_ndim_to, pad_right_at_dim, tree_map_tensor
from torch_einops_utils.shape import shape, size, is_shape

# constants

class LossBreakdown(NamedTuple):
    recon_loss: Tensor
    ar_loss: Tensor | None = None
    ar_loss_breakdown: tuple | None = None

class Intermediates(NamedTuple):
    pred: Tensor
    encoded_video: Tensor
    queries: Tensor
    video_hiddens: list[Tensor] | None = None

class VideoEncoderIntermediates(NamedTuple):
    hiddens: list[Tensor]
    last_causal_hidden: Tensor | None = None

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def l2norm(t):
    return F.normalize(t, dim = -1, p = 2)

# function for the patch embedding in the query

def extract_patches(
    video,          # float[b t c h w] | float[b v t c h w]
    coors,          # int[b q 2]
    time_src,       # int[b q]
    patch_size,
    view_src = None # int[b q]
):
    b, q, p, device = *time_src.shape, patch_size, video.device

    padded_video = F.pad(video, (p,) * 4)
    coors_with_padding = coors + p

    batch_inds = rearrange(torch.arange(b, device = device), 'b -> b 1 1 1')
    time_inds = rearrange(time_src, 'b q -> b q 1 1')

    dy = rearrange(torch.arange(p, device = device), 'p -> 1 1 p 1')
    dx = rearrange(torch.arange(p, device = device), 'p -> 1 1 1 p')

    y, x = coors_with_padding.unbind(dim = -1)
    y = rearrange(y, 'b q -> b q 1 1') + dy
    x = rearrange(x, 'b q -> b q 1 1') + dx

    if is_shape(video, 'b v t c h w'):
        assert exists(view_src), '`view_src` must be provided for multi-view videos'
        view_inds = rearrange(view_src, 'b q -> b q 1 1')
        patches = padded_video[batch_inds, view_inds, time_inds, :, y, x]
    else:
        patches = padded_video[batch_inds, time_inds, :, y, x]

    return rearrange(patches, 'b q p1 p2 c -> b q c p1 p2')

# sigreg

def calc_sigreg_loss(
    x,
    num_slices = 1024,
    domain = (-5, 5),
    num_knots = 17
):
    # Randall Balestriero - https://arxiv.org/abs/2511.08544

    dim, device = x.shape[-1], x.device

    # slice sampling

    rand_projs = torch.randn((num_slices, dim), device = device)
    rand_projs = l2norm(rand_projs)

    # integration points

    t = torch.linspace(*domain, num_knots, device = device)

    # theoretical CF for N(0, 1) and Gauss. window

    exp_f = (-0.5 * t.square()).exp()

    # empirical CF

    x_t = torch.einsum('... d, m d -> ... m', x, rand_projs)
    x_t = rearrange(x_t, '... m -> (...) m')

    x_t = rearrange(x_t, 'n m -> n m 1') * t
    ecf = (1j * x_t).exp().mean(dim = 0)

    # weighted L2 distance

    err = ecf.sub(exp_f).abs().square().mul(exp_f)

    return torch.trapezoid(err, t, dim = -1).mean()

# classes

LayerNormNoBias = partial(nn.LayerNorm, bias = False)

def PatchToTokens(channels, patch_size, dim):
    return Sequential(
        Rearrange('... c (h p1) (w p2) -> ... (h w) (p1 p2 c)', p1 = patch_size, p2 = patch_size),
        nn.Linear(channels * patch_size * patch_size, dim),
        LayerNormNoBias(dim)
    )

class FourierEmbed(Module):
    def __init__(
        self,
        dim
    ):
        super().__init__()
        assert divisible_by(dim, 2)

        self.proj = nn.Sequential(
            Rearrange('... -> ... 1'),
            nn.Linear(1, dim // 2)
        )

        self.proj.requires_grad_(False)

    def forward(
        self,
        coors,
    ):
        rand_proj = self.proj(coors.float())
        rand_proj = rearrange(rand_proj, '... two d -> ... (two d)')
        return torch.cos(2 * pi * rand_proj)

# latent ar

class LatentAutoregressive(Module):
    def __init__(
        self,
        dim,
        expansion_factor = 2.,
        sigreg_loss_weight = 1.
    ):
        super().__init__()
        dim_hidden = int(dim * expansion_factor)

        self.norm = nn.RMSNorm(dim)
        self.to_projection = create_mlp(dim_hidden, 1, dim_in = dim, dim_out = dim)
        self.to_prediction = create_mlp(dim_hidden, 1, dim_in = dim, dim_out = dim)

        self.sigreg_loss_weight = sigreg_loss_weight

    def forward(
        self,
        hiddens,
        mask = None
    ):
        hiddens = self.norm(hiddens)
        projected = self.to_projection(hiddens)

        # sigreg from lejepa

        sigreg_input = projected

        if exists(mask):
            sigreg_input = sigreg_input[mask]

        sigreg_loss = calc_sigreg_loss(sigreg_input)

        # autoregression loss

        past, future = projected[:, :-1], projected[:, 1:]

        pred_future = self.to_prediction(past)

        # cosine sim loss

        ar_loss = F.mse_loss(l2norm(pred_future), l2norm(future), reduction = 'none' if exists(mask) else 'mean')

        if exists(mask):
            mask = mask[:, :-1] & mask[:, 1:]
            ar_loss = ar_loss[mask].mean()

        # losses

        loss = (
            ar_loss +
            sigreg_loss * self.sigreg_loss_weight
        )

        loss_breakdown = (ar_loss, sigreg_loss)

        return loss, loss_breakdown

# video self attention encoder

class VideoEncoder(Module):
    def __init__(
        self,
        *,
        dim,
        depth,
        image_size,
        patch_size,
        time_causal_depth = 0,
        channels = 3,
        dim_head = 64,
        heads = 8,
        ff_glu = True,
        attn_kwargs: dict = dict(),
        ff_kwargs: dict = dict(),
        encode_spatial_motion = False,
        max_views = 1,
        cross_video_attn = None,
        use_world_rope = None,
        world_rope_kwargs: dict = dict()
    ):
        super().__init__()

        has_multi_views = max_views > 1
        cross_video_attn = default(cross_video_attn, has_multi_views)
        use_world_rope = default(use_world_rope, has_multi_views and cross_video_attn)

        assert not cross_video_attn or has_multi_views, '`max_views` must be > 1 to enable `cross_video_attn`'
        assert not use_world_rope or (has_multi_views and cross_video_attn), '`use_world_rope` requires multiple views (`max_views > 1`) and `cross_video_attn = True`'

        self.max_views = max_views
        self.cross_video_attn = cross_video_attn
        self.use_world_rope = use_world_rope

        self.time_causal_depth = time_causal_depth
        self.patch_size = patch_size
        self.encode_spatial_motion = encode_spatial_motion

        self.patch_to_tokens = PatchToTokens(channels, patch_size, dim)
        self.local_rays_to_tokens = PatchToTokens(3, patch_size, dim) if use_world_rope else None
        self.motion_patch_to_tokens = PatchToTokens(channels, patch_size, dim) if encode_spatial_motion else None

        self.axial_pos_emb = Sequential(
            create_mlp(dim, depth = 2, dim_in = 3, activation = nn.SiLU(), bias = False),
            LayerNormNoBias(dim)
        )

        self.view_embed = nn.Parameter(torch.randn(max_views, dim) * 1e-2) if (cross_video_attn and not use_world_rope) else None

        self.layers = ModuleList([])

        for ind in range(depth):
            is_causal = ind < time_causal_depth

            spatial_attn = Attention(dim = dim, dim_head = dim_head, heads = heads, **attn_kwargs)

            cross_view_attn = None
            if cross_video_attn:
                cross_view_attn = (
                    WorldRoPE(dim = dim, dim_head = dim_head, heads = heads, **world_rope_kwargs)
                    if use_world_rope else
                    Attention(dim = dim, dim_head = dim_head, heads = heads, **attn_kwargs)
                )

            time_attn = Attention(dim = dim, dim_head = dim_head, heads = heads, causal = is_causal, **attn_kwargs)

            ff = FeedForward(dim = dim, glu = ff_glu, **ff_kwargs)

            self.layers.append(ModuleList([spatial_attn, cross_view_attn, time_attn, ff]))

        self.norm = LayerNormNoBias(dim)

    def forward(
        self,
        video,                  # float[b t c h w] | float[b v t c h w]
        mask = None,            # bool[b t] | bool[b v t]
        view_mask = None,       # bool[b v]
        cameras = None,         # (intrinsics, w2c) or (intrinsics, rot, trans)
        return_hiddens = False
    ): # float[b t s d] | float[b v t s d]

        is_multi_view = is_shape(video, 'b v t c h w')
        assert is_multi_view or is_shape(video, 'b t c h w')

        batch, time, height, width = shape(video, '[b] ... [t] c [h w]')
        num_views = size(video, 'b [v] ...') if is_multi_view else 1

        assert num_views <= self.max_views, f'got {num_views} views, but max_views is {self.max_views}'

        device, dtype = video.device, video.dtype

        should_cross_view_attn = is_multi_view and num_views > 1 and self.cross_video_attn
        should_world_rope = should_cross_view_attn and self.use_world_rope

        assert not should_world_rope or exists(cameras), '`cameras` must be passed when WorldRoPE is enabled for multi-view cross-video attention'

        tokens = self.patch_to_tokens(video) # float[b t s d] or float[b v t s d]

        # dynamic axial positional embedding

        assert divisible_by(height, self.patch_size) and divisible_by(width, self.patch_size)
        h_patches, w_patches = height // self.patch_size, width // self.patch_size
        num_patches = h_patches * w_patches

        time_coors = torch.arange(time, device = device, dtype = dtype)
        y_coors = torch.linspace(-1., 1., steps = h_patches, device = device, dtype = dtype)
        x_coors = torch.linspace(-1., 1., steps = w_patches, device = device, dtype = dtype)

        grid = stack(torch.meshgrid(time_coors, y_coors, x_coors, indexing = 'ij'), dim = -1)
        grid = rearrange(grid, 't h w c -> t (h w) c')

        pos_emb = self.axial_pos_emb(grid)

        tokens = tokens + pos_emb

        # view conditioning: camera geometry + local rays (WorldRoPE) or learned view embed (pose-free)

        camera_cache = None
        view_emb = None

        if should_world_rope:
            camera_cache, clean_intrinsics = build_camera_cache(
                cameras = cameras,
                grid_size = (h_patches, w_patches),
                patch_size = self.patch_size,
                time = time,
                view_mask = view_mask,
                video_mask = mask,
                repeat_motion = self.encode_spatial_motion
            )

            local_rays = camera_to_local_rays(clean_intrinsics, height, width).to(dtype)
            view_emb = self.local_rays_to_tokens(local_rays)

            if is_shape(view_emb, 'b v s d'):
                view_emb = rearrange(view_emb, 'b v ... -> b v 1 ...')

        elif should_cross_view_attn and exists(self.view_embed):
            view_emb = rearrange(self.view_embed[:num_views], 'v d -> 1 v 1 1 d')

        if exists(view_emb):
            tokens = tokens + view_emb

        # maybe encode motion

        time_mask = mask

        if self.encode_spatial_motion:
            motion_video = video[..., 1:, :, :, :] - video[..., :-1, :, :, :]

            motion_tokens = self.motion_patch_to_tokens(motion_video) + pos_emb[:-1]

            if exists(view_emb):
                motion_tokens = motion_tokens + (view_emb if is_shape(view_emb, '... 1 s d') else view_emb[:, :, :-1])

            motion_tokens = pad_right_at_dim(motion_tokens, 1, dim = -3)

            interleaved_tokens = stack((tokens, motion_tokens), dim = -3)
            tokens = rearrange(interleaved_tokens, '... t two s d -> ... (t two) s d')

            if exists(time_mask):
                motion_mask = time_mask[..., :-1] & time_mask[..., 1:]
                motion_mask = pad_right_at_dim(motion_mask, 1, dim = -1, value = False)

                interleaved_mask = stack((time_mask, motion_mask), dim = -1)
                time_mask = rearrange(interleaved_mask, '... t two -> ... (t two)')

        # build masks for cross-view and temporal attention

        cross_view_mask = None
        if should_cross_view_attn:
            cv_time_mask = time_mask if is_shape(time_mask, 'b v t') else None
            cv_vt_mask = combine_view_time_mask(view_mask, cv_time_mask, num_views, size(tokens, '... [t] s d'))
            cross_view_mask = repeat(cv_vt_mask, 'b v t -> (b t) (v s)', s = num_patches) if exists(cv_vt_mask) else None

        if exists(time_mask):
            if is_multi_view and is_shape(time_mask, 'b t'):
                time_mask = repeat(time_mask, 'b t -> b v t', v = num_views)

            time_mask = repeat(time_mask, '... t -> (... s) t', s = num_patches)

        # transformer layers

        hiddens = []
        last_causal_hidden = None

        cv_kwargs = dict(camera_cache = camera_cache) if should_world_rope else dict()
        safe_cv_mask = maybe(safe_row_mask)(cross_view_mask)

        for ind, (spatial_attn, cross_view_attn, time_attn, ff) in enumerate(self.layers):

            # space attn

            tokens, inverse_pack = pack_with_inverse(tokens, '* s d')

            tokens = spatial_attn(tokens) + tokens

            tokens = inverse_pack(tokens)

            hiddens.append(tokens)

            # cross view (cross video) attn

            if should_cross_view_attn:
                tokens = rearrange(tokens, 'b v t s d -> (b t) (v s) d')

                cv_out = cross_view_attn(tokens, mask = safe_cv_mask, **cv_kwargs)

                if exists(cross_view_mask):
                    cv_out = einx.where('..., ... d, -> ... d', cross_view_mask, cv_out, 0.)

                tokens = cv_out + tokens

                tokens = rearrange(tokens, '(b t) (v s) d -> b v t s d', b = batch, v = num_views)

                hiddens.append(tokens)

            # time attn

            tokens = rearrange(tokens, '... t s d -> ... s t d')

            tokens, inverse_pack = pack_with_inverse(tokens, '* t d')

            tokens = time_attn(tokens, mask = time_mask) + tokens

            tokens = inverse_pack(tokens)

            tokens = rearrange(tokens, '... s t d -> ... t s d')

            hiddens.append(tokens)

            # feedforward

            tokens = ff(tokens) + tokens

            hiddens.append(tokens)

            if ind == (self.time_causal_depth - 1):
                last_causal_hidden = tokens

        # maybe unpack original frames and motion tokens

        if self.encode_spatial_motion:

            def extract_frames(t):
                frames, motion = rearrange(t, '... (t two) s d -> two ... t s d', two = 2)
                return frames

            tokens, hiddens, last_causal_hidden = tree_map_tensor(extract_frames, (tokens, hiddens, last_causal_hidden))

        # final norm

        output = self.norm(tokens)

        if not return_hiddens:
            return output

        return output, VideoEncoderIntermediates(hiddens, last_causal_hidden)

# main class

class D4RT(Module):
    def __init__(
        self,
        *,
        dim,
        video_image_size,
        video_patch_size,
        video_max_time_len,
        enc_depth,
        dec_depth,
        video_max_views = 1,
        cross_video_attn = None,
        use_world_rope = None,
        world_rope_kwargs: dict = dict(),
        video_time_causal_depth = 0,
        video_has_latent_ar_module = True,
        video_channels = 3,
        enc_dim_head = 64,
        enc_heads = 8,
        dec_dim_head = 64,
        dec_heads = 8,
        video_enc_attn_kwargs: dict = dict(),
        video_enc_ff_kwargs: dict = dict(),
        encode_spatial_motion = False,
        cross_attender_kwargs: dict = dict(),
        inverted_cross_attention = True,
        dec_use_flow_matching = False, # turn the decoder into conditional flow matching with clean prediction
        flow_match_timesteps = 4,
        flow_match_noise_std = 1.,
        loss_fn: str | Callable = 'mse'
    ):
        super().__init__()

        has_multi_views = video_max_views > 1

        # to queries

        self.video_patch_size = video_patch_size

        self.to_query_patch_embed = nn.Sequential(
            Rearrange('b q c p1 p2 -> b q (c p1 p2)'),
            nn.Linear(video_channels * video_patch_size * video_patch_size, dim, bias = False)
        )

        self.coor_fourier_embed = FourierEmbed(dim)
        self.time_src_embed = nn.Parameter(torch.randn(video_max_time_len, dim) * 1e-2)
        self.time_tgt_embed = nn.Parameter(torch.randn(video_max_time_len, dim) * 1e-2)
        self.time_camera_embed = nn.Parameter(torch.randn(video_max_time_len, dim) * 1e-2)

        self.view_src_embed = nn.Parameter(torch.randn(video_max_views, dim) * 1e-2) if has_multi_views else None
        self.view_camera_embed = nn.Parameter(torch.randn(video_max_views, dim) * 1e-2) if has_multi_views else None
        self.context_view_embed = nn.Parameter(torch.randn(video_max_views, dim) * 1e-2) if has_multi_views else None

        self.norm_queries = LayerNormNoBias(dim)

        # encoder

        self.video_encoder = VideoEncoder(
            dim = dim,
            depth = enc_depth,
            time_causal_depth = video_time_causal_depth,
            dim_head = enc_dim_head,
            heads = enc_heads,
            image_size = video_image_size,
            patch_size = video_patch_size,
            channels = video_channels,
            attn_kwargs = video_enc_attn_kwargs,
            ff_kwargs = video_enc_ff_kwargs,
            encode_spatial_motion = encode_spatial_motion,
            max_views = video_max_views,
            cross_video_attn = cross_video_attn,
            use_world_rope = use_world_rope,
            world_rope_kwargs = world_rope_kwargs
        )

        self.video_max_views = video_max_views
        self.cross_video_attn = self.video_encoder.cross_video_attn
        self.use_world_rope = self.video_encoder.use_world_rope

        self.video_has_latent_ar_module = video_has_latent_ar_module
        if self.video_has_latent_ar_module:
            self.video_latent_ar = LatentAutoregressive(dim)

        # decoder

        self.cross_attender = CrossAttender(
            dim = dim,
            depth = dec_depth,
            heads = dec_heads,
            attn_dim_head = dec_dim_head,
            cross_attn_inverted_attention = inverted_cross_attention, # https://openreview.net/forum?id=WgQZNoQ5AB
            **cross_attender_kwargs
        )

        # prediction

        self.to_pred = nn.Linear(dim, 3, bias = False)

        # improvisation - turn decoder into conditional flow matching

        self.dec_use_flow_matching = dec_use_flow_matching

        self.flow_match_timesteps = flow_match_timesteps
        self.flow_match_noise_std = flow_match_noise_std

        self.noised_and_times_to_embed = nn.Linear(4, dim, bias = False) if dec_use_flow_matching else None

        # loss function

        assert callable(loss_fn) or loss_fn in {'mse', 'smooth_l1'}

        if not callable(loss_fn):
            if loss_fn == 'mse':
                loss_fn = F.mse_loss
            elif loss_fn == 'smooth_l1':
                loss_fn = F.smooth_l1_loss

        self.loss_fn = loss_fn

        # zero

        self.register_buffer('zero', tensor(0.), persistent = False)

    @property
    def device(self):
        return self.zero.device

    @torch.no_grad()
    def flow_matching_sample(
        self,
        video,
        *,
        coors,
        time_src,
        time_tgt,
        time_camera,
        view_src = None,
        view_camera = None,
        video_lens = None,
        view_lens = None,
        query_lens = None,
        cameras = None
    ):
        assert self.dec_use_flow_matching

        batch, max_queries, timesteps = *coors.shape[:2], self.flow_match_timesteps

        # pure noise

        noised_points = torch.randn((batch, max_queries, 3), device = self.device) * self.flow_match_noise_std

        # caching

        queries = encoded_video = video_hiddens = None

        # times

        delta_time = 1. / timesteps

        times = torch.linspace(0., 1., timesteps + 1, device = self.device)

        for time in times[:-1]:

            pred, intermediates = self.forward(
                video,
                coors = coors,
                time_src = time_src,
                time_tgt = time_tgt,
                time_camera = time_camera,
                view_src = view_src,
                view_camera = view_camera,
                video_lens = video_lens,
                view_lens = view_lens,
                query_lens = query_lens,
                cameras = cameras,
                times = time,
                noised_points = noised_points,
                encoded_video = encoded_video,
                video_hiddens = video_hiddens,
                return_intermediates = True
            )

            flow = (pred - noised_points) / (1. - time).clamp(min = 1e-1)

            noised_points = noised_points + flow * delta_time

            # caching

            encoded_video = intermediates.encoded_video
            queries = intermediates.queries
            video_hiddens = intermediates.video_hiddens

        return noised_points

    def forward(
        self,
        video,                # float[b t c h w] | float[b v t c h w]
        *,
        coors = None,         # int[b q 2]
        time_src = None,      # int[b q]
        time_tgt = None,      # int[b q]
        time_camera = None,   # int[b q]
        view_src = None,      # int[b q]
        view_camera = None,   # int[b q]
        queries = None,       # float[b q d]
        points = None,        # float[b q 3]
        video_lens = None,    # int[b] | int[b v]
        view_lens = None,     # int[b]
        query_lens = None,    # int[b]
        cameras = None,       # (intrinsics, w2c) or (intrinsics, rot, trans)
        encoded_video = None,
        video_hiddens = None,
        times = None,
        noised_points = None, # float[b q 3]
        calc_ar_loss = False,
        return_intermediates = False,
        return_loss_breakdown = False
    ):
        is_multi_view = is_shape(video, 'b v t c h w')
        assert is_multi_view or is_shape(video, 'b t c h w')

        inferencing = not exists(points)
        batch, max_time = shape(video, '[b] ... [t] c h w')
        num_views = size(video, 'b [v] ...') if is_multi_view else 1

        assert num_views <= self.video_max_views, f'got {num_views} views, but video_max_views is {self.video_max_views}'

        # route to another function if inferencing and decoder is doing flow matching

        if self.dec_use_flow_matching and inferencing and (not exists(noised_points) and not exists(times)):
            return self.flow_matching_sample(
                video,
                coors = coors,
                time_src = time_src,
                time_tgt = time_tgt,
                time_camera = time_camera,
                view_src = view_src,
                view_camera = view_camera,
                video_lens = video_lens,
                view_lens = view_lens,
                query_lens = query_lens,
                cameras = cameras
            )

        # embedding to queries

        assert (
            exists(queries) or
            all([exists(p) for p in (coors, time_src, time_tgt, time_camera)])
        ), 'either `queries` is passed in, or you pass in all the needed inputs to compose the query'

        if not exists(queries):
            patch_size = self.video_patch_size

            if is_multi_view:
                view_src = default(view_src, torch.zeros_like(time_src))
                view_camera = default(view_camera, view_src)

            patches = extract_patches(video, coors, time_src, patch_size, view_src = view_src)

            queries = (
                self.to_query_patch_embed(patches) +
                self.coor_fourier_embed(coors) +
                self.time_src_embed[time_src] +
                self.time_tgt_embed[time_tgt] +
                self.time_camera_embed[time_camera]
            )

            if is_multi_view and exists(self.view_src_embed):
                queries = (
                    queries +
                    self.view_src_embed[view_src] +
                    self.view_camera_embed[view_camera]
                )

            queries = self.norm_queries(queries)

        # maybe embed noise

        max_queries = queries.shape[1]

        if self.dec_use_flow_matching:
            if not inferencing:
                # training

                assert not exists(noised_points)

                times = torch.randint(0, self.flow_match_timesteps, (batch, max_queries, 1), device = self.device) / self.flow_match_timesteps

                padded_times = pad_right_ndim_to(times, 3)

                noise = torch.randn_like(points)
                noise = noise * self.flow_match_noise_std

                noised_points = noise.lerp(points, padded_times)

            else:
                # inferencing

                assert exists(noised_points) and exists(times)

                if times.ndim == 0:
                    times = rearrange(times, ' -> 1')
                if times.ndim == 1:
                    times = repeat(times, '1 -> b q 1', b = batch, q = max_queries)
                elif times.ndim == 2:
                    times = rearrange(times, 'b q -> b q 1')

            noised_points_and_times = cat((noised_points, times), dim = -1)

            noise_embed = self.noised_and_times_to_embed(noised_points_and_times)

            queries = queries + noise_embed

        # self attention

        video_mask = maybe(lens_to_mask)(video_lens, max_time)
        view_mask = maybe(lens_to_mask)(view_lens, num_views) if is_multi_view else None

        video_encoder_intermediates = None

        if not exists(encoded_video):
            encoded_video, video_encoder_intermediates = self.video_encoder(
                video,
                mask = video_mask,
                view_mask = view_mask,
                cameras = cameras,
                return_hiddens = True
            )
            video_hiddens = video_encoder_intermediates.hiddens

        decoder_context = encoded_video

        if is_multi_view and exists(self.context_view_embed):
            decoder_context = einx.add('b v ... d, v d -> b v ... d', decoder_context, self.context_view_embed[:num_views])

        global_spatial_repr, inverse_pack_spacetime = pack_with_inverse(decoder_context, 'b * d')

        num_patches = size(encoded_video, '... t [s] d')
        ctx_mask = combine_view_time_mask(view_mask, video_mask, num_views, max_time) if is_multi_view else video_mask
        global_spatial_repr_mask = repeat(ctx_mask, 'b ... -> b (... s)', s = num_patches) if exists(ctx_mask) else None

        # decoder cross attention

        query_mask = maybe(lens_to_mask)(query_lens, max_queries)
        var_len_queries = exists(query_mask)

        queried = self.cross_attender(queries, mask = query_mask, context = global_spatial_repr, context_mask = global_spatial_repr_mask)

        # prediction

        pred = self.to_pred(queried)

        # intermediates

        intermediates = Intermediates(pred, encoded_video, queries, video_hiddens)

        if inferencing:
            if not return_intermediates:
                return pred

            return pred, intermediates

        # reconstruction loss

        recon_loss_kwargs = dict(reduction = 'none' if var_len_queries else 'mean')

        recon_loss = self.loss_fn(pred, points, **recon_loss_kwargs)

        if var_len_queries:
            recon_loss = recon_loss[query_mask].mean()

        # maybe latent autoregressive loss on causal hiddens

        ar_loss = ar_loss_breakdown = None

        if calc_ar_loss:
            assert self.video_has_latent_ar_module, '`video_has_latent_ar_module` must be set to True on D4RT'

            ar_loss = self.zero
            last_causal_hidden = video_encoder_intermediates.last_causal_hidden if exists(video_encoder_intermediates) else None

            if exists(last_causal_hidden):
                ar_hiddens = rearrange(last_causal_hidden, '... t s d -> (...) t s d')
                ar_mask = rearrange(ctx_mask, '... t -> (...) t') if exists(ctx_mask) else None

                ar_loss, ar_loss_breakdown = self.video_latent_ar(ar_hiddens, mask = ar_mask)

        # total loss

        loss = recon_loss

        if exists(ar_loss):
            loss = loss + ar_loss

        loss_breakdown = LossBreakdown(recon_loss, ar_loss, ar_loss_breakdown)

        if not (return_intermediates or return_loss_breakdown):
            return loss

        ret = (loss,)

        if return_loss_breakdown:
            ret = (*ret, loss_breakdown)

        if return_intermediates:
            ret = (*ret, intermediates)

        return ret
