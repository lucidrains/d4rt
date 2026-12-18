import pytest
param = pytest.mark.parametrize

@param('variable_len_videos', (False, True))
@param('variable_len_queries', (False, True))
@param('dec_use_flow_matching', (False, True))
@param('video_time_causal_depth', (0, 3))
@param('calc_ar_loss', (False, True))
@param('loss_fn', ('mse', 'smooth_l1'))
@param('inverted_cross_attention', (False, True))
@param('encode_spatial_motion', (False, True))
def test_d4rt(
    variable_len_videos,
    variable_len_queries,
    dec_use_flow_matching,
    video_time_causal_depth,
    calc_ar_loss,
    loss_fn,
    inverted_cross_attention,
    encode_spatial_motion
):
    import torch
    from d4rt.d4rt import D4RT, LossBreakdown, exists

    has_ar = calc_ar_loss and video_time_causal_depth > 0

    model = D4RT(
        dim = 512,
        video_image_size = 128,
        video_patch_size = 32,
        video_max_time_len = 10,
        enc_depth = 6,
        dec_depth = 6,
        dec_use_flow_matching = dec_use_flow_matching,
        video_time_causal_depth = video_time_causal_depth,
        video_has_latent_ar_module = has_ar,
        loss_fn = loss_fn,
        inverted_cross_attention = inverted_cross_attention,
        encode_spatial_motion = encode_spatial_motion
    )

    videos = torch.randn(2, 10, 3, 128, 128)

    video_lens = torch.randint(1, 10, (2,)) if variable_len_videos else None

    coors = torch.randint(0, 128, (2, 5, 2))
    time_src = torch.randint(0, 10, (2, 5))
    time_tgt = torch.randint(0, 10, (2, 5))
    time_camera = torch.randint(0, 10, (2, 5))
    query_lens = torch.randint(1, 5, (2,)) if variable_len_queries else None

    points = torch.randn(2, 5, 3)

    result = model(
        videos,
        coors = coors,
        time_src = time_src,
        time_tgt = time_tgt,
        time_camera = time_camera,
        points = points,
        video_lens = video_lens,
        query_lens = query_lens,
        calc_ar_loss = has_ar,
        return_loss_breakdown = has_ar
    )

    if has_ar:
        loss, loss_breakdown = result
        assert isinstance(loss_breakdown, LossBreakdown)
        assert exists(loss_breakdown.ar_loss)
        assert exists(loss_breakdown.ar_loss_breakdown)
    else:
        loss = result

    loss.backward()

    pred = model(videos, coors = coors, time_src = time_src, time_tgt = time_tgt, time_camera = time_camera) # (2, 5, 3)
    assert pred.shape == (2, 5, 3)

    _, encoder_intermediates = model.video_encoder(videos, return_hiddens = True)
    assert isinstance(encoder_intermediates.hiddens, list)

# multi-view & WorldRoPE tests

def make_video_cameras(batch, views, time = None, image_size = 32, device = 'cpu'):
    import torch

    prefix = (batch, views) if time is None else (batch, views, time)

    intrinsics = torch.zeros(*prefix, 3, 3, device = device)
    intrinsics[..., 0, 0] = image_size
    intrinsics[..., 1, 1] = image_size
    intrinsics[..., 0, 2] = image_size * 0.5
    intrinsics[..., 1, 2] = image_size * 0.5
    intrinsics[..., 2, 2] = 1.

    view_angles = torch.linspace(-0.4, 0.4, views, device = device)
    if time is None:
        angles = view_angles[None].expand(batch, views)
    else:
        time_offsets = torch.linspace(-0.1, 0.1, time, device = device)
        angles = (view_angles[:, None] + time_offsets[None, :])[None].expand(batch, views, time)

    c, s = angles.cos(), angles.sin()
    rotations = torch.zeros(*prefix, 3, 3, device = device)
    rotations[..., 0, 0] = c
    rotations[..., 0, 2] = s
    rotations[..., 1, 1] = 1.
    rotations[..., 2, 0] = -s
    rotations[..., 2, 2] = c

    translations = torch.zeros(*prefix, 3, device = device)
    translations[..., 2] = 2.5
    view_x = torch.linspace(-0.5, 0.5, views, device = device)
    if time is None:
        translations[..., 0] = view_x[None]
    else:
        time_z = torch.linspace(-0.2, 0.2, time, device = device)
        translations[..., 0] = view_x[None, :, None]
        translations[..., 2] = 2.5 + time_z[None, None, :]

    return intrinsics, rotations, translations

def make_small_d4rt(image_size = 32, time = 4, **kwargs):
    from d4rt import D4RT

    return D4RT(
        dim = 64,
        video_image_size = image_size,
        video_patch_size = 8,
        video_max_time_len = time,
        enc_depth = 2,
        dec_depth = 2,
        enc_heads = 4,
        enc_dim_head = 16,
        dec_heads = 4,
        dec_dim_head = 16,
        **kwargs
    )

def make_queries(batch, views, time, image_size = 32, num_queries = 5, device = 'cpu'):
    import torch

    return dict(
        coors = torch.randint(0, image_size, (batch, num_queries, 2), device = device),
        time_src = torch.randint(0, time, (batch, num_queries), device = device),
        time_tgt = torch.randint(0, time, (batch, num_queries), device = device),
        time_camera = torch.randint(0, time, (batch, num_queries), device = device),
        view_src = torch.randint(0, views, (batch, num_queries), device = device),
        view_camera = torch.randint(0, views, (batch, num_queries), device = device)
    )

def test_world_rope_enablement_rules():
    import torch
    from d4rt import WorldRoPE

    m_single = make_small_d4rt()
    assert not m_single.cross_video_attn and not m_single.use_world_rope
    assert not any(isinstance(m, WorldRoPE) for m in m_single.modules())

    m_multi = make_small_d4rt(video_max_views = 3)
    assert m_multi.cross_video_attn and m_multi.use_world_rope
    assert sum(isinstance(m, WorldRoPE) for m in m_multi.modules()) == 2

    m_no_cv = make_small_d4rt(video_max_views = 3, cross_video_attn = False)
    assert not m_no_cv.cross_video_attn and not m_no_cv.use_world_rope
    assert not any(isinstance(m, WorldRoPE) for m in m_no_cv.modules())

    m_pose_free = make_small_d4rt(video_max_views = 3, cross_video_attn = True, use_world_rope = False)
    assert m_pose_free.cross_video_attn and not m_pose_free.use_world_rope
    assert not any(isinstance(m, WorldRoPE) for m in m_pose_free.modules())

    with pytest.raises(AssertionError):
        make_small_d4rt(video_max_views = 1, cross_video_attn = True)

    with pytest.raises(AssertionError):
        make_small_d4rt(video_max_views = 1, use_world_rope = True)

    with pytest.raises(AssertionError):
        make_small_d4rt(video_max_views = 3, cross_video_attn = False, use_world_rope = True)

    videos = torch.randn(1, 3, 4, 3, 32, 32)
    coors = torch.randint(0, 32, (1, 4, 2))
    t = torch.randint(0, 4, (1, 4))

    with pytest.raises(AssertionError):
        m_multi(videos, coors = coors, time_src = t, time_tgt = t, time_camera = t)

    assert m_multi(videos[:, 0], coors = coors, time_src = t, time_tgt = t, time_camera = t).shape == (1, 4, 3)
    assert m_multi(videos[:, :1], coors = coors, time_src = t, time_tgt = t, time_camera = t).shape == (1, 4, 3)

@param('time_varying_cameras', (False, True))
@param('mixed', (False, True))
@param('use_vo_rot', (False, True))
@param('encode_spatial_motion', (False, True))
def test_multiview_world_rope(time_varying_cameras, mixed, use_vo_rot, encode_spatial_motion):
    import torch
    from d4rt import WorldRoPE

    torch.manual_seed(0)

    b, v, t, size = 2, 3, 4, 32
    videos = torch.randn(b, v, t, 3, size, size)
    cameras = make_video_cameras(b, v, time = t if time_varying_cameras else None, image_size = size)
    queries = make_queries(b, v, t, size)
    points = torch.randn(b, 5, 3)

    model = make_small_d4rt(
        image_size = size,
        time = t,
        video_max_views = v,
        encode_spatial_motion = encode_spatial_motion,
        world_rope_kwargs = dict(mixed = mixed, use_vo_rot = use_vo_rot)
    )

    loss = model(videos, cameras = cameras, points = points, **queries)
    assert torch.isfinite(loss)
    loss.backward()

    world_rope0 = next(m for m in model.modules() if isinstance(m, WorldRoPE))
    assert world_rope0.to_gmm.weight.grad.abs().sum() > 0
    assert model.view_src_embed.grad.abs().sum() > 0
    assert model.view_camera_embed.grad.abs().sum() > 0
    assert model.context_view_embed.grad.abs().sum() > 0

    pred = model(videos, cameras = cameras, **queries)
    assert pred.shape == (b, 5, 3) and torch.isfinite(pred).all()

    encoded, intermediates = model.video_encoder(videos, cameras = cameras, return_hiddens = True)
    assert encoded.shape == (b, v, t, 16, 64)
    assert isinstance(intermediates.hiddens, list)

@param('time_varying_cameras', (False, True))
def test_multiview_cameras_masking_ar_and_flow_matching(time_varying_cameras):
    import torch
    from d4rt.d4rt import LossBreakdown, exists

    torch.manual_seed(0)

    b, v, t, size = 2, 3, 4, 32
    videos = torch.randn(b, v, t, 3, size, size)
    intrinsics, rotations, translations = make_video_cameras(b, v, time = t if time_varying_cameras else None, image_size = size)
    queries = make_queries(b, v, t, size)

    intrinsics_4 = torch.stack((
        intrinsics[..., 0, 0],
        intrinsics[..., 1, 1],
        intrinsics[..., 0, 2],
        intrinsics[..., 1, 2]
    ), dim = -1)

    view_angles = torch.linspace(-0.4, 0.4, v)
    angles = (
        (view_angles[:, None] + torch.linspace(-0.1, 0.1, t)[None, :])[None].expand(b, v, t)
        if time_varying_cameras else
        view_angles[None].expand(b, v)
    )
    zeros = torch.zeros_like(angles)
    quats = torch.stack((torch.cos(angles * 0.5), zeros, torch.sin(angles * 0.5), zeros), dim = -1)

    w2c = torch.eye(4).expand(*translations.shape[:-1], 4, 4).clone()
    w2c[..., :3, :3] = rotations
    w2c[..., :3, 3] = translations

    model = make_small_d4rt(image_size = size, time = t, video_max_views = v).eval()

    with torch.no_grad():
        out_mat = model(videos, cameras = (intrinsics, rotations, translations), **queries)
        out_vec4 = model(videos, cameras = (intrinsics_4, quats, translations), **queries)
        out_w2c = model(videos, cameras = (intrinsics, w2c), **queries)

        assert torch.allclose(out_mat, out_vec4, atol = 1e-5)
        assert torch.allclose(out_mat, out_w2c, atol = 1e-5)

        if time_varying_cameras:
            out_mixed = model(videos, cameras = (intrinsics[:, :, 0], rotations, translations), **queries)
            assert torch.allclose(out_mat, out_mixed, atol = 1e-5)

    # variable view_lens, 1D/2D video_lens, query_lens with singular all-zero padded cameras

    intrinsics_pad = intrinsics.clone()
    intrinsics_pad[0, 2].zero_()
    if time_varying_cameras:
        intrinsics_pad[0, :, 3].zero_()

    fm_ar_model = make_small_d4rt(
        image_size = size,
        time = t,
        video_max_views = v,
        video_time_causal_depth = 1,
        video_has_latent_ar_module = True,
        dec_use_flow_matching = True,
        encode_spatial_motion = True
    )

    points = torch.randn(b, 5, 3)
    view_lens = torch.tensor([2, 3])
    video_lens_1d = torch.tensor([3, 4])
    video_lens_2d = torch.tensor([[3, 2, 2], [4, 3, 4]])
    query_lens = torch.tensor([3, 5])

    loss, breakdown = fm_ar_model(
        videos,
        cameras = (intrinsics_pad, rotations, translations),
        view_lens = view_lens,
        video_lens = video_lens_1d,
        query_lens = query_lens,
        points = points,
        calc_ar_loss = True,
        return_loss_breakdown = True,
        **queries
    )
    assert isinstance(breakdown, LossBreakdown)
    assert exists(breakdown.ar_loss) and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in fm_ar_model.parameters() if p.grad is not None)

    pred_fm = fm_ar_model(
        videos,
        cameras = (intrinsics_pad, rotations, translations),
        view_lens = view_lens,
        video_lens = video_lens_2d,
        query_lens = query_lens,
        **queries
    )
    assert pred_fm.shape == (b, 5, 3) and torch.isfinite(pred_fm).all()

    # causal temporal leakage check

    fm_ar_model.eval()
    videos_future_perturbed = videos.clone()
    videos_future_perturbed[:, :, -1] += 5.0

    with torch.no_grad():
        _, inter1 = fm_ar_model.video_encoder(videos, cameras = (intrinsics, rotations, translations), return_hiddens = True)
        _, inter2 = fm_ar_model.video_encoder(videos_future_perturbed, cameras = (intrinsics, rotations, translations), return_hiddens = True)

    assert torch.allclose(inter1.last_causal_hidden[:, :, :t - 2], inter2.last_causal_hidden[:, :, :t - 2], atol = 1e-5)

@param('time_varying_cameras', (False, True))
def test_multiview_se3_invariance_and_view_permutation_equivariance(time_varying_cameras):
    import torch

    torch.manual_seed(0)

    b, v, t, size = 1, 3, 4, 32
    videos = torch.randn(b, v, t, 3, size, size)
    intrinsics, rotations, translations = make_video_cameras(b, v, time = t if time_varying_cameras else None, image_size = size)
    queries = make_queries(b, v, t, size)

    model = make_small_d4rt(image_size = size, time = t, video_max_views = v).eval()

    angle = torch.tensor(0.73)
    c, s = angle.cos(), angle.sin()
    rot_aug = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    trans_aug = torch.tensor([5., -3., 4.])

    rot_shift = rotations @ rot_aug.T
    trans_shift = translations - (rot_shift @ trans_aug)

    with torch.no_grad():
        enc1 = model.video_encoder(videos, cameras = (intrinsics, rotations, translations))
        enc2 = model.video_encoder(videos, cameras = (intrinsics, rot_shift, trans_shift))
        assert torch.allclose(enc1, enc2, atol = 1e-4)

        pred1 = model(videos, cameras = (intrinsics, rotations, translations), **queries)
        pred2 = model(videos, cameras = (intrinsics, rot_shift, trans_shift), **queries)
        assert torch.allclose(pred1, pred2, atol = 1e-4)

        perm = torch.tensor([2, 0, 1])
        enc_perm = model.video_encoder(
            videos[:, perm],
            cameras = (intrinsics[:, perm], rotations[:, perm], translations[:, perm])
        )
        assert torch.allclose(enc_perm, enc1[:, perm], atol = 1e-4)

        videos_v1_mod = videos.clone()
        videos_v1_mod[:, 1] += 3.0
        enc_mod = model.video_encoder(videos_v1_mod, cameras = (intrinsics, rotations, translations))
        assert (enc_mod[:, 0] - enc1[:, 0]).abs().max() > 1e-3

@param('cross_video_attn', (False, True))
@param('encode_spatial_motion', (False, True))
def test_multiview_pose_free_and_independent_views(cross_video_attn, encode_spatial_motion):
    import torch

    torch.manual_seed(0)

    b, v, t, size = 2, 3, 4, 32
    videos = torch.randn(b, v, t, 3, size, size)
    queries = make_queries(b, v, t, size)
    points = torch.randn(b, 5, 3)

    model = make_small_d4rt(
        image_size = size,
        time = t,
        video_max_views = v,
        cross_video_attn = cross_video_attn,
        use_world_rope = False,
        encode_spatial_motion = encode_spatial_motion
    )

    loss = model(
        videos,
        view_lens = torch.tensor([2, 3]),
        video_lens = torch.tensor([3, 4]),
        points = points,
        **queries
    )
    loss.backward()

    model.eval()
    with torch.no_grad():
        enc1 = model.video_encoder(videos)
        videos_v1_mod = videos.clone()
        videos_v1_mod[:, 1] += 3.0
        enc2 = model.video_encoder(videos_v1_mod)

        diff_v0 = (enc2[:, 0] - enc1[:, 0]).abs().max().item()
        assert diff_v0 > 1e-3 if cross_video_attn else diff_v0 < 1e-6
