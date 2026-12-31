import contextlib
import math

import torch
import torch.nn as nn
import torch.utils.checkpoint
import MinkowskiEngine as ME
import torch.nn.functional as F

class SparseGaussianHead(nn.Module):
    def __init__(
        self,
        in_channels=164,
        out_channels=38,
        *,
        num_surfaces: int = 1,
        parameters_per_surface: int | None = None,
        stable_initialization: bool = False,
        initial_opacity: float = 0.02,
        initial_scale_raw: float = 0.0,
        rotation_identity_residual: bool = False,
    ):

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_gaussian_parameters = out_channels
        self.num_surfaces = num_surfaces
        self.parameters_per_surface = parameters_per_surface
        self.stable_initialization = stable_initialization
        
        self.conv1 = ME.MinkowskiConvolution(
            in_channels, 
            out_channels, 
            kernel_size=3,
            stride=1,
            dimension=3
        )
        self.act = ME.MinkowskiGELU()
        self.conv2 = ME.MinkowskiConvolution(
            out_channels, 
            out_channels, 
            kernel_size=3,
            stride=1,
            bias=stable_initialization,
            dimension=3
        )
    
        self.init_weights()
        if stable_initialization:
            self._init_stable_output(
                initial_opacity=initial_opacity,
                initial_scale_raw=initial_scale_raw,
                rotation_identity_residual=rotation_identity_residual,
            )
    
    def forward(self, sparse_input: ME.SparseTensor):
  
        x = self.conv1(sparse_input)
        x = self.act(x)
        x = self.conv2(x)
        return x
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, ME.MinkowskiConvolution):
                try:
                    ME.utils.kaiming_normal_(m.kernel,
                                                mode='fan_out',
                                                nonlinearity='relu')
                except Exception:
                    nn.init.kaiming_normal_(m.kernel, mode='fan_out', nonlinearity='relu')
             
                if hasattr(m, 'bias') and m.bias is not None:
                    try:
                        nn.init.constant_(m.bias, 0)
                    except Exception:
                        pass
            elif isinstance(m, ME.MinkowskiBatchNorm):
                if hasattr(m, 'bn'):
                    try:
                        nn.init.constant_(m.bn.weight, 1)
                        nn.init.constant_(m.bn.bias, 0)
                    except Exception:
                        pass

    def _init_stable_output(
        self,
        *,
        initial_opacity: float,
        initial_scale_raw: float,
        rotation_identity_residual: bool,
    ) -> None:
        if not 0 < initial_opacity < 1:
            raise ValueError("initial_opacity must lie strictly between 0 and 1")
        if self.num_surfaces <= 0:
            raise ValueError("num_surfaces must be positive")
        parameters_per_surface = self.parameters_per_surface
        if parameters_per_surface is None:
            if self.out_channels % self.num_surfaces:
                raise ValueError(
                    "out_channels must be divisible by num_surfaces for stable "
                    "Gaussian initialization"
                )
            parameters_per_surface = self.out_channels // self.num_surfaces
        if parameters_per_surface < 11:
            raise ValueError(
                "Gaussian layout must contain opacity, offset, scale, and rotation"
            )
        if parameters_per_surface * self.num_surfaces != self.out_channels:
            raise ValueError(
                "parameters_per_surface * num_surfaces must equal out_channels"
            )
        if self.conv2.bias is None:
            raise RuntimeError("stable Gaussian initialization requires final bias")

        with torch.no_grad():
            self.conv2.kernel.zero_()
            bias = self.conv2.bias.reshape(-1)
            bias.zero_()
            opacity_logit = math.log(initial_opacity / (1 - initial_opacity))
            for surface_idx in range(self.num_surfaces):
                base = surface_idx * parameters_per_surface
                bias[base] = opacity_logit
                bias[base + 4 : base + 7] = initial_scale_raw
                if not rotation_identity_residual:
                    # Quaternion convention is xyzw.
                    bias[base + 10] = 1






class AttentionBlock(nn.Module):
    """基于Flash Attention的AttentionBlock"""
    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        norm_track_running_stats=True,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert channels % num_head_channels == 0, (
                f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}")
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        
        self.norm = ME.MinkowskiBatchNorm(
            channels,
            track_running_stats=norm_track_running_stats,
        )
        
        self.qkv = ME.MinkowskiLinear(channels, channels * 3)
        self.proj_out = ME.MinkowskiLinear(channels, channels)

    def _attention(self, qkv: torch.Tensor):
        length, width = qkv.shape
        ch = width // (3 * self.num_heads)
        qkv = qkv.reshape(length, self.num_heads, 3 * ch).unsqueeze(0)
        qkv = qkv.permute(0, 2, 1, 3)  # (1, num_heads, length, 3 * ch)
        q, k, v = qkv.chunk(3, dim=-1)  # (1, num_heads, length, ch)
        
        if hasattr(F, 'scaled_dot_product_attention'):
            with torch.backends.cuda.sdp_kernel(enable_math=False):
                values = F.scaled_dot_product_attention(q, k, v)[0]
        else:
            values = F.scaled_dot_product_attention(q, k, v)[0]
        
        values = values.permute(1, 0, 2).reshape(length, -1)
        return values

    def forward(self, x: ME.SparseTensor):
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm)
        
        feature_dense = self._attention(qkv.F)
        feature = ME.SparseTensor(
            features=feature_dense,
            coordinate_map_key=qkv.coordinate_map_key,
            coordinate_manager=qkv.coordinate_manager
        )
        
        output = self.proj_out(feature)
        return output + x 

class SparseConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        norm_track_running_stats=True,
    ):
        super().__init__()
        self.conv = ME.MinkowskiConvolution(
            in_channels, out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            dimension=3
        )
        self.norm = ME.MinkowskiBatchNorm(
            out_channels,
            track_running_stats=norm_track_running_stats,
        )
        self.act = ME.MinkowskiReLU(inplace=True)
        
    def forward(self, x: ME.SparseTensor):
        return self.act(self.norm(self.conv(x)))

class SparseUpConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=2,
        norm_track_running_stats=True,
        apply_act=True,
    ):
        super().__init__()
        self.upconv = ME.MinkowskiConvolutionTranspose(
            in_channels, out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            dimension=3
        )
        self.norm = ME.MinkowskiBatchNorm(
            out_channels,
            track_running_stats=norm_track_running_stats,
        )
        self.act = ME.MinkowskiReLU(inplace=True) if apply_act else nn.Identity()
        
    def forward(self, x: ME.SparseTensor):
        return self.act(self.norm(self.upconv(x)))

@contextlib.contextmanager
def suspended_running_stats(module: nn.Module):
    """Stop BatchNorm folding its momentum in a second time during recompute.

    Without this, a checkpointed block updates its running mean, variance and
    batch counter twice per optimiser step -- invisible during training, and
    wrong at eval, which is the only consumer of those buffers.

    The suppression is a snapshot and a restore rather than a temporary
    ``track_running_stats = False``.  Clearing the flag would be the obvious
    way, and it does leave the output identical because a BatchNorm in training
    mode always normalises with the batch statistics; but it changes which
    tensors the normalisation hands to autograd, and
    ``torch.utils.checkpoint`` compares the recompute's saved tensors against
    the forward's and refuses the mismatch.  Snapshotting leaves the arithmetic
    of both passes byte for byte the same and simply undoes the second write.

    ``SparseResidualPyramid`` refuses the checkpoint/tracking combination
    outright rather than suppressing it.  That guard predates this helper and
    is left alone on purpose: it protects an arm whose numbers are already
    sealed, and relaxing it would change that arm's surface for no gain here.
    """

    tracked = [
        submodule
        for submodule in module.modules()
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm)
        and submodule.track_running_stats
    ]
    saved = [
        [
            None if buffer is None else buffer.detach().clone()
            for buffer in (
                submodule.running_mean,
                submodule.running_var,
                submodule.num_batches_tracked,
            )
        ]
        for submodule in tracked
    ]
    try:
        yield
    finally:
        for submodule, buffers in zip(tracked, saved):
            for buffer, original in zip(
                (
                    submodule.running_mean,
                    submodule.running_var,
                    submodule.num_batches_tracked,
                ),
                buffers,
            ):
                if buffer is not None and original is not None:
                    buffer.copy_(original)


def checkpoint_sparse(function, *sparse_inputs, running_stats_owner=None):
    """Run ``function`` over sparse tensors, recomputing its interior in backward.

    ``torch.utils.checkpoint`` only tracks tensors and an ``ME.SparseTensor`` is
    not one, so only the feature matrices cross the boundary.  The coordinate
    map key and its manager are carried around it by reference: rebuilding a
    sparse tensor from an existing key inserts no coordinates and reuses the
    cached kernel maps, so the recompute costs one arithmetic pass and no
    re-voxelization.  The output's key is captured on the way out for the same
    reason -- a block may change stride, and the caller needs the real key, not
    the input's.

    ``running_stats_owner`` is the module whose BatchNorms ``function`` runs;
    its buffers are frozen for the recompute call only.  See
    :func:`suspended_running_stats`.  Passing ``None`` means the caller has
    asserted there are no tracking buffers to double-update.
    """

    keys = [sparse.coordinate_map_key for sparse in sparse_inputs]
    managers = [sparse.coordinate_manager for sparse in sparse_inputs]
    captured: dict[str, object] = {}
    state = {"already_ran": False}

    def run(*features: torch.Tensor) -> torch.Tensor:
        rebuilt = [
            ME.SparseTensor(
                features=feature,
                coordinate_map_key=key,
                coordinate_manager=manager,
            )
            for feature, key, manager in zip(features, keys, managers)
        ]
        recomputing = state["already_ran"]
        state["already_ran"] = True
        if recomputing and running_stats_owner is not None:
            with suspended_running_stats(running_stats_owner):
                output = function(*rebuilt)
        else:
            output = function(*rebuilt)
        captured["key"] = output.coordinate_map_key
        captured["manager"] = output.coordinate_manager
        return output.F

    output_features = torch.utils.checkpoint.checkpoint(
        run,
        *(sparse.F for sparse in sparse_inputs),
        use_reentrant=False,
    )
    return ME.SparseTensor(
        features=output_features,
        coordinate_map_key=captured["key"],
        coordinate_manager=captured["manager"],
    )


class SparseUNetWithAttention(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks=4,
        base_channels=64,
        use_attention=False,
        norm_track_running_stats=True,
        checkpoint_blocks=False,
        signed_residual=False,
    ):
        super().__init__()
        if not isinstance(checkpoint_blocks, bool):
            raise ValueError("checkpoint_blocks must be a bool")
        self.checkpoint_blocks = checkpoint_blocks
        if (
            isinstance(num_blocks, bool)
            or not isinstance(num_blocks, int)
            or num_blocks <= 0
        ):
            raise ValueError("num_blocks must be a positive integer")
        if (
            isinstance(base_channels, bool)
            or not isinstance(base_channels, int)
            or base_channels <= 0
        ):
            raise ValueError("base_channels must be a positive integer")
        self.encoders = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList() 
        self.use_attention = use_attention
        
        self.encoder_channels = []
        
        current_ch = in_channels
        for i in range(num_blocks):
            out_ch = base_channels * (2 ** i)
            self.encoders.append(
                SparseConvBlock(
                    current_ch,
                    out_ch,
                    kernel_size=3,
                    stride=2,
                    norm_track_running_stats=norm_track_running_stats,
                )
            )
            self.encoder_channels.append(out_ch)  
            current_ch = out_ch

      
        bottleneck_in = current_ch
        bottleneck_out = bottleneck_in * 2
        
        self.bottleneck = nn.ModuleList()
        self.bottleneck.append(
            SparseConvBlock(
                bottleneck_in,
                bottleneck_out,
                kernel_size=3,
                stride=2,
                norm_track_running_stats=norm_track_running_stats,
            )
        )
        
        if use_attention:
            self.bottleneck.append(
                AttentionBlock(
                    bottleneck_out,
                    norm_track_running_stats=norm_track_running_stats,
                )
            )
        
        self.bottleneck.append(
            SparseConvBlock(
                bottleneck_out,
                bottleneck_out,
                kernel_size=3,
                stride=1,
                norm_track_running_stats=norm_track_running_stats,
            )
        )

        current_decoder_ch = bottleneck_out
        
        for i in range(num_blocks):
            decoder_out = self.encoder_channels[-1-i]
            
            upconv = SparseUpConvBlock(
                current_decoder_ch,
                decoder_out,
                kernel_size=3,
                stride=2,
                norm_track_running_stats=norm_track_running_stats,
            )
            
            after_cat = ME.MinkowskiConvolution(
                decoder_out + self.encoder_channels[-1-i], 
                decoder_out, 
                kernel_size=1, 
                stride=1, 
                dimension=3
            )
            
            self.decoder_blocks.append(nn.ModuleList([upconv, after_cat]))
            
            current_decoder_ch = decoder_out

        self.final_upsample = SparseUpConvBlock(
            self.encoder_channels[0],
            out_channels,
            kernel_size=3,
            stride=2,
            norm_track_running_stats=norm_track_running_stats,
            apply_act=(not signed_residual),
        )

    def forward(self, x: ME.SparseTensor):
        # Block granularity, not whole-trunk granularity.  Checkpointing the
        # trunk as one segment moves the forward peak into backward unchanged,
        # because the recompute rebuilds every level at once and holds them all
        # while the gradient walks back through them; at 32 context views that
        # simply relocated the ctx32 OOM.  Segmenting per block caps the
        # recompute at one level's interior, and what survives forward is the
        # level boundaries -- which the skip connections force us to keep
        # regardless.
        checkpointing = (
            self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        )

        def run(segment, *inputs, owner=None):
            if not checkpointing:
                return segment(*inputs)
            return checkpoint_sparse(
                segment,
                *inputs,
                running_stats_owner=segment if owner is None else owner,
            )

        encoder_outputs = []

        for encoder in self.encoders:
            x = run(encoder, x)
            encoder_outputs.append(x)

        for layer in self.bottleneck:
            x = run(layer, x)

        for i, decoder_block in enumerate(self.decoder_blocks):
            upconv, after_cat = decoder_block

            x = run(upconv, x)

            enc_index = len(encoder_outputs) - i - 1
            if enc_index >= 0 and enc_index < len(encoder_outputs):
                # The concatenation is inside the segment so its result is
                # freed too; it is the widest tensor at this level.
                x = run(
                    lambda up, skip, layer=after_cat: layer(ME.cat(up, skip)),
                    x,
                    encoder_outputs[enc_index],
                    owner=after_cat,
                )

        output = run(self.final_upsample, x)
        del encoder_outputs

        return output


class SparseResidualBlock(nn.Module):
    """Coordinate-preserving residual block with a dilated 3D receptive field."""

    def __init__(
        self,
        channels: int,
        *,
        dilation: int,
        norm_track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if (
            isinstance(channels, bool)
            or not isinstance(channels, int)
            or channels <= 0
        ):
            raise ValueError("channels must be a positive integer")
        if (
            isinstance(dilation, bool)
            or not isinstance(dilation, int)
            or dilation <= 0
        ):
            raise ValueError("dilation must be a positive integer")
        self.dilation = dilation
        self.conv1 = ME.MinkowskiConvolution(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            dilation=dilation,
            bias=False,
            dimension=3,
        )
        self.norm1 = ME.MinkowskiBatchNorm(
            channels,
            track_running_stats=norm_track_running_stats,
        )
        self.act = ME.MinkowskiReLU(inplace=True)
        self.conv2 = ME.MinkowskiConvolution(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            dilation=dilation,
            bias=False,
            dimension=3,
        )
        self.norm2 = ME.MinkowskiBatchNorm(
            channels,
            track_running_stats=norm_track_running_stats,
        )

    @staticmethod
    def _residual_sum(
        identity: ME.SparseTensor,
        residual: ME.SparseTensor,
    ) -> ME.SparseTensor:
        if not torch.equal(identity.C, residual.C):
            raise RuntimeError("Sparse residual block changed voxel coordinates")
        if identity.F.shape != residual.F.shape:
            raise RuntimeError("Sparse residual block changed the channel contract")
        return ME.SparseTensor(
            features=identity.F + residual.F,
            coordinate_map_key=identity.coordinate_map_key,
            coordinate_manager=identity.coordinate_manager,
        )

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        residual = self.act(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        return self.act(self._residual_sum(x, residual))


class SparseResidualPyramid(nn.Module):
    """Dilated sparse ResNet pyramid that preserves every input voxel row."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        base_channels: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 2, 1),
        norm_track_running_stats: bool = True,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("base_channels", base_channels),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        if not dilations or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in dilations
        ):
            raise ValueError("dilations must contain positive integers")

        if not isinstance(checkpoint_blocks, bool):
            raise ValueError("checkpoint_blocks must be a bool")
        if checkpoint_blocks and norm_track_running_stats:
            # Recomputation runs each block's forward a second time, and a
            # tracking BatchNorm would fold its momentum into the running
            # statistics twice per step.  That is silent -- training looks
            # fine and only eval, which is the sole consumer of those buffers,
            # is wrong.  Refuse the combination instead of shipping it.
            raise ValueError(
                "checkpoint_blocks requires norm_track_running_stats=False, "
                "because recomputation would update the running statistics twice"
            )

        self.dilations = tuple(dilations)
        self.out_channels = out_channels
        self.checkpoint_blocks = checkpoint_blocks
        self.input_projection = ME.MinkowskiConvolution(
            in_channels,
            base_channels,
            kernel_size=1,
            stride=1,
            bias=False,
            dimension=3,
        )
        self.input_norm = ME.MinkowskiBatchNorm(
            base_channels,
            track_running_stats=norm_track_running_stats,
        )
        self.input_act = ME.MinkowskiReLU(inplace=True)
        self.blocks = nn.ModuleList(
            [
                SparseResidualBlock(
                    base_channels,
                    dilation=dilation,
                    norm_track_running_stats=norm_track_running_stats,
                )
                for dilation in self.dilations
            ]
        )
        self.output_projection = ME.MinkowskiConvolution(
            base_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            bias=True,
            dimension=3,
        )

    @staticmethod
    def _block_features(
        block: "SparseResidualBlock",
        key,
        manager,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Run one block on a bare feature matrix.

        ``torch.utils.checkpoint`` only tracks tensors, and an
        ``ME.SparseTensor`` is not one.  Every block here is stride 1 and the
        pyramid already refuses to let coordinates change, so the coordinate
        map is loop-invariant and can be carried around checkpointing rather
        than through it -- rebuilding the sparse tensor from the same key and
        manager reuses the cached kernel maps, so recomputation costs one
        convolution pass and no re-voxelization.
        """

        return block(
            ME.SparseTensor(
                features=features,
                coordinate_map_key=key,
                coordinate_manager=manager,
            )
        ).F

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        input_coordinates = x.C
        output = self.input_act(self.input_norm(self.input_projection(x)))
        if self.checkpoint_blocks:
            # One saved activation per block instead of the six each block
            # holds internally.  The blocks all run at the full voxel count,
            # so on the MoGe-3 shell (up to 3,932,160 voxels at ctx32) that is
            # the difference between fitting beside the frozen 1B frontend and
            # not; see the arm's config for the measured numbers.
            features = output.F
            for block in self.blocks:
                features = torch.utils.checkpoint.checkpoint(
                    self._block_features,
                    block,
                    output.coordinate_map_key,
                    output.coordinate_manager,
                    features,
                    use_reentrant=False,
                )
            output = ME.SparseTensor(
                features=features,
                coordinate_map_key=output.coordinate_map_key,
                coordinate_manager=output.coordinate_manager,
            )
        else:
            for block in self.blocks:
                output = block(output)
        output = self.output_projection(output)
        if not torch.equal(output.C, input_coordinates):
            raise RuntimeError("Sparse residual pyramid changed voxel coordinates")
        if output.F.shape != (x.F.shape[0], self.out_channels):
            raise RuntimeError("Sparse residual pyramid changed the output contract")
        return ME.SparseTensor(
            features=output.F,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


class SparseMetricConvNeXtBlock(nn.Module):
    """One coordinate-preserving block whose reach is set in world units.

    The block is a sparse ConvNeXt block: a depthwise 3x3x3 convolution for
    geometry, a per-voxel LayerNorm, an inverted-bottleneck MLP with GELU, a
    LayerScale, and a residual add.  Three of those choices are load-bearing
    here rather than fashionable.

    DEPTHWISE, SO WIDTH IS AFFORDABLE.  A dense sparse convolution costs
    ``27 * C_in * C_out`` per voxel; the depthwise one costs ``27 * C`` and the
    pointwise pair costs ``8 * C ** 2``.  At the widths a coordinate-preserving
    trunk needs, that is the difference between a trunk that fits in a step and
    one that does not.

    PER-VOXEL LAYERNORM, NOT BATCHNORM.  Every other sparse module in this file
    normalises across the voxel axis, which under DDP makes a voxel's features
    depend on which other voxels happened to land in the same batch, and which
    carries running statistics that only evaluation reads -- the failure mode
    ``SparseResidualPyramid`` refuses ``checkpoint_blocks`` over.  LayerNorm over
    the channel axis has neither property: it is a function of the voxel alone,
    it is exact under gradient checkpointing, and it needs no synchronisation.

    NO STRIDE.  The block returns rows on exactly the coordinates it was given,
    asserted rather than assumed.  A trunk that strides has nothing to hand a
    per-voxel subdivision head, which is the whole reason this class exists.

    ``dilation`` is in units of the lattice the sparse tensor lives on, and the
    trunk that owns this block is what converts a world-scale reach into it.
    """

    def __init__(
        self,
        channels: int,
        *,
        dilation: int,
        mlp_ratio: int = 4,
        layer_scale_init: float = 1.0e-6,
    ) -> None:
        super().__init__()
        for name, value in (("channels", channels), ("dilation", dilation), ("mlp_ratio", mlp_ratio)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(layer_scale_init, float) or layer_scale_init <= 0:
            raise ValueError("layer_scale_init must be a positive float")
        self.dilation = dilation
        self.depthwise = ME.MinkowskiChannelwiseConvolution(
            channels,
            kernel_size=3,
            stride=1,
            dilation=dilation,
            bias=False,
            dimension=3,
        )
        hidden = channels * mlp_ratio
        self.norm = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, channels)
        # LayerScale initialised small, so a freshly built trunk is close to the
        # identity on its stem output and the blocks earn their contribution.
        self.layer_scale = nn.Parameter(torch.full((channels,), layer_scale_init))

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        spatial = self.depthwise(x)
        if not torch.equal(spatial.C, x.C):
            raise RuntimeError("Sparse metric block changed voxel coordinates")
        residual = self.fc2(self.act(self.fc1(self.norm(spatial.F))))
        return ME.SparseTensor(
            features=x.F + self.layer_scale * residual,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


class SparseMetricConvNeXt(nn.Module):
    """Coordinate-preserving sparse trunk whose receptive field is metric.

    Report section 20.222, arm AV-B.  It replaces ``SparseUNetWithAttention``
    for two reasons, one of which is a defect the repository has already
    written down and not yet fixed.

    THE DEFECT.  ``me_fea._subdivide_low_covisibility_voxels`` puts cells of two
    different sizes on **one shared integer lattice at the fine edge**, and its
    own docstring states the consequence: "the sparse backbone's kernels span
    ``1 / factor`` of the world distance they spanned in L3-A".  Refining the
    lattice by two therefore halves the trunk's world-space reach, silently,
    for every arm that subdivides.  Arm CV paid that cost together with its
    count regression, and nothing in its design separated the two.  This trunk
    takes the reach out of the lattice's hands: ``metric_dilations`` is written
    in units of the *coarse* edge ``e0``, and the lattice dilation actually
    handed to Minkowski is ``metric_dilation * lattice_factor``.  A trunk on a
    twice-finer lattice dilates twice as far and covers the same metres.

    THE STRUCTURAL REASON.  A stride-2 hierarchy reaches far by discarding
    voxels, and a per-voxel subdivision head has to emit a logit for every
    occupied voxel it was given.  Dilation buys the same reach on the rows
    themselves: with ``metric_dilations = (1, 2, 4, 8, 8, 4, 2, 1)`` the trunk
    reaches ``+-30`` coarse edges without dropping a single row.  The schedule
    rises and falls rather than only rising, which is what keeps the dilated
    kernels' sampling grids from aliasing against each other.

    WHAT IT IS NOT.  It is not adaptive.  On a uniform lattice ``lattice_factor``
    is 1 and every voxel is the same size, so this trunk is a drop-in
    replacement for the UNet and nothing more -- which is exactly what makes
    AV-B a single-variable arm.  The adaptivity is AV-R's, and this class exists
    so that AV-R has something to build on that does not fight it.

    ``in_channels`` and ``out_channels`` are the encoder's contract and are
    equal in every arm that uses this; the trunk does not require it, but it
    does require that it returns one row per input row on the same coordinates.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        base_channels: int = 64,
        metric_dilations: tuple[int, ...] = (1, 2, 4, 8, 8, 4, 2, 1),
        lattice_factor: int = 1,
        mlp_ratio: int = 4,
        layer_scale_init: float = 1.0e-6,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("base_channels", base_channels),
            ("lattice_factor", lattice_factor),
            ("mlp_ratio", mlp_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not metric_dilations or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in metric_dilations
        ):
            raise ValueError("metric_dilations must contain positive integers")
        if not isinstance(checkpoint_blocks, bool):
            raise ValueError("checkpoint_blocks must be a bool")

        self.out_channels = out_channels
        self.metric_dilations = tuple(metric_dilations)
        self.lattice_factor = lattice_factor
        self.checkpoint_blocks = checkpoint_blocks
        #: What each block is actually handed.  Kept as an attribute because it
        #: is the claim this class makes, and a test reads it rather than
        #: re-deriving it.
        self.lattice_dilations = tuple(
            dilation * lattice_factor for dilation in self.metric_dilations
        )
        self.stem = ME.MinkowskiLinear(in_channels, base_channels)
        self.stem_norm = nn.LayerNorm(base_channels)
        self.blocks = nn.ModuleList(
            [
                SparseMetricConvNeXtBlock(
                    base_channels,
                    dilation=dilation,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                )
                for dilation in self.lattice_dilations
            ]
        )
        self.final_norm = nn.LayerNorm(base_channels)
        self.head = ME.MinkowskiLinear(base_channels, out_channels)

    @property
    def metric_reach_in_coarse_edges(self) -> int:
        """How far the trunk reaches, in units of the coarse edge ``e0``.

        One 3x3x3 kernel at metric dilation ``d`` reaches ``d`` coarse edges per
        axis, and the blocks compose additively.  This is the quantity the
        design holds fixed against ``lattice_factor``, so it is computed from
        ``metric_dilations`` and never from ``lattice_dilations``.
        """

        return sum(self.metric_dilations)

    @staticmethod
    def _block_features(
        block: "SparseMetricConvNeXtBlock",
        key,
        manager,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Run one block on a bare feature matrix, for gradient checkpointing.

        Same trick and same justification as ``SparseResidualPyramid``: an
        ``ME.SparseTensor`` is not a tensor, every block is stride 1 and refuses
        to move coordinates, so the coordinate map is loop-invariant and can be
        carried around the checkpoint rather than through it.  Unlike the
        pyramid there is no BatchNorm to double-update, so this trunk places no
        condition on the normalisation when checkpointing is on.
        """

        return block(
            ME.SparseTensor(
                features=features,
                coordinate_map_key=key,
                coordinate_manager=manager,
            )
        ).F

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        input_coordinates = x.C
        output = self.stem(x)
        output = ME.SparseTensor(
            features=self.stem_norm(output.F),
            coordinate_map_key=output.coordinate_map_key,
            coordinate_manager=output.coordinate_manager,
        )
        if self.checkpoint_blocks:
            features = output.F
            for block in self.blocks:
                features = torch.utils.checkpoint.checkpoint(
                    self._block_features,
                    block,
                    output.coordinate_map_key,
                    output.coordinate_manager,
                    features,
                    use_reentrant=False,
                )
            output = ME.SparseTensor(
                features=features,
                coordinate_map_key=output.coordinate_map_key,
                coordinate_manager=output.coordinate_manager,
            )
        else:
            for block in self.blocks:
                output = block(output)
        output = ME.SparseTensor(
            features=self.final_norm(output.F),
            coordinate_map_key=output.coordinate_map_key,
            coordinate_manager=output.coordinate_manager,
        )
        output = self.head(output)
        if not torch.equal(output.C, input_coordinates):
            raise RuntimeError("Sparse metric trunk changed voxel coordinates")
        if output.F.shape != (x.F.shape[0], self.out_channels):
            raise RuntimeError("Sparse metric trunk changed the output contract")
        return ME.SparseTensor(
            features=output.F,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


class _SparseMetricResample(nn.Module):
    """One resolution change: per-voxel LayerNorm, then one strided convolution.

    ConvNeXt's downsampling idiom, transcribed to sparse tensors.  ``kernel_size``
    equals ``stride`` so the kernel tiles the space it strides over instead of
    sampling a fraction of it, which is what a ``kernel_size=3, stride=s`` layer
    would do for any ``s > 2``.  The norm is over the channel axis for the same
    reason ``SparseMetricConvNeXtBlock`` uses one: it is a function of the voxel
    alone, so it carries no running statistics and needs no synchronisation.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        transposed: bool,
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("stride", stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(transposed, bool):
            raise ValueError("transposed must be a bool")
        self.norm = nn.LayerNorm(in_channels)
        convolution = (
            ME.MinkowskiConvolutionTranspose if transposed else ME.MinkowskiConvolution
        )
        self.conv = convolution(
            in_channels,
            out_channels,
            kernel_size=stride,
            stride=stride,
            dimension=3,
        )

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        return self.conv(
            ME.SparseTensor(
                features=self.norm(x.F),
                coordinate_map_key=x.coordinate_map_key,
                coordinate_manager=x.coordinate_manager,
            )
        )


class SparseMetricUNet(nn.Module):
    """Arm AV-B2's trunk: ConvNeXt blocks inside the UNet's resolution skeleton.

    Report section 20.222.6.  This class exists because section 20.222.5
    measured that AV-B, as pre-registered, cannot be executed.  A trunk that
    keeps every block at the input resolution and buys its reach with dilation
    costs, at the param-matched width, an out-of-memory failure on 5 of 5 sealed
    matched-v1 records on an 80 GB card, and 3859 to 8470 ms per step when
    gradient checkpointing is forced on, against a 2384.59 ms whole-step budget.
    The measurement also said where the cost lives: not in the parameters (the
    cheapest metric leg has 1.9% of the UNet's capacity and still costs 2.9x to
    9.9x its step time) but in holding roughly a million rows through every
    block.  ``SparseUNetWithAttention`` is affordable precisely because its deep
    layers act on few rows.

    So the resolution skeleton is kept and only the blocks are replaced.  The
    honest statement of what that buys, which the report and the paper both have
    to make, is that the UNet is not replaced -- its *blocks* are.

    THE LATTICE.  ``me_fea._subdivide_low_covisibility_voxels`` places cells of
    two sizes on one integer lattice at the fine edge, so a subdividing arm
    shrinks every world-space span in the trunk by ``lattice_factor``.  A
    strided trunk repairs that by construction rather than by arithmetic:
    ``log2(lattice_factor)`` extra stride-2 stages are prepended, so the stage
    that used to see edge ``e0`` still sees edge ``e0``, every stage after it is
    unmoved in world units, and the extra stages are the only ones that see the
    refinement.  The decoder mirrors them, so the output still lands on every
    input row, which is what a per-voxel subdivision head requires.

    The dilations inside the blocks stay at 1.  A dilation of 1 at tensor stride
    ``t`` already reaches ``t`` lattice units, so the strides carry the world
    scale and nothing has to be multiplied by ``lattice_factor`` a second time.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_blocks: int = 3,
        base_channels: int = 64,
        blocks_per_stage: int = 1,
        lattice_factor: int = 1,
        mlp_ratio: int = 4,
        layer_scale_init: float = 1.0e-6,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("num_blocks", num_blocks),
            ("base_channels", base_channels),
            ("blocks_per_stage", blocks_per_stage),
            ("lattice_factor", lattice_factor),
            ("mlp_ratio", mlp_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if lattice_factor & (lattice_factor - 1):
            raise ValueError(
                "lattice_factor must be a power of two: the extra levels that "
                "keep the world-space spans fixed are stride-2 stages, and a "
                "factor that is not a power of two cannot be spelled with them"
            )
        if not isinstance(checkpoint_blocks, bool):
            raise ValueError("checkpoint_blocks must be a bool")

        self.out_channels = out_channels
        self.lattice_factor = lattice_factor
        self.checkpoint_blocks = checkpoint_blocks
        self.extra_levels = lattice_factor.bit_length() - 1
        #: The channel width at each of the `num_blocks` main levels, in the same
        #: order and by the same rule as `SparseUNetWithAttention`, so that the
        #: two trunks are comparable level by level and not only in total.
        self.stage_channels = tuple(
            base_channels * (2 ** index) for index in range(num_blocks)
        )

        def stack(channels: int) -> nn.ModuleList:
            return nn.ModuleList(
                [
                    SparseMetricConvNeXtBlock(
                        channels,
                        dilation=1,
                        mlp_ratio=mlp_ratio,
                        layer_scale_init=layer_scale_init,
                    )
                    for _ in range(blocks_per_stage)
                ]
            )

        # The refinement levels.  They carry no blocks: they exist to put the
        # main levels back on the world scale they had in L3-A, and they are the
        # levels holding the most rows, so anything placed here is paid for at
        # the finest resolution in the trunk.
        self.extra_down = nn.ModuleList()
        current = in_channels
        for _ in range(self.extra_levels):
            self.extra_down.append(
                _SparseMetricResample(current, base_channels, stride=2, transposed=False)
            )
            current = base_channels

        self.down = nn.ModuleList()
        self.down_blocks = nn.ModuleList()
        for channels in self.stage_channels:
            self.down.append(
                _SparseMetricResample(current, channels, stride=2, transposed=False)
            )
            self.down_blocks.append(stack(channels))
            current = channels

        bottleneck_channels = current * 2
        self.bottleneck_down = _SparseMetricResample(
            current, bottleneck_channels, stride=2, transposed=False
        )
        self.bottleneck_blocks = stack(bottleneck_channels)
        current = bottleneck_channels

        self.up = nn.ModuleList()
        self.up_fuse = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for channels in reversed(self.stage_channels):
            self.up.append(
                _SparseMetricResample(current, channels, stride=2, transposed=True)
            )
            self.up_fuse.append(ME.MinkowskiLinear(channels * 2, channels))
            self.up_blocks.append(stack(channels))
            current = channels

        self.extra_up = nn.ModuleList()
        self.extra_fuse = nn.ModuleList()
        for _ in range(self.extra_levels):
            self.extra_up.append(
                _SparseMetricResample(current, base_channels, stride=2, transposed=True)
            )
            self.extra_fuse.append(ME.MinkowskiLinear(base_channels * 2, base_channels))
            current = base_channels

        self.final_up = _SparseMetricResample(
            current, out_channels, stride=2, transposed=True
        )

    @property
    def coarse_stage_strides(self) -> tuple[int, ...]:
        """Each main level's tensor stride in units of the *coarse* edge ``e0``.

        This is the claim the class makes about ``lattice_factor``, kept as a
        readable quantity so a test reads it rather than re-deriving it: it must
        not depend on ``lattice_factor`` at all.
        """

        return tuple(
            2 ** (self.extra_levels + index + 1) // self.lattice_factor
            for index in range(len(self.stage_channels))
        )

    def _run(self, blocks: nn.ModuleList, x: ME.SparseTensor) -> ME.SparseTensor:
        if not self.checkpoint_blocks:
            for block in blocks:
                x = block(x)
            return x
        features = x.F
        for block in blocks:
            features = torch.utils.checkpoint.checkpoint(
                SparseMetricConvNeXt._block_features,
                block,
                x.coordinate_map_key,
                x.coordinate_manager,
                features,
                use_reentrant=False,
            )
        return ME.SparseTensor(
            features=features,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        input_coordinates = x.C
        skips = []

        output = x
        for resample in self.extra_down:
            output = resample(output)
            skips.append(output)

        for resample, blocks in zip(self.down, self.down_blocks):
            output = self._run(blocks, resample(output))
            skips.append(output)

        output = self._run(self.bottleneck_blocks, self.bottleneck_down(output))

        for index, (resample, fuse, blocks) in enumerate(
            zip(self.up, self.up_fuse, self.up_blocks)
        ):
            skip = skips[len(skips) - 1 - index]
            output = fuse(ME.cat(resample(output), skip))
            output = self._run(blocks, output)

        for index, (resample, fuse) in enumerate(zip(self.extra_up, self.extra_fuse)):
            skip = skips[self.extra_levels - 1 - index]
            output = fuse(ME.cat(resample(output), skip))

        output = self.final_up(output)
        if not torch.equal(output.C, input_coordinates):
            raise RuntimeError("Sparse metric UNet changed voxel coordinates")
        if output.F.shape != (x.F.shape[0], self.out_channels):
            raise RuntimeError("Sparse metric UNet changed the output contract")
        return ME.SparseTensor(
            features=output.F,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


class SparseLatticeAwareUNet(nn.Module):
    """Arm AV-B0's trunk: the incumbent UNet, put back on its world scale.

    Report section 20.222.8.  Two measurements bracket this class.  AV-B asked
    whether the sparse regressor could be replaced outright by a trunk that
    keeps every block at the input resolution, and at the capacity-matched width
    that trunk ran out of memory on 5 of 5 sealed matched-v1 records on an 80 GB
    card (20.222.5).  AV-B2 asked whether the blocks alone could be replaced
    inside the UNet's resolution skeleton, and that trunk ran, but cost 4.97x to
    5.50x the incumbent's step on the three records whose incumbent reading was
    stable across runs, against a pre-registered ceiling of 3x (20.222.8).  So
    the blocks stay, the skeleton stays, and the only thing that changes is the
    one thing the repository already wrote down as broken.

    WHAT IS BROKEN.  ``me_fea._subdivide_low_covisibility_voxels`` puts cells of
    two sizes on a single integer lattice at the fine edge ``e0 / factor``.  Its
    own docstring states the consequence, that "the sparse backbone's kernels
    span ``1 / factor`` of the world distance they spanned in L3-A".  Every arm
    that subdivides therefore also shortens its trunk's world-space reach, and
    arm CV paid both costs at once with nothing in its design separating them
    (20.222.2).

    WHAT THIS CLASS CHANGES.  ``log2(lattice_factor)`` stride-2 levels are
    prepended and mirrored on the way out, so the level that saw edge ``e0``
    still sees edge ``e0`` and every level behind it is unmoved in world units.

    THE EXTRA LEVELS CARRY NO PARAMETERS, and that is the point rather than an
    economy.  They are average pooling down, pooling transpose up, and addition
    of the skip.  A learned resampling pair would have made this module a
    capacity change as well as a lattice change, and an arm reading taken
    against a subdividing comparator could then be attributed to either.  With
    no parameters the trunk's count is the incumbent's at every factor, so the
    comparator's own parameter-identity criterion carries over verbatim instead
    of having to be renegotiated.  Addition rather than concatenation is what
    keeps it that way, and it is why ``in_channels`` and ``out_channels`` must
    agree once there is anything to skip; the encoder builds this trunk with
    both set to the sparse feature width, so the constraint costs nothing there
    and is refused at construction rather than discovered at forward.

    WHY THE INNER UNET IS UNTOUCHED.  ``SparseUNetWithAttention`` is constructed
    here with exactly the arguments the incumbent arm constructs it with, so at
    every ``lattice_factor`` this module adds no parameters at all, and at
    ``lattice_factor=1`` its forward pass is the incumbent's.  That degeneracy is
    what makes "AV-B0 minus L3-A" one variable rather than two, and it is
    asserted rather than assumed (``tests/test_lattice_aware_unet.py``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_blocks: int = 3,
        base_channels: int = 64,
        use_attention: bool = False,
        norm_track_running_stats: bool = True,
        lattice_factor: int = 1,
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("lattice_factor", lattice_factor),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if lattice_factor & (lattice_factor - 1):
            raise ValueError(
                "lattice_factor must be a power of two: the extra levels that "
                "keep the world-space spans fixed are stride-2 levels, and a "
                "factor that is not a power of two cannot be spelled with them"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lattice_factor = lattice_factor
        self.extra_levels = lattice_factor.bit_length() - 1
        if self.extra_levels and in_channels != out_channels:
            raise ValueError(
                "lattice_factor above 1 needs in_channels == out_channels: the "
                f"extra levels fuse their skips by addition ({in_channels} and "
                f"{out_channels} given). Concatenating instead would need a "
                "learned projection, and then the trunk would no longer carry "
                "the incumbent's parameter count"
            )

        # One stateless pooling pair, shared by every extra level.  Both modules
        # hold no parameters and no buffers, so sharing is not weight tying, it
        # is the absence of weights.  `kernel_size == stride` is deliberate: the
        # pooling tiles rather than overlaps, so a parent's window is exactly
        # the block of lattice sites the subdivision gave it.
        self.extra_pool = ME.MinkowskiAvgPooling(
            kernel_size=2, stride=2, dimension=3
        )
        self.extra_unpool = ME.MinkowskiPoolingTranspose(
            kernel_size=2, stride=2, dimension=3
        )

        self.unet = SparseUNetWithAttention(
            in_channels,
            out_channels,
            num_blocks=num_blocks,
            base_channels=base_channels,
            use_attention=use_attention,
            norm_track_running_stats=norm_track_running_stats,
        )

    @property
    def coarse_level_strides(self) -> tuple[int, ...]:
        """The inner UNet's level strides in units of the coarse edge ``e0``.

        The claim this class makes about ``lattice_factor``, kept readable so a
        test reads it instead of re-deriving it.  It must not move with the
        factor.
        """

        return tuple(
            2 ** (self.extra_levels + index + 1) // self.lattice_factor
            for index in range(len(self.unet.encoder_channels))
        )

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        input_coordinates = x.C

        skips = []
        output = x
        for _ in range(self.extra_levels):
            skips.append(output)
            output = self.extra_pool(output)

        output = self.unet(output)

        for skip in reversed(skips):
            # The unpooling is told which coordinates to land on rather than
            # inferring them, so the level comes back on exactly the rows that
            # went down and the skip addition is row-aligned by construction.
            output = self.extra_unpool(
                output, coordinates=skip.coordinate_map_key
            ) + skip

        if not torch.equal(output.C, input_coordinates):
            raise RuntimeError(
                "Sparse lattice-aware UNet changed voxel coordinates: a "
                "per-voxel subdivision head has nothing to attach to if the "
                "trunk does not return the rows it was given"
            )
        if output.F.shape != (x.F.shape[0], self.out_channels):
            raise RuntimeError(
                "Sparse lattice-aware UNet changed the output contract: "
                f"expected {(x.F.shape[0], self.out_channels)}, got "
                f"{tuple(output.F.shape)}"
            )
        return ME.SparseTensor(
            features=output.F,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )


# ---------------------------------------------------------------------------
# Arm TR -- the sparse trunk with no convolution in it at all.
# ---------------------------------------------------------------------------


def _spread_bits_21(value: torch.Tensor) -> torch.Tensor:
    """Interleave two zero bits after each of the low 21 bits of ``value``.

    The standard five-step 64-bit Morton spread.  It is written out rather than
    looped over 21 times because the loop costs 21 kernel launches per axis per
    block and this runs inside the training step.
    """

    value = value & 0x1FFFFF
    value = (value | (value << 32)) & 0x1F00000000FFFF
    value = (value | (value << 16)) & 0x1F0000FF0000FF
    value = (value | (value << 8)) & 0x100F00F00F00F00F
    value = (value | (value << 4)) & 0x10C30C30C30C30C3
    value = (value | (value << 2)) & 0x1249249249249249
    return value


def morton_code(coordinates: torch.Tensor, permutation: tuple[int, int, int]) -> torch.Tensor:
    """A space-filling-curve key for integer voxel coordinates.

    ``coordinates`` is the ``(N, 3)`` spatial part of a Minkowski coordinate
    matrix, which may be negative; the minimum along each axis is subtracted
    first, so the key is invariant to where the scene sits in the lattice and no
    scene extent is ever assumed.  ``permutation`` selects which axis takes the
    least significant bit, which is the cheapest way to obtain a genuinely
    different traversal of the same set: the curve visits the same voxels in a
    different order, so a window drawn on it groups a different neighbourhood.
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("morton_code expects an (N, 3) coordinate matrix")
    if sorted(permutation) != [0, 1, 2]:
        raise ValueError("permutation must be a permutation of (0, 1, 2)")
    shifted = (coordinates - coordinates.amin(dim=0, keepdim=True)).to(torch.int64)
    if shifted.numel() and int(shifted.amax()) >= (1 << 21):
        raise RuntimeError(
            "voxel coordinates span more than 2^21 cells along one axis, which "
            "is more than a 64-bit Morton key can separate"
        )
    key = torch.zeros(shifted.shape[0], dtype=torch.int64, device=shifted.device)
    for bit, axis in enumerate(permutation):
        key = key | (_spread_bits_21(shifted[:, axis]) << bit)
    return key


def serialize(coordinates: torch.Tensor, permutation: tuple[int, int, int]) -> torch.Tensor:
    """Row order that walks the curve, batch element by batch element.

    ``coordinates`` is the full ``(N, 4)`` Minkowski matrix whose first column is
    the batch index.  The returned permutation sorts by batch first and by the
    curve key second, so a contiguous run of it never straddles two samples.
    """

    key = morton_code(coordinates[:, 1:], permutation)
    order = torch.argsort(key)
    return order[torch.argsort(coordinates[order, 0].to(torch.int64), stable=True)]


class SparseWindowAttention(nn.Module):
    """Multi-head self-attention inside equal-count windows of the curve.

    WHY EQUAL COUNT AND NOT EQUAL VOLUME.  A window here holds a fixed number of
    occupied voxels rather than a fixed box of space.  On a uniform lattice the
    two agree up to density; once the voxel size varies per cell, which is the
    whole point of the line this trunk was built for, an equal-volume window
    would hold a number of rows that swings with the local subdivision, and its
    attention cost would swing with the square of that.  An equal-count window
    spends the same arithmetic everywhere and lets the reach, in metres, be what
    varies.  That is the opposite of the convolutional trunks in this file,
    whose reach is fixed in cells and therefore shrinks when the lattice is
    refined -- the defect ``SparseMetricConvNeXt`` was written to work around.

    POSITION.  Attention is permutation invariant, so the geometry has to be
    supplied.  It enters as a conditional encoding: the coordinate of each row
    relative to the mean coordinate of its own window, through a two-layer MLP,
    added to the features before the projection.  Relative to the window and to
    nothing else, so no scene extent, no world origin and no metric scale is
    assumed, and a scene translated by a lattice vector produces the same
    numbers.  It is recomputed per block because the window changes per block.

    PADDING.  The last window of a batch element is short.  Its missing rows are
    masked out of the *keys*, so no real row ever attends to a fabricated one;
    the fabricated queries are computed and then dropped rather than masked,
    which keeps every query row attending to at least one key and so keeps the
    softmax finite.
    """

    def __init__(self, channels: int, *, num_heads: int, window_size: int) -> None:
        super().__init__()
        for name, value in (
            ("channels", channels),
            ("num_heads", num_heads),
            ("window_size", window_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if channels % num_heads:
            raise ValueError("channels must divide evenly among the heads")
        self.channels = channels
        self.num_heads = num_heads
        self.window_size = window_size
        self.position = nn.Sequential(
            nn.Linear(3, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.qkv = nn.Linear(channels, 3 * channels, bias=True)
        self.projection = nn.Linear(channels, channels)

    def windows(
        self, order: torch.Tensor, batch: torch.Tensor, shift: int, dilated: bool
    ):
        """``(rows, valid)``: which row sits in which slot of which window.

        Both partitions cut the same serialisation into the same number of
        groups of the same size, and differ only in the stride at which a group
        picks its members.  ``dilated=False`` takes a contiguous run, so a group
        is a neighbourhood.  ``dilated=True`` takes every ``M``-th position,
        where ``M`` is the number of groups, so a group is a coarse sample of
        the entire sample and one block of it reaches from any voxel to any
        other.  Alternating them is what gives this trunk a global receptive
        field without a single stride in the coordinate map: the contiguous
        partition supplies resolution, the dilated one supplies range, and
        neither drops a row.
        """

        count = torch.bincount(batch[order])
        start = torch.cumsum(count, dim=0) - count
        if shift:
            position = torch.arange(order.shape[0], device=order.device)
            segment = batch[order].to(torch.int64)
            local = position - start[segment]
            order = order[start[segment] + (local + shift) % count[segment]]

        window = self.window_size
        per_sample = torch.div(count + window - 1, window, rounding_mode="floor")
        sample_of = torch.repeat_interleave(
            torch.arange(count.shape[0], device=order.device), per_sample
        )
        first = torch.cumsum(per_sample, dim=0) - per_sample
        index_in_sample = (
            torch.arange(int(per_sample.sum()), device=order.device) - first[sample_of]
        )
        slots = torch.arange(window, device=order.device).unsqueeze(0)
        if dilated:
            offset = index_in_sample.unsqueeze(1) + slots * per_sample[
                sample_of
            ].unsqueeze(1)
        else:
            offset = index_in_sample.unsqueeze(1) * window + slots
        slot = start[sample_of].unsqueeze(1) + offset
        valid = slot < (start + count)[sample_of].unsqueeze(1)
        return order[slot.clamp(max=order.shape[0] - 1)], valid

    def forward(
        self,
        features: torch.Tensor,
        coordinates: torch.Tensor,
        order: torch.Tensor,
        shift: int,
        dilated: bool,
    ) -> torch.Tensor:
        rows, valid = self.windows(
            order, coordinates[:, 0].to(torch.int64), shift, dilated
        )
        gathered = features[rows]
        position = coordinates[rows, 1:].to(features.dtype)
        weight = valid.unsqueeze(-1).to(position.dtype)
        centre = (position * weight).sum(dim=1, keepdim=True) / weight.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        gathered = gathered + self.position(position - centre)

        windows, size, channels = gathered.shape
        head = channels // self.num_heads
        qkv = (
            self.qkv(gathered)
            .reshape(windows, size, 3, self.num_heads, head)
            .permute(2, 0, 3, 1, 4)
        )
        attended = F.scaled_dot_product_attention(
            qkv[0], qkv[1], qkv[2], attn_mask=valid[:, None, None, :]
        )
        attended = attended.transpose(1, 2).reshape(windows, size, channels)

        out = torch.zeros_like(features)
        out[rows[valid]] = self.projection(attended)[valid]
        return out


class SparseTransformerBlock(nn.Module):
    """Pre-norm attention block.  No convolution, no normalisation across rows."""

    def __init__(
        self,
        channels: int,
        *,
        num_heads: int,
        window_size: int,
        mlp_ratio: int = 4,
        layer_scale_init: float = 1.0e-6,
    ) -> None:
        super().__init__()
        if isinstance(mlp_ratio, bool) or not isinstance(mlp_ratio, int) or mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be a positive integer")
        if not isinstance(layer_scale_init, float) or layer_scale_init <= 0:
            raise ValueError("layer_scale_init must be a positive float")
        self.norm1 = nn.LayerNorm(channels)
        self.attention = SparseWindowAttention(
            channels, num_heads=num_heads, window_size=window_size
        )
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * mlp_ratio),
            nn.GELU(),
            nn.Linear(channels * mlp_ratio, channels),
        )
        self.scale1 = nn.Parameter(torch.full((channels,), layer_scale_init))
        self.scale2 = nn.Parameter(torch.full((channels,), layer_scale_init))

    def forward(
        self,
        features: torch.Tensor,
        coordinates: torch.Tensor,
        order: torch.Tensor,
        shift: int,
        dilated: bool,
    ) -> torch.Tensor:
        features = features + self.scale1 * self.attention(
            self.norm1(features), coordinates, order, shift, dilated
        )
        return features + self.scale2 * self.mlp(self.norm2(features))


class SparseSerializedTransformer(nn.Module):
    """Arm TR.  The sparse regressor as a transformer and nothing else.

    Report section 20.281.  Every other trunk in this file reaches beyond one
    voxel with a Minkowski convolution: the incumbent ``SparseUNetWithAttention``
    with strides and skips, ``SparseMetricConvNeXt`` with dilated depthwise
    kernels, ``SparseLatticeAwareUNet`` with pooling levels wrapped around the
    incumbent.  This one contains no convolution of any kind.  The only operator
    that moves information between voxels is dot-product attention inside a
    window of the serialisation, and the only thing that tells it where the
    voxels are is an MLP on window-relative coordinates.

    THREE PROPERTIES IT HAS TO HAVE, and how each is obtained.

    *One row out per row in, on the same coordinates.*  Nothing strides and
    nothing pools, so the coordinate map is never rebuilt; the forward pass
    asserts it rather than trusting it.  This is not an aesthetic preference: a
    per-voxel subdivision head has to emit one logit for every occupied voxel it
    was handed, and a trunk that discards rows has nothing to hand it.

    *Cost linear in the voxel count.*  Attention over every pair of voxels is
    quadratic and a scene here carries voxels in the hundred thousands.  The
    serialisation cuts the rows into windows of ``window_size`` along a
    space-filling curve, so the cost is ``N * window_size`` rather than ``N^2``,
    and neighbouring windows on the curve are neighbouring regions in space.

    *Global reach in two blocks.*  A fixed partition would never mix two
    windows, and moving the partition a little per block is not enough either:
    a purely local window grows its reach by one window per block, so at the
    six hundred thousand voxels a scene here carries, a stack of any depth this
    trunk can afford would still see a few percent of the scene.  The reach is
    therefore made multiplicative rather than additive.  Blocks come in pairs
    on one curve.  The first takes a contiguous run of ``window_size``
    positions, so it is a neighbourhood.  The second takes every ``M``-th
    position, where ``M`` is the number of windows in that sample, so it is a
    coarse sample of the whole sample.  Whenever ``M <= window_size``, and at
    ``window_size = 1024`` that holds up to a million voxels, the second window
    of a row intersects every contiguous window of the first, so information
    reaches from any voxel to any other in two blocks.  Beyond that size the
    reach still multiplies by ``window_size`` per pair rather than adding one
    window per block.  Successive pairs also walk a different curve, obtained
    by permuting which axis owns the least significant bit of the key, and
    every second sweep through the curve list offsets the partition by half a
    window, so the windows a row sees are not the same windows twice.  None of
    this involves a stride, a pooling level or a coordinate map rebuild.

    ``in_channels`` and ``out_channels`` are the encoder's contract; the trunk
    keeps its own width ``base_channels`` in between.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        base_channels: int = 64,
        num_blocks: int = 6,
        num_heads: int = 4,
        window_size: int = 1024,
        mlp_ratio: int = 4,
        layer_scale_init: float = 1.0e-6,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
            ("base_channels", base_channels),
            ("num_blocks", num_blocks),
            ("num_heads", num_heads),
            ("window_size", window_size),
            ("mlp_ratio", mlp_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(checkpoint_blocks, bool):
            raise ValueError("checkpoint_blocks must be a bool")

        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.window_size = window_size
        self.checkpoint_blocks = checkpoint_blocks
        #: The curve each block walks.  Kept as an attribute because "no two
        #: consecutive blocks share a partition" is the claim this class makes
        #: about its own receptive field, and a test reads it here.
        self.orders = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        self.stem = nn.Linear(in_channels, base_channels)
        self.blocks = nn.ModuleList(
            [
                SparseTransformerBlock(
                    base_channels,
                    num_heads=num_heads,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(num_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(base_channels)
        self.head = nn.Linear(base_channels, out_channels)

    def schedule(self, index: int) -> tuple[tuple[int, int, int], int, bool]:
        """``(curve, shift, dilated)`` for block ``index``.

        Blocks are paired.  The even member of a pair takes the contiguous
        partition and the odd member takes the dilated one *on the same curve*,
        which is what makes the pair, rather than the block, the unit in which
        reach is counted.  The curve advances once per pair and the half-window
        offset flips once per sweep through the curve list, so no two
        consecutive blocks ever share a partition.
        """

        pair = index // 2
        curve = self.orders[pair % len(self.orders)]
        shift = self.window_size // 2 if (pair // len(self.orders)) % 2 else 0
        return curve, shift, bool(index % 2)

    def forward(self, x: ME.SparseTensor) -> ME.SparseTensor:
        coordinates = x.C
        features = self.stem(x.F)

        cache: dict[tuple[int, int, int], torch.Tensor] = {}
        for index, block in enumerate(self.blocks):
            curve, shift, dilated = self.schedule(index)
            if curve not in cache:
                cache[curve] = serialize(coordinates, curve)
            order = cache[curve]
            if self.checkpoint_blocks and self.training:
                features = torch.utils.checkpoint.checkpoint(
                    block,
                    features,
                    coordinates,
                    order,
                    shift,
                    dilated,
                    use_reentrant=False,
                )
            else:
                features = block(features, coordinates, order, shift, dilated)

        features = self.head(self.final_norm(features))
        if features.shape != (x.F.shape[0], self.out_channels):
            raise RuntimeError(
                "Sparse serialized transformer changed the output contract: "
                f"expected {(x.F.shape[0], self.out_channels)}, got "
                f"{tuple(features.shape)}"
            )
        return ME.SparseTensor(
            features=features,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )
