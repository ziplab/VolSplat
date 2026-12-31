"""Depth distillation from the frozen frontend, ported from DA3's native GS loss.

WHAT DA3 DOES (`da3/criterion/gs_loss_modular.py:240`).  It is not a ground
truth depth loss.  A frozen DAV3 teacher predicts depth for the *context*
images; the student's per-context-pixel Gaussian depth is compared against it
in normalised inverse depth, with a Smooth L1, at weight 0.01 from step 0.
The normalisation -- subtract the per view median, divide by the per view mean
absolute deviation -- makes the comparison invariant to the affine ambiguity of
monocular disparity, which is the whole reason a frozen teacher is usable at
all.

TWO THINGS DO NOT PORT DIRECTLY, and both are consequences of this model being
voxel aligned rather than pixel aligned.

The STUDENT.  DA3 reads `gaussians.depths`, a per-context-pixel tensor its head
emits for free.  Our Gaussians live on a voxel lattice and have no per-pixel
depth to read, so it has to be produced, and `student` chooses how.

The first port rendered it: depth from the Gaussians into every context camera.
Faithful, and the loss's whole cost -- which is why `max_supervised_views`
exists, context running to 32 views at 512x960 on an arm already at its memory
ceiling.  That dial turned out to be the wrong shape.  Capping the render is
capping supervision on exactly the wide contexts this project claims, and DA3
supervises all 12 of its own views because its student is free.

`student: scatter` makes ours nearly free too: project the centres, keep the
nearest z per pixel, one `scatter_reduce` per view, no compositing.  Every
context view is then supervised and `max_supervised_views` can go back to 0.
The student is sparse rather than dense and ignores opacity; the cost of that
and the two dials on it are in `src/geometry/gaussian_depth.py`.

The TEACHER.  DA3's teacher is an independently loaded frozen DAV3, but DA3's
own GS frontend is also DAV3, so its teacher and its frontend are the same
family of network.  The faithful analogue here is therefore our own frozen
VGGT-Omega frontend, which already predicts depth for exactly these context
images on every step at no extra cost.  Loading a second 1.4B network beside a
frontend that is already producing the same quantity would buy a different
prior at a price this arm cannot pay.  `teacher` is a Literal so that adding
that second option later is a config line rather than a rewrite.

The other deviation is small and deliberate: the median and the deviation are
taken over *valid* pixels only.  DA3 can take them over the whole view because
its student is dense.  A render is not dense -- pixels no Gaussian covers come
back at zero -- and letting those into the median would move the normalisation
of every other pixel.
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians
from .loss import Loss


@dataclass
class LossDepthCfg:
    weight: float
    apply_after_step: int = 0
    # DA3's `depth_min`: the clamp that keeps 1/depth finite.
    depth_min: float = 1e-2
    teacher: Literal["frontend"] = "frontend"
    # 0 means every context view.  Anything else picks that many evenly spaced
    # views, deterministically, so the extra rasterisation stays bounded as the
    # context ladder runs up to 32.
    max_supervised_views: int = 0
    # How the student depth is produced.
    #
    # "render" rasterises the Gaussians into each context camera.  It is the
    # faithful analogue of DA3's dense per-pixel depth and it is what this loss
    # was ported with, and it costs a full render per supervised view: at a
    # forced ctx32, with the render already cut to a single view, LD-e lost 9 of
    # 40 steps to out of memory IN THE FORWARD -- 22.5 per cent, all of them the
    # forward guard's `step N SKIPPED`, none of them a backward failure.  A
    # supervision signal that only survives on narrow contexts is backwards for
    # an arm whose claim is about wide ones.
    #
    # "scatter" projects the Gaussian centres and keeps the nearest z per pixel
    # (`src/geometry/gaussian_depth.py`).  One `scatter_reduce` per view, no
    # compositing, no opacity weighting, and cheap enough that every context
    # view is supervised -- which is what DA3 actually does, 12 of 12.  The
    # trade is that the student is sparse and ignores transparency; see that
    # module's docstring, and `student_downsample` and `student_opacity_floor`
    # below, which only mean anything here.
    student: Literal["render", "scatter"] = "render"
    # Student grid = the teacher's shape floor-divided by this, with the teacher
    # strided to match.  Above 1 it trades resolution for a denser student: the
    # same centres land in fewer, larger cells, so a larger fraction of them is
    # covered.  1 keeps the teacher's own grid.
    student_downsample: int = 1
    # Gaussians below this opacity take no pixel.  The scatter student returns
    # the nearest centre regardless of how transparent it is, where the render
    # would have composited it away almost entirely; this is the blunt version
    # of that, and it is blunt because a weight would need the compositing the
    # scatter path exists to avoid.  0 gates nothing.
    student_opacity_floor: float = 0.0
    metric_weight: float = 0.0
    grad_weight: float = 0.0


@dataclass
class LossDepthCfgWrapper:
    depth: LossDepthCfg


class LossDepth(Loss[LossDepthCfg, LossDepthCfgWrapper]):
    # 1.0 when the last call returned zero for a reason other than the term
    # being switched off -- nothing rendered, no valid pixel, a non-finite
    # result.  DA3 keeps the same flag (`info["loss_depth_skipped"]`), because
    # a term that is silently zero and a term that is genuinely satisfied look
    # identical in `loss/depth`.  Read and logged by the model wrapper.
    skipped_last_call: float = 0.0

    def __init__(self, cfg: LossDepthCfgWrapper) -> None:
        super().__init__(cfg)
        self.skipped_last_call = 0.0
        if self.cfg.teacher != "frontend":
            raise ValueError(
                "loss.depth.teacher only implements 'frontend' (the frozen "
                f"VGGT-Omega depth head); got {self.cfg.teacher!r}.  See this "
                "module's docstring for why a second frozen network is not "
                "loaded here."
            )
        if float(self.cfg.depth_min) <= 0.0:
            raise ValueError(
                f"loss.depth.depth_min must be positive, got {self.cfg.depth_min!r}"
            )
        if int(self.cfg.max_supervised_views) < 0:
            raise ValueError(
                "loss.depth.max_supervised_views must be non-negative (0 means "
                f"every context view), got {self.cfg.max_supervised_views!r}"
            )
        if self.cfg.student not in ("render", "scatter"):
            raise ValueError(
                "loss.depth.student must be 'render' or 'scatter', got "
                f"{self.cfg.student!r}"
            )
        if int(self.cfg.student_downsample) < 1:
            raise ValueError(
                "loss.depth.student_downsample must be at least 1, got "
                f"{self.cfg.student_downsample!r}"
            )
        if not 0.0 <= float(self.cfg.student_opacity_floor) <= 1.0:
            raise ValueError(
                "loss.depth.student_opacity_floor is an opacity and must lie in "
                f"[0, 1], got {self.cfg.student_opacity_floor!r}"
            )
        if self.cfg.student == "render" and (
            int(self.cfg.student_downsample) != 1
            or float(self.cfg.student_opacity_floor) != 0.0
        ):
            # Both keys are read only by the scatter path.  Leaving them set
            # under "render" would be a recipe that says it does something it
            # does not, which is worse than a crash at construction time.
            raise ValueError(
                "loss.depth.student_downsample and student_opacity_floor are "
                "read only by student='scatter'; got student='render' with "
                f"downsample {self.cfg.student_downsample!r} and floor "
                f"{self.cfg.student_opacity_floor!r}"
            )

    def is_active(self, global_step: int) -> bool:
        """Whether this step owes a context-camera depth render.

        The caller asks before rendering, so that a run with the loss disabled
        or still inside its warm-up pays nothing at all.
        """
        return (
            float(self.cfg.weight) > 0.0
            and int(global_step) >= int(self.cfg.apply_after_step)
        )

    def select_views(self, num_views: int) -> list[int]:
        """Which context views to supervise, evenly spaced and deterministic.

        Deterministic matters twice: the ranks stay comparable to each other,
        and a resumed run supervises the same views it did before the restart.
        """
        cap = int(self.cfg.max_supervised_views)
        if cap <= 0 or num_views <= cap:
            return list(range(num_views))
        spaced = torch.linspace(0, num_views - 1, cap).round().long().tolist()
        # linspace can land twice on the same index for tiny view counts.
        return sorted(dict.fromkeys(int(index) for index in spaced))

    def forward(
        self,
        prediction: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        global_step: int,
        valid_depth_mask: Tensor | None = None,
        student_depth: Float[Tensor, "batch view height width"] | None = None,
        teacher_depth: Float[Tensor, "batch view height width"] | None = None,
    ) -> Float[Tensor, ""]:
        reference = prediction.color
        zero = reference.new_zeros(())

        self.skipped_last_call = 0.0
        if not self.is_active(global_step):
            # Off by configuration is not a skip: `apply_after_step` has not
            # been reached, and zero is the intended value.
            return zero
        if student_depth is None or teacher_depth is None:
            self.skipped_last_call = 1.0
            # Nothing was rendered for this step -- an encoder that returns no
            # frontend depth, or a caller that did not ask `is_active` first.
            # Zero is the honest value; `loss/depth` in the run's own log shows
            # it flat at zero rather than the loss quietly not existing.
            return zero
        if student_depth.shape != teacher_depth.shape:
            raise ValueError(
                "depth loss needs the student and teacher on the same grid, got "
                f"student {tuple(student_depth.shape)} and teacher "
                f"{tuple(teacher_depth.shape)}"
            )

        student = student_depth.float()
        teacher = teacher_depth.float().detach()

        student_flat = rearrange(student, "b v h w -> b v (h w)")
        teacher_flat = rearrange(teacher, "b v h w -> b v (h w)")

        # DA3 keeps only teacher pixels with positive depth.  A render also has
        # pixels no Gaussian covers, which come back at zero, so both ends have
        # to be gated or the empty background dominates the mean.
        valid = (teacher_flat > 0) & (student_flat > 0)
        if valid_depth_mask is not None:
            mask = valid_depth_mask
            if mask.shape == student.shape:
                valid = valid & rearrange(mask > 0.5, "b v h w -> b v (h w)")

        if not bool(valid.any()):
            self.skipped_last_call = 1.0
            return zero

        disp_student = self._to_normalised_disparity(
            student_flat, valid, float(self.cfg.depth_min)
        )
        disp_teacher = self._to_normalised_disparity(
            teacher_flat, valid, float(self.cfg.depth_min)
        )

        delta = F.smooth_l1_loss(disp_student, disp_teacher, reduction="none")
        weights = valid.to(dtype=delta.dtype)
        loss = (delta * weights).sum() / weights.sum().clamp_min(1.0)

        mw = float(getattr(self.cfg, "metric_weight", 0.0))
        if mw > 0.0:
            dmin = float(self.cfg.depth_min)
            log_s = torch.log(torch.where(valid, student_flat, torch.ones_like(student_flat)).clamp_min(dmin))
            log_t = torch.log(torch.where(valid, teacher_flat, torch.ones_like(teacher_flat)).clamp_min(dmin))
            m_delta = F.smooth_l1_loss(log_s, log_t, reduction="none", beta=0.1)
            loss = loss + mw * ((m_delta * weights).sum() / weights.sum().clamp_min(1.0))

        gw = float(getattr(self.cfg, "grad_weight", 0.0))
        if gw > 0.0:
            b_d, v_d, h_d, w_d = student.shape
            ds_2d = disp_student.view(b_d, v_d, h_d, w_d)
            dt_2d = disp_teacher.view(b_d, v_d, h_d, w_d)
            vm_2d = valid.view(b_d, v_d, h_d, w_d)
            grad_loss = zero.float()
            for stride in (1, 2):
                if h_d > stride and w_d > stride:
                    mx = (vm_2d[..., :, stride:] & vm_2d[..., :, :-stride]).float()
                    my = (vm_2d[..., stride:, :] & vm_2d[..., :-stride, :]).float()
                    gx = ((ds_2d[..., :, stride:] - ds_2d[..., :, :-stride]) - (dt_2d[..., :, stride:] - dt_2d[..., :, :-stride])).abs()
                    gy = ((ds_2d[..., stride:, :] - ds_2d[..., :-stride, :]) - (dt_2d[..., stride:, :] - dt_2d[..., :-stride, :])).abs()
                    lx = (gx * mx).sum() / mx.sum().clamp_min(1.0)
                    ly = (gy * my).sum() / my.sum().clamp_min(1.0)
                    grad_loss = grad_loss + 0.5 * (lx + ly)
            loss = loss + gw * 0.5 * grad_loss

        if not torch.isfinite(loss):
            # DA3 drops a non-finite depth term rather than poisoning the whole
            # backward with it, and so does this.
            self.skipped_last_call = 1.0
            return zero
        return float(self.cfg.weight) * loss.to(dtype=reference.dtype)

    @staticmethod
    def _to_normalised_disparity(
        depth: Float[Tensor, "batch view pixel"],
        valid: Tensor,
        depth_min: float,
    ) -> Float[Tensor, "batch view pixel"]:
        """DA3's `_depth_to_norm_disp`, with the statistics taken over `valid`.

        Median and mean absolute deviation per view, so the comparison is
        invariant to the scale and shift that monocular disparity is only ever
        defined up to.
        """
        safe_d = torch.where(valid, depth, torch.ones_like(depth))
        disp = 1.0 / safe_d.clamp(min=depth_min)
        median = _masked_median(disp, valid)
        deviation = _masked_mean((disp - median).abs(), valid)
        return (disp - median) / (deviation + 1e-6)


def _masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    weights = valid.to(dtype=values.dtype)
    total = (values * weights).sum(dim=-1, keepdim=True)
    return total / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)


def _masked_median(values: Tensor, valid: Tensor) -> Tensor:
    """Per-row median over the entries `valid` selects.

    Invalid entries are pushed to the top of the sort and then indexed past, so
    a row's median is the middle of its own valid population rather than the
    middle of the padded row.  A row with nothing valid returns zero, which the
    caller has already excluded from the loss by the same mask.
    """
    filled = torch.where(valid, values, values.new_full((), float("inf")))
    ordered, _ = torch.sort(filled, dim=-1)
    counts = valid.sum(dim=-1, keepdim=True)
    index = ((counts - 1) // 2).clamp_min(0)
    median = torch.gather(ordered, -1, index)
    return torch.where(counts > 0, median, torch.zeros_like(median))
