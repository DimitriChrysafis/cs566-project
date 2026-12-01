# Speaker notes, 4:55 target

Canonical detailed script: `video_script.md`. Clean recording copy:
`video_teleprompter.txt`.

Target: finish at 4:55, leaving a five second buffer. Alternating every slide:
Dimitri reads slides 1, 3, 5, 7, and 9. Vincent reads slides 2, 4, 6, 8, and 10.
If recording alone, read the Vincent sections unchanged.

## Slide 1, title, 0:00-0:11, Dimitri

Hi, we are Dimitri and Vincent. Our project benchmarks Depth Anything V2
against classical depth from focus, then uses the focal stack to recover
metric scale.

Advance at 0:11.

## Slide 2, problem, 0:11-0:46, Dimitri

One photograph does not determine meters. A small nearby object and a large
distant one can project identically, so learned inverse depth is meaningful
only up to an affine transform. Defocus is different. With calibrated focus
settings, lens geometry ties blur to absolute depth. Each curve has one
minimum: the depth where that frame is sharpest. A focal stack gives metric
evidence where texture makes blur measurable.

Advance at 0:46.

## Slide 3, pipeline, 0:46-1:15, Dimitri

The system has two branches. Depth Anything runs on the sharpest frame and
gives relative inverse depth. Depth from focus runs on the stack and gives
metric depth plus confidence. Our contribution is the center box: fit global
scale and shift, then add a smooth local correction. If the fit degenerates,
we reject it and keep the focus estimate.

Advance at 1:15. Vincent starts.

## Slide 4, learned baseline, 1:15-1:54, Vincent

On 654 NYU test images, affine-aligned ViT-Large reaches AbsRel 0.055 and
delta one 0.961. The key comparison is alignment. Median scaling collapses to
0.494 because one scalar cannot correct the inverse-depth offset. The metric
checkpoint outputs meters directly but is biased on NYU at 0.218. Scale is not
cosmetic. We use ViT-Small for refinement because larger models add little
accuracy.

Advance at 1:54.

## Slide 5, depth from focus, 1:54-2:25, Vincent

For depth from focus, we measure modified-Laplacian sharpness at every pixel
in every frame. A parabola around the peak gives a sub-frame depth estimate,
and the peak shape becomes confidence. In the corridor panels, textured walls and
floor are confident and accurate, while the flat ceiling is not. All-focus
guided smoothing fills some flat regions, but boundaries can still be wrong
when blur mixes surfaces.

Advance at 2:25.

## Slide 6, scale fitting, 2:25-2:59, Vincent

Our refinement combines the signals in inverse depth. First we fit global
scale and shift to confident focus pixels with a Huber loss. Then we solve a
linearized local correction, penalizing spatial roughness and correction size.
Low-confidence pixels keep the learned shape instead of being pulled toward
weak focus measurements. If the fitted slope is nonpositive, or confident
coverage is too low, calibration is rejected before the metric output is
trusted.

Advance at 2:59. Dimitri starts.

## Slide 7, synthetic results, 2:59-3:34, Dimitri

On the four held-out synthetic scenes, everything except the oracle row is
scored without alignment. The monocular metric checkpoint gets 0.449, smoothed
focus 0.221, and oracle-aligned Depth Anything 0.271. The refined output alone
is 0.259; with rejection fallback, combined reaches 0.206, the best mean error
here. The margin is small though, and raw focus still wins delta one.

Advance at 3:34.

## Slide 8, failure case, 3:34-3:58, Dimitri

Slanted shows why rejection matters. The learned prediction anticorrelates
with focus, so the affine slope goes nonpositive. The degenerate fit scores
0.297; the focus estimate scores 0.087. The system marks the scene
uncalibrated and uses the focus depth instead. Rejection does not guarantee a
better merge, but it prevents broken calibration.

Advance at 3:58. Vincent starts.

## Slide 9, real stacks, 3:58-4:30, Vincent

For real data we ran the DDFF test archive: 120 Lytro stacks, but no public
ground truth. Focus distances are missing, so we reconstruct them from the
paper's refocus geometry and infer the slice order per stack. Confidence is
much lower than in synthetic data. Calibration accepts 110 of the 120 stacks
after per-stack normalization. Without labels, this is a qualitative sanity
check, not quantitative evidence.

Advance at 4:30. Dimitri starts.

## Slide 10, takeaway, 4:30-4:55, Dimitri

Takeaway: aligned Depth Anything is excellent on NYU, but metric checkpoints
and naive scaling are not safe defaults. Calibrated focus supplies scale where
texture exists, and confidence-weighted fitting makes it useful. Limits remain
texture dependence, boundary mixing, single-realization results, and missing
real labels. Thanks; we will take questions live.

End recording promptly after “live.”

## If rehearsal runs long

Cut these first:

1. Slide 4: “We use ViT-Small for refinement because larger models add little
   accuracy.”
2. Slide 5: “when blur mixes surfaces.”
3. Slide 9: “Confidence is much lower than in synthetic data.”

Do not cut the slide 7 caveat or slide 8 rejection caveat. They protect
against obvious grading objections.
