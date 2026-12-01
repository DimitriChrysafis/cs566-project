# Final video script

Hard limit: 5:00. Target: 4:50-4:55. Use `slides.pdf` fullscreen.
Bracketed directions, timings, and screen notes are not narration.

Speaker split: Alternating every slide. Dimitri reads slides 1, 3, 5, 7, and 9.
Vincent reads slides 2, 4, 6, 8, and 10. If recording alone, read Vincent's sections unchanged.

Do not improvise extra claims. The caveats in slides 7, 8, and 9 are part
of the defense.

## Slide 1, title, 0:00-0:11, Dimitri

Screen: Title slide. Stay still and establish the topic.

Say exactly:

Hi, we are Dimitri and Vincent. Our project benchmarks Depth Anything V2 against classical depth from focus, then uses the focal stack to recover metric scale.

Cue: Advance to slide 2 at 0:11. Vincent starts.

## Slide 2, problem, 0:11-0:46, Vincent

Screen: Pinhole ambiguity diagram on the left, blur curves on the right.

Say exactly:

One photograph does not determine meters. A small nearby object and a large distant one can project identically, so learned inverse depth is meaningful only up to scale and shift. Defocus is different. With calibrated focus settings, thin-lens geometry ties blur to absolute depth. Each curve has one minimum: the depth where that frame is sharpest. A focal stack gives metric evidence where texture makes blur measurable.

Cue: Advance to slide 3 at 0:46. Dimitri starts.

## Slide 3, pipeline, 0:46-1:15, Dimitri

Screen: Pipeline diagram. Trace the learned branch, the focus branch, the center refinement box, then the dashed rejection path.

Say exactly:

The system has two branches. Depth Anything runs on the sharpest frame and gives relative inverse depth. Depth from focus runs on the stack and gives metric depth plus confidence. Our contribution is the center box: fit global scale and shift, then add a smooth local correction. If the fit degenerates, we reject it and keep the focus estimate.

Cue: Advance to slide 4 at 1:15. Vincent starts.

## Slide 4, learned baseline, 1:15-1:54, Vincent

Screen: NYU table and bar chart. Emphasize the median-scale, metric-checkpoint, and ViT-L rows.

Say exactly:

On 654 NYU test images, affine-aligned ViT-Large reaches AbsRel 0.055 and delta-one 0.961. The key comparison is alignment. Median scaling collapses to 0.494 because one scalar cannot correct the inverse-depth offset. The metric checkpoint outputs meters directly but is biased on NYU at 0.218. Scale is not cosmetic. We use ViT-Small for refinement because larger models add little accuracy.

Cue: Advance to slide 5 at 1:54. Dimitri starts.

## Slide 5, depth from focus, 1:54-2:25, Dimitri

Screen: Corridor focal-stack panels, then the three callout cards below.

Say exactly:

For depth from focus, we measure modified-Laplacian sharpness at every pixel in every frame. A parabola around the peak gives a sub-frame depth estimate, and the peak shape becomes confidence. In the corridor panels, textured walls and floor are confident and accurate, while the flat ceiling is not. All-focus guided smoothing fills some flat regions, but boundaries can still be wrong when blur mixes surfaces.

Cue: Advance to slide 6 at 2:25. Vincent starts.

## Slide 6, scale fitting and refinement, 2:25-2:59, Vincent

Screen: Equations. Do not read every symbol. Explain the idea and land on the rejection bullet.

Say exactly:

Our refinement combines the signals in inverse depth. First we fit global scale and shift to confident focus pixels with a Huber loss. Then we solve a linearized local correction, penalizing spatial roughness and correction size. Low-confidence pixels keep the learned shape instead of being pulled toward weak focus measurements. If the fitted slope is nonpositive, or confident coverage is too low, calibration is rejected before the metric output is trusted.

Cue: Advance to slide 7 at 2:59. Dimitri starts.

## Slide 7, synthetic results, 2:59-3:34, Dimitri

Screen: Held-out results table. Land on the combined row, then the small refined-depth figure.

Say exactly:

On the four held-out synthetic scenes, everything except the oracle row is scored without alignment. The oracle row is a reference, not a deployable result. The monocular metric checkpoint gets 0.449, smoothed focus 0.221, and oracle-aligned Depth Anything 0.271. The refined output alone is 0.259; with rejection fallback, combined reaches 0.206, the best mean error here. The margin is small though, and raw focus still wins delta-one.

Cue: Advance to slide 8 at 3:34. Vincent starts.

## Slide 8, failure case and rejection, 3:34-3:58, Vincent

Screen: Slanted failure panels and the 0.297 vs 0.087 cards below.

Say exactly:

Slanted shows why rejection matters. The learned prediction anticorrelates with focus, so the affine slope goes nonpositive. The degenerate fit scores 0.297; the focus estimate scores 0.087. The system marks the scene uncalibrated and uses the focus depth instead. Rejection does not guarantee a better merge, but it prevents broken calibration.

Cue: Advance to slide 9 at 3:58. Dimitri starts.

## Slide 9, real stacks, 3:58-4:30, Dimitri

Screen: Three DDFF examples. Treat these as qualitative visual evidence only.

Say exactly:

For real data we ran the DDFF test archive: 120 Lytro stacks, but no public test ground truth. Focus distances are missing, so we reconstruct them from the paper's refocus geometry and infer the slice order per stack. Confidence is much lower than in synthetic data. Calibration accepts 110 of the 120 stacks after per-stack normalization. Without labels, this is a qualitative sanity check, not quantitative evidence.

Cue: Advance to slide 10 at 4:30. Vincent starts.

## Slide 10, takeaway, 4:30-4:55, Vincent

Screen: Four summary cards ending on the repository link and live Q&A.

Say exactly:

The takeaway is that aligned Depth Anything is excellent on NYU, but metric checkpoints and naive scaling are not safe defaults. Calibrated focus supplies scale where texture exists, and confidence-weighted fitting makes it useful. Limits remain texture dependence, boundary mixing, missing real labels, and the synthetic-to-real gap. Thanks; we will take questions live.

Cue: End the recording immediately after the word live.

## Timing checkpoints

- 0:11: slide 2 starts (Vincent).
- 0:46: slide 3 starts (Dimitri).
- 1:15: slide 4 starts (Vincent).
- 1:54: slide 5 starts (Dimitri).
- 2:25: slide 6 starts (Vincent).
- 2:59: slide 7 starts (Dimitri).
- 3:34: slide 8 starts (Vincent).
- 3:58: slide 9 starts (Dimitri).
- 4:30: slide 10 starts (Vincent).
- 4:55: final word finished.

## If rehearsal runs long

Cut these first, in order:

1. Slide 4: “We use ViT-Small for refinement because larger models add little accuracy.”
2. Slide 5: “when blur mixes surfaces.”
3. Slide 9: “Confidence is much lower than in synthetic data.”

Do not cut the oracle caveat on slide 7, the rejection caveat on slide 8,
or the qualitative-only caveat on slide 9.

## Recording reminder

Record a 20 second sound check first. For the real take, stop after the
final word “live.” If the video is over 5:00, record again rather than
trying to talk faster.
