# Q&A prep — likely questions

Two minutes of live Q&A after the video. Short answers; defer anything deep to
the report or the webpage tables.

**Why does median scale alignment fail so badly (0.494)?**
A single scalar can rescale the prediction but cannot fix the offset in
inverse depth, and the median is easily pulled by outliers and sky or wall
regions. An affine fit q = s*d + t absorbs both and is the minimum that works.

**Why does your combined method beat DA-V2 on synthetic scenes while DA-V2 wins
on NYU?**
NYU is indoor RGB-D data close to DA-V2's training distribution. Our rendered
scenes are far from it, so even oracle-aligned DA-V2 degrades there. We read
the synthetic benchmark as a stress test, not a real-data ranking.

**How do you get focus distances for DDFF if they are not recorded?**
We reconstructed them from the DDFF paper's refocus geometry: disparities
linear in [0.02, 0.28] px, z approximately 0.14/d. We verified the
frame-to-depth ordering per stack with Spearman correlation against the
learned prior; 15 of the 120 test stacks (12%) prefer the reversed order
(results/ddff_refine.csv).

**What happens when a scene has no texture?**
The focus curve is flat, so the confidence goes to about zero and those pixels
exert no pull on the fit. The regularizers then pin the correction to zero and
the output stays near the global affine fit; if too little reliable signal
exists at all, the fit is rejected and we return the focus estimate.

**Why fit in inverse depth instead of depth?**
Relative models like DA-V2 output disparity-like inverse depth, where the
ambiguity is affine. Fitting q = s*d + t in that space is the natural
parameterization; z = 1/q converts back to meters.

**DFF raw has a higher delta-one than your combined output. Why claim it is
worse?**
Raw per-pixel maxima stay sharp where texture exists, which keeps delta one
high (0.737 vs 0.704). But its textureless outliers inflate AbsRel to 0.232
versus our 0.206. We optimize for the mean error, and the combined system is
the best on that.

**What does the confidence map actually measure?**
Peak sharpness and prominence of the per-pixel focus curve; a flat or
ambiguous curve gives low w. It tracks texture well: about 0.06-0.26 mean on
textureless regions versus 0.26-0.66 on textured ones.

**How did you pick lambda and mu, and did you tune on the test scenes?**
Both were tuned only on the two tuning scenes (gallery, stairs); the four
reported scenes were never touched during tuning. lambda = 1.0 and mu = 0.01
sat in a flat region of the ablation.

**How fast is it?**
DA-V2 ViT-S runs at about 52 ms mean and 53 ms median per NYU image in the
committed laptop run. ViT-L is about 323 ms mean. The DFF and refinement
stages are CPU numpy over the stack and run in seconds per scene.

**What is defocus veiling?**
Blurred texture from a near surface bleeds over a flat region behind it and
lifts the focus measure there, so confidence can read high at occlusion
boundaries where the estimate is actually wrong. It is a real failure mode of
the measurement, not a renderer bug.

---

# Harder questions and exact cautions

Use these if the instructor pushes past the easy answers.

**What is actually novel?**
Depth Anything and depth from focus are existing methods. The project contribution is the test-time fusion layer: confidence-weighted robust affine fitting, a regularized local correction, rejection of degenerate calibration, the benchmark, ablations, and failure analysis. Do not claim a new learned architecture.

**Is this still monocular depth estimation?**
The learned prior is monocular, but the full metric system uses multiple focus settings from one camera. Say that directly. Do not claim the final system is single-image monocular depth estimation.

**Are the aligned NYU numbers deployable?**
No. They are oracle-alignment numbers that isolate shape quality after removing scale and shift. The deployable metric-monocular comparison is the unaligned metric checkpoint, which gets 0.218 AbsRel on NYU.

**How much of the synthetic gain is just rejection?**
A large part. Refined alone averages 0.259 and combined 0.206; most of that difference is the slanted fallback, 0.087 instead of 0.297. The local correction still helps on the three calibrated scenes overall, but rejection prevents the largest failure.

**Does combined always beat both inputs?**
No. Raw DFF has higher delta-one, 0.737 versus 0.704. Shelves favors the focus fallback, and objects is a mediocre accepted merge. The supported claim is better mean AbsRel and RMSE across the four held-out scenes, not universal improvement.

**Does 110 of 120 DDFF calibrations mean real-world accuracy?**
No. It only means the fit passed degeneracy checks after per-stack confidence normalization. DDFF test has no public ground truth, so real-data accuracy is still unvalidated.

**Does DDFF have no labels anywhere?**
No. The public test split lacks labels. Train/validation labels exist but were not evaluated in this project. Say exactly that.

**How were DDFF focus distances reconstructed?**
The paper samples ten slices linearly in disparity from 0.28 to 0.02 pixels. Because disparity is reciprocal in depth, z = 0.14/disparity gives nonlinear focus distances from about 0.5 to 7 m. They are not linearly spaced in depth.

**Why do 15 of 120 DDFF stacks prefer reversed ordering?**
The archive does not clearly document slice direction. As a heuristic, both directions are tested and the one better rank-correlated with the learned prior is used. Fifteen of 120, or 12.5%, prefer reversed ordering. This is partly circular and only an ordering heuristic, not proof of a physical reversal.

**Does confidence mean correctness?**
No. It measures focus-curve peak sharpness, prominence, and texture support. Defocus veiling can make a wrong boundary pixel look confident.

**Did confidence weighting win its ablation?**
No. Uniform weighting was slightly better on the tuning mean, mainly because of gallery, while confidence weighting helped on stairs. Confidence is still useful for coverage, smoothing, and rejection, but do not claim the weighted data term won that ablation.

**Is the implementation really depth from defocus?**
Algorithmically it is depth from focus: find the sharpest frame and interpolate around the peak. Defocus is the physical cue, but the method does not estimate blur kernels or solve a formal depth-from-defocus inverse problem.

**Is the positivity constraint exact?**
No. The implementation solves the unconstrained sparse linear system and then clips q positive. A fully constrained solver would be cleaner.

**How fast is it?**
ViT-S recorded 52 ms mean and 53 ms median per NYU image in the committed laptop run; ViT-L was 323 ms mean. The DFF and refinement stages are unoptimized CPU NumPy/SciPy and take seconds per scene. It is not real time.

**Are four synthetic scenes enough?**
No. They are controlled evidence, not statistical proof. There is one noise realization per scene and no variance estimate. The right conclusion is that guarded fusion is promising and the failure modes are clear.

**What would you do next?**
Quantify on DDFF trainval or capture focal stacks with recorded focus distances, run multiple seeds and report variance, design a boundary-aware confidence measure, test all-focus input to DA-V2, and build a selector for mediocre accepted merges.

# Do not say

- The final system is purely monocular single-image depth estimation.
- Combined never does worse than either component.
- 110/120 calibrated means good real-world accuracy.
- DDFF has no ground truth anywhere.
- Oracle-aligned results are deployable.
- Confidence measures correctness.
- DDFF focus distances are linearly spaced in depth.
- The confidence-weighted objective wins its ablation.
- The method is real time.
- The results are statistically significant.
