# Bends in source coordinates

These gradient experiments drop the requirement that a bend preserve a readable copy of its input. The [original construction](GEOMETRY.md) remains available. The difference matters when a generator maps several states to the same observation, or mixes many channels before producing a few pixels.

## What still follows from the model?

Suppose a continuous response is affine on either side of a source hyperplane $w^T t=c$. The two slopes agree in every direction parallel to the boundary. Their difference must therefore be $v w^T$ for some output vector $v$. Continuity fixes the difference of the intercepts at $-vc$. If the jump at each boundary is independent of which other boundaries have been crossed, superposition gives

$$
g(t)=b+Lt+\sum_j v_j(w_j^Tt-c_j)_+.
$$

This explains both the linear path and the two-layer branch. More generally, a response whose derivative changes along one measurement with profile $a_j$ has a scalar bend $\phi_j$ with $\phi_j'=a_j$. The experiments use ReLU. There is no restriction on the direction of $v_j$. A left read $R$ with $RL=I$ and $Rv_j=0$ recovers the old special case.

For a chain $t_{i-1}=g_i(t_i)$ with noisy observations at the pixels, the inward message is a likelihood $m_i(t)=m_{i-1}(g_i(t))$. Several source positions can remain plausible. For independent process noise at a stage, one would average this expression over that noise. The posterior at the innermost state is proportional to the product of its prior and the final likelihood. The experiments below use deterministic stages and a point estimate. They neither enumerate alternative preimages nor compute a normalized image density.

## A practical inference step

Let $G$ denote one stage or the whole generator. Near a proposal $z$, with residual $r=x-G(z)$ and derivative $J$, a spherical Gaussian observation model gives a local negative log likelihood proportional to $\|r-J\delta\|^2$. With a locally flat prior, set $g=J^Tr$. Minimize along $g$ to get

$$
z^+=z+\frac{\|g\|^2}{\|Jg\|^2}g.
$$

A zero score leaves the proposal unchanged. This first conjugate-gradient step uses only directional derivatives and their transposes. It leaves local null directions unresolved. The true residual can increase after crossing a bend. Neither uniqueness nor monotonicity is guaranteed.

- **Compact model.** [The encoder](blocks/source.py) starts each stage with a ridge regression on the center of the linear path, then applies the step to the complete stage. This gives a computable starting point even when the skip is rank deficient. The extra joint step uses the full decoder to include dependencies that separate local regressions miss. All parameters belong to the generator. Training retains the location and sensitivity priors on the bends.
- **Larger models.** [The encoder](evidence_experiment.py) learns a proposal with its own parameters. Only the corrected coordinates enter the training losses, evaluation and density fit. The [correction](blocks/evidence.py) depends on the same weights that generate samples. This is an amortized inference choice. The geometric assumptions alone do not specify the proposal network. Compared with the corresponding autoencoder, the correction introduces computation without adding weights.

## Matching vision architectures

1. Shared measurements with bounded spatial support give convolutions. Overlapping support lets neighboring pixels inform several source estimates.
2. Composing several bends at a fixed scale lets the response change several times before a change in resolution. Without an exact local read the old bound $M<Cp^2$ on the number of source channels per patch no longer applies. Additional channels do not create independent observations.
3. A learned global component and a local field model the common and location-specific causes of the image. Pooling aggregates evidence for the 224 shared values. A 4×4 field retains two values per position.
4. Softmax attention can average a possible shared cause over candidate source patches. Writing $a$ for this estimate, a conditional bend gives $x+f(x+a)$. A direct displacement as well gives $x+a+f(x+a)$. Both use the same normalized attention and feedforward layers. The comparison changes this term in both directions.
5. Normalization sets the units of the measurements. For a standardized scalar with learned gain and shift, the ReLU knee is at $-\beta/\gamma$ when $\gamma\ne0$. Starting at zero shift centers it initially. A continuing prior on knee location would also penalize movement away from the center. Layer normalization standardizes channels within a token and gives no such population guarantee.

The large runs share the vision reference's L1, paired-view and adversarial training losses. The quadratic inference step approximates a measurement likelihood. The training losses are surrogates, and the large runs omit the compact model's explicit bend penalties. The density used for sampling is fitted after training.

During linearization the decoder holds batch moments fixed so the derivative refers to one image. Only the final reconstruction updates running moments. At evaluation the two calls share one frozen generator. The optional `--clean-moments` diagnostic re-estimates the buffers on 4,096 clean training images. It first estimates the decoder moments at the proposal, then at the corrected codes. It uses the latter for both calls and saves separate results.
