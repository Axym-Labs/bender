# BENDER with source-coordinate bends

Suppose a hidden position determines how a surface bends in several directions. Each bend expresses a preference for where the **same output point** should lie. The point can satisfy some preferences only approximately. This gives a probabilistic reason to evaluate several bends in parallel, even when the resulting map folds back on itself.

## One position, several measurements

Let $t$ be a point in source coordinates. Start at $b+Lt$ and write $d$ for the displacement from there. A bend reads one signed position $s_j=w_j^\top t-c_j$ and specifies a preferred value $\phi_j(s_j)$ for the component $a_j^\top d$. A profile may turn once, turn several times, or vary smoothly along its axis. It can change sign or saturate. Neither a preserved subspace nor a kink is required. An affine profile contributes only an affine term.

For instance, two measurements may both concern the vertical position of a point. One favors a height that increases with the first source coordinate, the other favors a height that varies periodically with the second. Even if they conflict, one can ask for the height most consistent with both. Applying a sequence of vertical shifts would describe a different process.

**Model assumption.** Relative to an undeformed state with precision $P\succ0$, each measurement contributes a quadratic penalty for missing its preferred value. Collect the output readings as the rows of $A$, the source readings as the rows of $W$, and the positive measurement precisions in a diagonal matrix $\Lambda$. Let $f(t)=\phi(Wt-c)$. Define a normalized conditional law by

$$
p(d\mid t)\propto
\exp\left[-\frac{d^\top P d+(Ad-f(t))^\top\Lambda(Ad-f(t))}{2\tau^2}\right].
$$

This is a product of local Gaussian factors on a shared displacement. The normalization is over $d$ for each fixed $t$. The factors can refer to the same component, so the resulting readings need not be statistically independent. The modeling choices are a common source, fixed precisions and no interactions between the discrepancies in this basis. A joint group of readings can instead specify a vector-valued profile. The assumption can fail when one bend changes how another reads the source.

Completing the square gives

$$
H=P+A^\top\Lambda A,\qquad
D\mid t\sim\mathcal N(Vf(t),\tau^2 H^{-1}),\qquad
V=H^{-1}A^\top\Lambda.
$$

Consequently the mean response, also the zero-temperature limit, is

$$
\boxed{g(t)=b+Lt+V\phi(Wt-c).}
$$

With two scalar measurements of height, unit measurement precisions and unit anchor precision, the height is $(\phi_1+\phi_2)/3$. This illustrates why the contributions add and why their weights depend on the other measurements. If reliability varies with position, $H$ and $V$ can depend on $t$ and a fixed output matrix need no longer suffice.

### Why there is no inverse constraint

In the [original ambient construction](GEOMETRY.md), applying one transformation changes the input of the next. To evaluate the readings once and subtract the resulting shifts in reverse, the construction kept every reading invariant under every shift. A general sequence of nonlinear maps still cannot be collapsed this way.

Here the measurements are specified at the same **source** before any output is drawn. Permuting the factors leaves the conditional law unchanged. The output is drawn once. If a later measurement must see a changed position, it belongs to a subsequent block. This distinguishes width from depth without requiring commuting transformations. A left read $R$ with $RL=I$ and $RV=0$ remains a special case.

**Any output matrix is possible for the mean.** Given $V$, choose $\lambda>\lVert V\rVert_2^2$, $\Lambda=\lambda I$, $A=V^\top/\lambda$ and $P=I-VV^\top/\lambda$. Then $P\succ0$, $H=I$ and $H^{-1}A^\top\Lambda=V$. This also works for dependent or opposing directions, with unrestricted measurement scales. We fit $V$ directly. There is no matrix solve in the resulting decoder, and the factors are not uniquely identifiable from its mean. Additional restrictions on the precisions would change that conclusion.

**Scope of the geometry.** Finite measurable profiles suffice for a probability kernel. Conditional expectations require integrability, and the squared-error argument below needs second moments. Continuous profiles give continuous responses. For differentiable scalar profiles the tangent is $L+\sum_j v_j\phi'_j(s_j)w_j^\top$. Each contribution varies along a single source axis. A ReLU gives one abrupt change of slope as a special case. Nothing in the derivation uses continuity to protect an output direction. A discontinuous response may no longer be a continuous sheet.

## The inward problem is estimation

Draw $Z=T_K$ from a low-dimensional prior. Generate $T_{i-1}$ from $T_i$ using the response above, optionally with innovations, and observe $X$ through a measurement model at $T_0$. With deterministic stages, generation is a sample from the prior followed by the composed decoder $G$. No dimensions need to be recovered uniquely. A density on latent positions alone is generally insufficient to score the likelihood of an image.

For squared error in latent coordinates the best readout is

$$
m(x)=\mathbb E[Z\mid X=x]
=\frac{\int z\,p(x\mid z)\,p_Z(dz)}{\int p(x\mid z)\,p_Z(dz)}
$$

when the observation likelihood exists and the denominator is positive. The conditional expectation still makes sense almost surely for singular models. The identity
$\mathbb E\|Z-h(X)\|^2=\mathbb E\|Z-m(X)\|^2+\mathbb E\|h(X)-m(X)\|^2$
follows by conditioning the cross term on $X$. It gives a way to fit a feedforward estimate with simulated source and observation pairs. Multiple possible sources can have a mean that is itself implausible. For clean image prediction the analogous target is $\mathbb E[G(Z)\mid X]$, which generally differs from $G(m(X))$.

The tower property gives an exact message for **any** integrable statistic $h$,

$$
\mathbb E[h(T_i)\mid X]
=\mathbb E\!\left[\mathbb E[h(T_i)\mid T_{i-1}]\mid X\right].
$$

This uses the Markov property. Passing only the mean into a nonlinear conditional expectation is an approximation. For example, take $Z$ in $\{1,4\}$, draw $U=\pm\sqrt Z$ with equal sign probabilities, and observe $X=|U|$. Then $\mathbb E[U\mid X]=0$ but $\mathbb E[Z\mid X]=X^2$. A second moment suffices here. A full likelihood or richer feature statistics may be needed elsewhere.

### The gradient fit

A feedforward encoder can learn a statistic useful for the next stage. In the compact model let $r=R(x-b)$ be a learned first estimate. Approximate the conditional expectation of the residual $T-r$ in the span of the generator's own source features. This gives

$$
\widehat t=r+C\phi(Wr-c).
$$

For fixed features $f$, the best linear residual coefficient under squared coordinate loss is $\mathbb E[(T-r)f^\top]\,\mathbb E[ff^\top]^\dagger$. This motivates the form of the readout. The gradient experiment learns $R$ and $C$ directly and shares $W,c$ with the generator. The source features can be evaluated once. No decoder call, transpose pass, or linear solve is required at inference.

**A readout with shared displacement weights.** Let $X=b+LT+Vf(T)+\epsilon$. For any $R$, defining $r=R(x-b)$ gives the exact identity

$$
\mathbb E[T-r\mid x]=(I-RL)\mathbb E[T\mid x]-RV\,\mathbb E[f(T)\mid x]-R\,\mathbb E[\epsilon\mid x].
$$

If the linear read is already useful, try retaining just the bend contribution and evaluating its features at $r$. This gives $C=-RV$. The first and last terms are omitted as an approximation. Even zero-mean noise can have a nonzero conditional mean, and the feature at a mean can differ from the mean feature. We impose no left-inverse condition. The product can be cached in advance, so both versions have the same feedforward evaluation cost.

**What the fit establishes.** Training with image reconstruction, paired views and the optional critic is an indirect objective. It does not by itself identify a posterior mean. The compact fit retains its bend location and sensitivity penalties. The larger tests use a separately parameterized encoder and omit those penalties. For a fixed fitted generator one can independently check the estimate by regressing generated coordinates on observations or testing whether its residual is orthogonal to functions of the observations. The flow for generation is fitted to the resulting frozen codes.

The optional `--source-regression` experiment adds $\tfrac12$ times mean squared coordinate error on pairs $(G(z),z)$ already produced during training. It treats both as fixed and updates only the encoder through this term. The training code distribution approximates the prior during fitting. Batch normalization uses a separate batch of generated examples without updating inference buffers. This is a regression under a changing empirical law, so exact calibration under the final sampling distribution is an empirical question.

The optional earlier solver linearizes $G$ at a proposal $z$ and takes one least-squares step along $g=J^\top(x-G(z))$ with length coefficient $\|g\|^2/\|Jg\|^2$. This targets a local likelihood mode under spherical observation noise. It need not agree with the posterior mean. The solver is an experimental control, separate from the feedforward derivation.

## Which vision operations follow?

1. **Repeated residual stages.** A new set of measurements may depend on the preceding response, even at constant resolution. Setting $L=I$ gives a residual stage. Repeated stages need no intermediate rank reduction. A pointwise rectifier after an addition can be represented as a further response with zero linear skip.
2. **Overlapping convolutions.** Translation sharing and bounded neighborhoods make $L,W,V$ convolutional. Sharing a source site across neighborhoods is allowed. This assumes locality of the mean maps. Sparse physical measurements $A$ alone would not ensure a local $H^{-1}$. A wider hidden state does not create independent information. The original $M<Cp^2$ bound reserved room for a preserved patch read and has no role here.
3. **Attention and multiple scales.** If the relevant neighbor $J_i$ has conditional probabilities proportional to $\exp(q_i^\top k_j/\sqrt d)$, its expected value vector is the attention output. This is an extra conditional dependence assumption. With that context $a$, a conditioned response is $x+f(x+a)$, and allowing a direct displacement gives $x+a+f(x+a)$. These can use a vector-valued measurement or a separate context stage. Neither general attention nor layer normalization is a scalar ridge function of a single raw axis. Separate grids assume interactions at more than one spatial scale.
4. **Normalization.** Frozen channel normalization is affine and can be absorbed into the measurements. Training-time batch statistics couple examples, so they approximate the fixed units of a single-example model. Layer normalization is a deterministic change of measurement within a token and requires the grouped extension. A learned shift moves the zero crossing. Normalization alone does not impose a prior keeping bends near the center.
5. **Shared and spatial coordinates.** A latent pair $(z_g,z_s)$ can jointly generate all sites from a shared cause and a field of local causes. Their joint prior need not factorize. Averaging over sites is a recognition assumption, exact up to scaling for equal-precision independent Gaussian measurements of a common mean. It can lose information for dependent sites. The split into 224 shared and 32 spatial values is an experimental choice. Which coordinates should agree across augmented views is a separate prior.

These assumptions admit the larger architectures. They do not uniquely derive them. In particular, with an independent feedforward encoder and an ordinary residual decoder, the computational graph can coincide with that of an autoencoder. A distinctive claim about inference then requires a test of the estimator or additional structural sharing.
