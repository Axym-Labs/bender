# BENDER and the class of admissible bends

The [source-coordinate derivation](SOURCE_BENDS.md) treats bends as simultaneous constraints on a shared displacement and inference as conditional estimation. It drops the exact inverse requirement. This page documents the earlier, more restrictive model used in the released experiments.

## The generative assumption

Draw a low-dimensional code from a simple distribution. To increase its dimension, add transverse coordinates with small variation and embed in a larger space. Bend this space in a way that preserves a set of linear readings. Repeat. Setting each new transverse coordinate to zero gives the noiseless decoder. The encoder estimates the nearest point of each sheet in reverse order and passes its coordinates to the next block.

### A bend in the ambient space

Use column vectors here. The code stores batches of row vectors and transposes the linear maps accordingly. Let $N$ read $k$ numbers from an ambient vector, let $V$ place a displacement in the ambient space, and choose a fixed offset $c$. Impose $NV=0$.

$$
F(x)=x+V\phi(Nx-c),\qquad F^{-1}(y)=y-V\phi(Ny-c).
$$

Indeed $NF(x)=Nx$. This proves both inverse identities by substitution. For several displacements in parallel the cross-conditions $N_i V_j=0$ hold for every pair. They make the individual bends commute. Different blocks can change their reading directions.

* **Algebra.** Every single-valued, finite function on the reachable readings with the right output dimension is admissible. It can mix inputs, saturate, lose sign or jump. For a particular displacement $h(x)$, the exact condition for the two-sided subtractive inverse is $h(x+h(x))=h(x)=h(x-h(x))$. Factoring through invariant readings is a sufficient structural condition. Arbitrary invertible maps need not have this form.
* **Probability.** Require measurability for random variables. In coordinates parallel and perpendicular to the row space of $N$, each fiber is translated by a fixed vector. Fubini's theorem gives preservation of Lebesgue measure, including for measurable discontinuous profiles. Wherever the profile is differentiable, Sylvester's determinant identity gives $\det(I+V D\phi N)=\det(I+D\phi NV)=1$. This applies to the bend alone. A full-dimensional affine embedding can contribute a determinant. Dropping transverse coordinates loses information.
* **Geometry.** Continuity gives a homeomorphism. A locally Lipschitz profile gives a locally Lipschitz inverse. A smooth profile gives a smooth sheet, and ReLU gives a piecewise affine one. An arbitrary discontinuous profile need not define a continuous sheet or admit a closest point.
* **Estimation.** Least squares needs finite second moments of the features. Derivative-based steps need a usable linearization. A jump with zero derivative almost everywhere, for instance, is a poor candidate for this fitting procedure. These conditions are stronger than those for the inverse.

This is an additive coupling as in [NICE](https://arxiv.org/abs/1410.8516) in a learned basis. See [Shear](blocks/bends.py) for the general map.

### From the bend to the residual block

Let $Q$ have orthonormal columns spanning the reading subspace and let $A=Q^\top L$ be square and invertible. Start from $x=b+Lt+Ue$, with $U$ an orthonormal basis for the complementary subspace and $e$ transverse noise. Define $R=A^{-1}Q^\top$. Then $RL=I$ and $RU=0$. Apply a shear with displacement $V\phi(NR(x-b)-c)$, where $Q^\top V=0$. The noiseless sheet and its linear read are

$$
g(t)=b+Lt+V\phi(Nt-c),\qquad R(g(t)-b)=t.
$$

Here $N$ acts on sheet coordinates. Readings are exact even with noise confined to the complement. Under this special noise model a linear read already suffices for the inverse. Nearest-point projection is a different inference criterion, appropriate to an isotropic ambient error model. It can move a reading when deviations from the sheet have a component along its tangent. A stack of noiseless sheets has an exact left inverse. Projecting each sheet separately need not give the nearest point on their composition.

On an image grid the reading at each site uses its own nonoverlapping patch. At every kernel offset $Q^\top V_\delta=0$, with $Q^\top L_0=A$ and $Q^\top L_\delta=0$ at the other offsets. These conditions suffice even when neighboring activations enter the displacement. For $C$ channels and patch side $p$, $M<Cp^2$ leaves at least one direction for motion. Local shared weights encode translation equivariance in the interior. Zero padding fixes a boundary convention.

### What the solvers require

Write $s=Nt-c$ and $J=L+V D\phi(s)N$. The default encoder takes one conjugate-gradient step from zero on $J^\top J\,\Delta=J^\top(x-g(t))$, starting at the linear read, and forwards $t+\Delta$. On the sheet the residual vanishes. The direct read is exact there even if numerical conditioning makes finite-precision cancellation imperfect.

The forward construction alternates projection, a local change in the readings and offsets, and regression of the linear coefficients. With the positions and features fixed, the decoder is linear in $b,L,V$. A change of profile parameters contributes $V D\phi(s)(\Delta N\,t-\Delta c)$. The solver removes the part that a refit of the linear coefficients can already explain. This is a local approximation, with no claim of global convergence.

[Block](blocks/block.py) implements scalar profiles with elementwise derivatives. ReLU uses slope zero at its kink. The ReLU solver can divide a normal and its offset by the same positive factor and absorb that factor into the output weights. Softplus and tanh keep their scales. Their derivative weights enter squared in the local curvature approximation. The center prior is then a prior on the zero of the preactivation. A smooth profile has no literal crease. These two alternatives serve as numerical examples. The reported fits use ReLU.

[Tests](test_geometry.py) check inverse identities, incompatible directions, the unit Jacobian determinant for smooth cases, the sheet read, derivative and adjoint, mixed convolutional and dense composition, and serialization.
