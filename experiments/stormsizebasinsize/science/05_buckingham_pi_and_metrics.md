# Buckingham Pi groups and hydrograph metrics

Use inputs L_s, A_b, Delta, I, T_s, T_b, and I_0. Their columns in
the dimensional exponent matrix, with rows L then T, are
`(1,0), (2,0), (1,0), (1,-1), (0,1), (0,1), (1,-1)`.
The rank is two. A_b and T_b form an independent repeating pair.
An immediately generated basis is L_s/sqrt(A_b), Delta/sqrt(A_b),
I T_b/sqrt(A_b), T_s/T_b, and I_0 T_b/sqrt(A_b). Equivalently use
`s = L_s/sqrt(A_b)`, `r = Delta/L_s`, `i = I/I_0`,
`f = T_s/T_b`, and `p_0 = I_0 T_b/sqrt(A_b)`. The observed NSE
is already dimensionless, so it adds one output group if included in
the matrix. Additional hydraulic controls, including slope, roughness,
grid ratios, geometry and the observation window, are held fixed where
possible and otherwise condition this reduced model.

Let P be the fine-grid event depth and B its piecewise-constant coarse
block mean before remapping. The shape-independent length
`L_s = integral(P) / sqrt(integral(P²))` equals the square root of
the effective rain-covered area. It gives the physical footprint
area after squaring for a uniform wet patch. It does not encode
orientation or spacing among disjoint cores.

Define `U = 1 − integral(B²) / integral(P²)`. Conservation of the
mean within each block implies that the numerator after normalization
is also the squared fine-minus-coarse residual. Use the composite
**X = i f s² U** as a candidate loss predictor. This replaces the
earlier Gaussian-kernel attenuation approximation. The area term is
effective rain area divided by basin area. U is measured with the
same projection used in the experiment, including partial edge blocks.
Use separate component ratios as baselines. The direct basin-smearing
ratio Delta/sqrt(A_b) is the product of r and s.

Use [Nash–Sutcliffe efficiency](https://doi.org/10.1016/0022-1694(70)90255-6)
over the same fixed event-plus-recession window. An identical
nonconstant hydrograph scores 1 and lower values are allowed, including
negative values. Return undefined when the reference variance is zero.
Archive peak and timing errors, within-window outlet-volume and D8-mask
rainfall-volume ratios, reference and constructed tail fractions, mass
residuals, and the section fraction of domain outflow. The same
uncalibrated model is used twice. The score measures fidelity in this
paired setup, not the best achievable score of a calibrated model.

The storm ratio is analogous to [Ogden and Julien's 1994 ratio](https://doi.org/10.1016/0022-1694(94)90043-4)
with a different storm-length definition. They fit a spatial covariance
decay length to 27 radar scans. Their separate watershed-smearing
ratio uses the same square-root-of-area convention as this project.
[Their 1993 study](https://doi.org/10.1029/93wr00924) relates duration
to time to equilibrium. The pilot uses an independent median-volume
lag for response time.
The rank argument follows [Buckingham](https://doi.org/10.1103/PhysRev.4.345).
