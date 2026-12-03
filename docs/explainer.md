# Explainer: the concepts behind each step

## The observation equations

Code (pseudorange) and carrier phase for satellite s, receiver r, frequency i:

    P_i = ρ + c(dt_r − dt^s) + I_i + T + e_P            (decimetre–metre noise)
    λ_i Φ_i = ρ + c(dt_r − dt^s) − I_i + T + λ_i N_i + e_Φ   (millimetre noise, unknown integer N)

The ionosphere delays code and advances phase by `I_i ∝ 1/f_i²`. That's why the iono-free combination
`(f1² P1 − f2² P2)/(f1² − f2²)` removes it.

## From broadcast ephemeris to a satellite position

1. Solve Kepler's equation `M = E − e sin E` iteratively.
2. True anomaly, argument of latitude, plus the six harmonic corrections (Cuc, Cus, Crc, Crs, Cic, Cis).
3. Rotate to ECEF with the longitude of the ascending node corrected for Earth rotation.
4. Evaluate at **transmit time** = reception time − travel time (iterate), then rotate by Earth's rotation
   during the travel time (Sagnac, ~30 m if ignored).
5. Satellite clock: polynomial (af0, af1, af2) plus the relativistic eccentricity term `F e √A sin E`. TGD
   applies to single-frequency L1 only.

## Least squares vs Kalman filter

Least squares solves each epoch on its own. The EKF carries information forward through a process model.
For a static antenna that means averaging, which is why the static EKF has half the horizontal error of
epoch-wise least squares. With the kinematic process noise it would track a moving rover instead.

## Dilution of precision

`Q = (HᵀH)⁻¹` maps range errors to position errors. HDOP and VDOP are the square roots of the rotated
diagonal. Vertical is always worse, because all satellites are above the horizon.

## Differencing

* Single difference between receivers: the satellite clock cancels, and orbit and atmosphere almost cancel
  over short baselines (DGNSS).
* Double difference (also between satellites): the receiver clocks cancel. What's left is geometry +
  λ·(integer ambiguity) + noise.
* The DD covariance is not diagonal. All DDs share the reference satellite, so `R = D Σ Dᵀ` has the
  reference satellite's variance in every off-diagonal element.

## Ambiguity resolution with LAMBDA

Float ambiguities from the EKF are real-valued and strongly correlated, so rounding them one by one
fails. LAMBDA:

1. factorises `Q = LᵀDL`;
2. applies integer-preserving transformations (Z) that decorrelate the ambiguities, so the search space
   becomes nearly spherical;
3. searches for the integer vector minimising `(a − z)ᵀQ⁻¹(a − z)`, keeping the best two;
4. validates with the **ratio test** (second best ÷ best ≥ 3): is the best clearly better than the
   runner-up?

When accepted, the position is conditioned on the integers: `x̌ = x̂ − Q_xa Q_a⁻¹ (â − ǎ)`. That's the
jump from 8 cm (float) to under 1 cm (fixed).

## Cycle slips

When the receiver loses lock, the integer changes. Two detectors are used: the receiver's loss-of-lock
indicator (LLI bit 0), and jumps in the geometry-free combination `λ1Φ1 − λ2Φ2`, which removes geometry
and clocks and leaves only ionosphere (slowly varying) plus ambiguities.

## Why the receiver clock matters for RTK

Time tags are in receiver time. A 5 ms clock offset means the satellite is about 15 m further along its
orbit than assumed. In a double difference the effect is `Δ(range rate) × Δt`, which reaches decimetres
to metres. The fix: estimate each receiver's clock with SPP and compute satellite positions at the true
reception time. RTKLIB does the same.

## Likely interview questions

* *Why does RTK need a base station within ~10–20 km?* Spatial decorrelation of the ionosphere and
  troposphere grows with distance. Beyond that, residual DD ionosphere stops integers fixing reliably.
* *Float vs fixed?* Float = real-valued ambiguities (decimetres). Fixed = integers validated by the ratio
  test (centimetre or millimetre).
* *What is PPP?* Precise orbits and clocks replace the base station. You get centimetre accuracy anywhere,
  but convergence takes tens of minutes, unless you use PPP-AR or regional corrections (PPP-RTK).
