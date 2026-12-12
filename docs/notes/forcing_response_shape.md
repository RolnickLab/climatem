# The shape of the CO2 and CH4 response: what is fixed by physics, what the model learns

Half a page for the method chapter. References checked online on 2026-12-01 (DOIs below); the numbers marked
"(verified)" were read from the papers' abstracts/text, the one marked "(check)" was not.

## Radiative forcing is logarithmic in CO2

The extra energy that CO2 keeps in the climate system, the radiative forcing ΔF in W m⁻², grows with the
logarithm of the concentration, not with the concentration itself:

    ΔF_CO2 = 5.35 · ln(C / C₀)        (Myhre et al., 1998, Geophys. Res. Lett. 25(14), 2715–2718, doi:10.1029/98GL01908; verified)

with C the CO2 concentration and C₀ a reference (pre-industrial, about 280 ppm). Every doubling adds the same
forcing, 5.35 · ln 2 ≈ 3.7 W m⁻²: 280 → 560 ppm and 560 → 1120 ppm each add 3.7 W m⁻². Etminan et al. (2016,
Geophys. Res. Lett. 43(24), 12614–12623, doi:10.1002/2016GL071930; verified) refined this with terms for the
overlap with N2O and for high concentrations; IPCC AR6 WG1 (Forster et al., 2021, chapter 7 and its supplementary
Table 7.SM.1, valid for 180–2000 ppm CO2) uses the Etminan form, and gives 3.93 W m⁻² effective forcing for a
doubling (verified). Etminan's CO2 forcing is about 10 % above the Myhre log at 2000 ppm (verified, abstract) and
less than that at 1120 ppm (my inference) — far below the model errors in this work (a factor 2–3).

## Methane is closer to a square root

    ΔF_CH4 ≈ 0.036 · (√M − √M₀)        (Myhre et al., 1998; IPCC TAR Table 6.2), M in ppb (verified in secondary sources)

with an overlap correction for N2O that we ignore. The indirect effects of CH4 (ozone, stratospheric water
vapour) add substantially to the direct forcing (AR6 chapter 7; exact share: check before quoting); Etminan et al.
(2016) raised the direct 1750–2011 CH4 forcing from 0.48 to 0.61 W m⁻² (verified). In this work the indirect
effects are absorbed into the learned strength.

## Temperature follows the forcing, with a lag

The global-mean temperature change is the forcing times a sensitivity, reached with a delay because the ocean
takes up heat:

    ΔT(t) = λ · ΔF  at equilibrium;   ΔT lags ΔF by years to centuries on the way there.

The equilibrium climate sensitivity ECS is the warming for one doubling once the system has settled; the
transient climate response TCR is the warming at the moment of doubling under a 1 % per year increase. For
NorESM2-LM, ECS = 2.54 K (Gregory method, first 150 years of abrupt-4xCO2) and TCR = 1.48 K (Seland et al., 2020,
Geosci. Model Dev. 13, 6165–6200, doi:10.5194/gmd-13-6165-2020; verified, Sect. 4.3); our FaIR
calibration on NorESM's historical and SSP runs gave ECS 2.2–2.3 K and TCR 1.4–1.6 K, consistent with that.

## What this fixes in the model, and what it leaves open

In the model the next value of the global latent is predicted from its own past and from the forcings. With
the physics shape switched on, the forcing part is

    a · Σ_j w_j · ln(CO2_j / CO2_PI)  +  b · Σ_j v_j · (√(CH4_j / CH4_PI) − 1)

where j runs over the lag windows and the long averages of each gas, w and v are the attention weights (which
lags matter), and a and b are two learned numbers: the strength of the response per doubling of CO2 and per
unit of √CH4. The shape is fixed; only the strength and the lag weights are learned. The training scenarios
contain about one doubling of CO2 (280 → 600 ppm), which determines a; the response to two doublings (4 × CO2)
then follows from the shape rather than from weights the training data never constrained.

What this does not fix: the timing. The log form says how large the warming is once the system has settled,
not how fast it gets there. The delayed part of the response (the slow rise after a step) is a separate
problem and needs either a slow state in the model or training data in which CO2 stops rising while the
warming continues.

Caveats to state in the thesis: (1) the log is an approximation that weakens at very high CO2 (Byrne &
Goldblatt, 2014, Geophys. Res. Lett. 41(1), 152–160, doi:10.1002/2013GL058456; verified); (2) the sensitivity λ is not perfectly constant — NorESM
warms somewhat more per doubling at 4 × CO2 than at 2 × CO2; (3) the CH4 overlap and indirect terms are
folded into b; (4) imposing the shape is an assumption; it is the assumption every simple climate model
(FaIR, MAGICC) makes, and it is what lets the response be identified from scenarios that cover only one doubling.
