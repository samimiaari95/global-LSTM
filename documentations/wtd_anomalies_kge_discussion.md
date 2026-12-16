# Water table depth anomalies, KGE, and ensemble evaluation

The temporary CONUS experiment compares two ways of processing monthly water table depth (WTD) from the same 100-member ensemble and the same nearest-well observations. Both evaluations cover January 2020 through December 2024 at 784 cells, giving 47,040 paired cell-months. The European TSMP-G2A comparison illustrates what happens when two individual time series are standardized separately. [CONUS baseline](conus_pipeline.md) · [Temporary CONUS experiment](../temporary_projects/conus_mean_only_anomalies/README.md) · [TSMP-G2A comparison](tsmp_g2a_comparison.md)

## 1. What standardization changes in KGE and alpha

The anomaly version of Kling–Gupta efficiency (KGE) used here is

$$
\mathrm{KGE}=1-\sqrt{(r-1)^2+(\alpha-1)^2+(\beta-1)^2},
\qquad \alpha=\frac{\sigma_P}{\sigma_O},
\qquad \beta=1.
$$

Here \(r\) is Pearson correlation, and \(\sigma_P\) and \(\sigma_O\) are the prediction and observation standard deviations over the paired months. The usual KGE bias ratio divides the prediction mean by the observation mean. Calendar-month centering drives both means to zero on the evaluation samples used here, so the evaluator fixes \(\beta=1\). That leaves correlation and the variability ratio as the two components of anomaly KGE. [KGE implementation](../LSTM_model/utils/utils.py#L59)

When two individual series are separately standardized to unit variance on the scored sample, \(\alpha=1\) by construction. KGE then carries exactly the same information as Pearson correlation. This happened in the 2001–2012 **TSMP versus observations** comparison. Both series were restandardized for each calendar month, and the common mask retained complete groups of years for the calendar months it kept. Both temporal SDs were one to floating-point precision at all 1,448 scored cells, including the 294 with partial calendar-month coverage. TSMP KGE and Pearson correlation agreed within \(2.1\times10^{-16}\). [Paired European series](../outputs/EU_74_-48_69_20/tsmp_g2a_comparison/run_20261215/matched_monthly_series.nc) · [TSMP and LSTM scores](../outputs/EU_74_-48_69_20/tsmp_g2a_comparison/skill_cdfs_20261215/cell_scores.csv)

The **LSTM ensemble mean** is calculated after each member is standardized. Its temporal SD can fall below one as member anomalies cancel, so its alpha can differ from one and KGE can differ from Pearson correlation. With unit-SD observations, the alpha term then measures how much standardized variation survives ensemble averaging. It has limited relevance to whether the ensemble reproduces the observed amplitude in metres. Standardized anomalies are a valid basis for comparing the timing and sign of departures from the seasonal climatology. Pearson correlation directly addresses that question. KGE is redundant when both scored series have unit SD, and its amplitude interpretation is limited when the scored prediction is a mean of standardized members.

## 2. Why the means, standard deviations, and variance terms cancel

At one cell, let \(X_{i,y,m}\) be member \(i\)'s mean of the available daily absolute WTD predictions for calendar month \(m\) in year \(y\). With \(Y\) evaluation years, the member's calendar-month mean, population variance, and standardized anomaly are

$$
\mu_{i,m}=\frac{1}{Y}\sum_y X_{i,y,m},
\qquad s_{i,m}^2=\frac{1}{Y}\sum_y(X_{i,y,m}-\mu_{i,m})^2,
\qquad Z_{i,y,m}=\frac{X_{i,y,m}-\mu_{i,m}}{s_{i,m}}.
$$

For a calendar-month group with \(s_{i,m}>0\), the mean cancels because the average of \(X_{i,y,m}\) is \(\mu_{i,m}\). The variance scale cancels because the mean squared departure from \(\mu_{i,m}\) is \(s_{i,m}^2\):

$$
\frac1Y\sum_y Z_{i,y,m}=\frac{\mu_{i,m}-\mu_{i,m}}{s_{i,m}}=0,
\qquad
\frac1Y\sum_y Z_{i,y,m}^2
=\frac{s_{i,m}^2}{s_{i,m}^2}=1.
$$

These properties carry over when the paired sample includes complete year groups for the retained calendar months. For TSMP and observations, this gives \(\sigma_P=\sigma_O=1\), so \(\alpha=1\). With \(\beta=1\) and \(r\leq1\), the KGE expression becomes

$$
\mathrm{KGE}=1-\sqrt{(r-1)^2}=1-|r-1|=r.
$$

For an ensemble of \(M\) standardized members, write \(t\) for a scored month, \(P_t=M^{-1}\sum_i Z_{i,t}\) for the ensemble mean, and \(V_t=M^{-1}\sum_i(Z_{i,t}-P_t)^2\) for the population variance across members. Expanding the square gives

$$
\begin{aligned}
V_t
&=\frac1M\sum_i Z_{i,t}^2
-2P_t\underbrace{\frac1M\sum_i Z_{i,t}}_{P_t}+P_t^2\\
&=\frac1M\sum_i Z_{i,t}^2-P_t^2.
\end{aligned}
$$

Every member has temporal mean zero and variance one on the paired sample under the conditions above. The ensemble mean also has temporal mean zero. Averaging over the \(T\) paired months gives

$$
\overline V
=\frac1M\sum_i\underbrace{\frac1T\sum_t Z_{i,t}^2}_{1}
-\underbrace{\frac1T\sum_t P_t^2}_{\sigma_P^2}
=1-\sigma_P^2,
\qquad
\alpha=\frac{\sqrt{1-\overline V}}{\sigma_O}.
$$

With unit-SD observations, alpha therefore approaches one as ensemble variance approaches zero. The same constraint explains the tight alpha–ensemble variance curve across cells. Pairwise member correlation is also tied to alpha because the covariance of two unit-SD members equals their correlation. If \(\overline r_{\mathrm{members}}\) is the mean off-diagonal member correlation, then

$$
(\alpha\sigma_O)^2=\sigma_P^2=
\frac{1+(M-1)\overline r_{\mathrm{members}}}{M}.
$$

These identities account for the narrow scatter even when the ensemble members have different WTD amplitudes before standardization. [Monthly standardization](../LSTM_model/conus/conus_evaluation.py) · [Definition of ensemble spread and paired SDs](../LSTM_model/utils/observation_evaluation.py#L41)

## 3. Evaluating mean-only WTD anomalies in metres

The alternative evaluates \(A_{i,y,m}=X_{i,y,m}-\mu_{i,m}\). For each series, it subtracts its own 2020–2024 mean for the same calendar month. The five January values determine the January mean, and the same procedure applies to each of the other eleven months. The observed well series is centered in the same way, and the model series is the average of the 100 centered members. This removes the mean seasonal cycle while preserving the magnitude of the remaining fluctuations in metres. The ensemble variance still decomposes into between-member spread and variance of the ensemble mean. The total is now the cell-specific average member variance in \(\mathrm{m}^2\), which can vary across cells, and the observed SD also retains its physical value.

| Median across cells | Standardized anomalies | Mean-only anomalies |
| --- | ---: | ---: |
| Pearson correlation | 0.552 | 0.509 |
| KGE | 0.340 | −0.352 |
| NSE | 0.272 | −2.497 |
| Alpha | 0.604 | 2.113 |
| RMSE | 0.853 standardized units | 0.772 m |

The shift in median Pearson correlation is modest. KGE and NSE change substantially because they now respond to amplitude mismatch. Alpha exceeds one at 602 of 784 cells. Some very negative NSE values occur where observed variability is small. For example, at cell 217, observed and predicted temporal SDs are about 0.006 m and 0.737 m, giving alpha about 125. These scores are interpretable diagnostics of a large relative error. A negative NSE also indicates worse squared error than the observed-mean benchmark at that cell. The median RMSE of 0.772 m provides a physically interpretable error magnitude. Its acceptability depends on the application and the observed amplitude at each well. The two RMSE columns use different units, so their numerical difference cannot quantify improvement. [Standardized cell metrics](../outputs/CONUS/evaluation/run_2020_2024_nearest_well/cell_metrics.csv) · [Mean-only cell metrics](../temporary_projects/conus_mean_only_anomalies/results/cell_metrics.csv) · [Mean-only metric summary](../temporary_projects/conus_mean_only_anomalies/results/metric_summary.csv)

The mean-only rank histogram is much more balanced than the U-shaped standardized histogram. Most interior ranks are close to the uniform reference, with fewer observations than expected at both extremes. This is consistent with some excess ensemble spread in the pooled evaluation. The result can coexist with a median alpha above one because the rank histogram compares observations with the **member distribution at each month**, while alpha compares the **temporal variation of the ensemble mean** with that of the observations. [Standardized rank histogram](../outputs/CONUS/evaluation/run_2020_2024_nearest_well/rank_histogram.png) · [Mean-only rank histogram](../temporary_projects/conus_mean_only_anomalies/results/rank_histogram.png)

The qualitative comparison with the first chapter suggests that the ensemble statistics and several of their relationships with performance are broadly similar. In CONUS, RMSE increases with ensemble variance, interquartile range, and mean absolute deviation. The exponential fits on \(\log_{10}(\mathrm{RMSE})\) give \(R^2=0.366\), \(0.284\), and \(0.375\), respectively. The fit against pairwise member correlation is much weaker at \(R^2=0.025\). Alpha shows much more scatter. Its cross-cell correlation with ensemble variance changes from \(-0.986\) with standardization to \(+0.310\) with mean-only anomalies. The reported lower fit \(R^2\) relative to the first chapter, especially for RMSE, should be treated as a preliminary comparison until the chapter's reference figures are identified and both sets of fits use the same model form and response scale. The archived European ensemble-variance plot, for example, uses a power law and reports \(R^2=0.005\). It provides a separate reference and does not substantiate a general claim that CONUS \(R^2\) is lower. [CONUS scatter and RMSE fits](../temporary_projects/conus_mean_only_anomalies/results/statistics_vs_metrics.png) · [Archived European RMSE fit](../outputs/EU_74_-48_69_20/validation_ERA5/ensemble_400px/ensemble_mean/era5wtd_vs_localobs/statistics/fitted_RMSE_Ensemble%20variance.png)

Two changes can affect the comparison with the first chapter. First, the input dataset changes the distribution of predictors seen by the ensemble and can change its spread and errors. Second, evaluating anomalies in place of absolute WTD removes each series' seasonal climatology, including spatial differences in mean depth and seasonal cycles. That changes both member spread and model–observation differences. The input-distribution explanation may therefore account for part of the observed changes. The current comparison cannot quantify how much comes from each factor.

## 4. Conclusion and next steps

Present the standardization issue first. Show that TSMP KGE reduces to Pearson correlation and that ensemble alpha is tied to member spread when members are standardized before averaging. Include the derivation so the reader can distinguish a consequence of preprocessing from a result about groundwater variability.

Then discuss mean-only anomalies as the alternative for evaluating departures from the seasonal cycle in metres. Review the CONUS evidence together, including the modest shift in Pearson correlation, the larger shifts in KGE and NSE, the RMSE in metres, and the flatter pooled rank histogram. Use matched fit definitions to substantiate any comparison of \(R^2\) with the first chapter.

If the chapter adopts anomalies, proceed with **mean-only WTD anomalies throughout the anomaly evaluation**. Apply the same monthly aggregation, calendar-month centering, and paired sample to all series in each comparison. For TSMP versus observations, this requires original monthly observed WTD in metres or the climatological scales used to produce the supplied observed z-scores. For the input-dataset interpretation, use the same WTD representation with both datasets where possible, and compare absolute WTD with mean-only anomalies on a fixed dataset to assess the contribution of the anomaly transformation.
