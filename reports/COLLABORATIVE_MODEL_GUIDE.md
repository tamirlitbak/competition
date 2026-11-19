# How the collaborative filtering models predict a star rating

**Research round of 18 November 2026 · Target film: *Miss Congeniality*.** Thirteen new models were evaluated on the same 10,000 users. Six of them and an earlier XGBoost model contributed to the submitted ensemble. The best individual model learned a CatBoost correction to a collaborative ridge regression (OOF RMSE **0.747433**). The seven-model ensemble reached **0.744871** on the held-out folds.

For a first reading, follow [the shared setup](#data-and-evaluation), [the two-level matrix factorization](#persistent-and-user-day-matrix-factorization), [the three neural models](#three-neural-models), and [one actual submission row](#one-actual-submission-row). The table below links each experiment to its explanation. All scores are overall out-of-fold (OOF) RMSE. The weight column describes the exported submission.

| Model and explanation | Experiment key | OOF RMSE | Submission weight |
| --- | --- | ---: | ---: |
| [How seven predictions became the submission](#how-seven-predictions-became-the-submission) | `cf_nested_portfolio` | 0.744871 | Final blend |
| [CatBoost correction of collaborative ridge](#movie-neighborhoods-and-boosted-trees) | `cf_cat_resid` | 0.747433 | 15.57% |
| [Persistent and user-day matrix factorization](#persistent-and-user-day-matrix-factorization) | `cf_session_mf` | 0.749617 | 17.82% |
| [Direct neighborhood CatBoost](#movie-neighborhoods-and-boosted-trees) | `cf_cat_direct` | 0.749721 | 23.79% |
| [Session covariance and chronology](#session-covariance-and-chronology) | `cf_covariance` | 0.750091 | 6.07% |
| [Partially pooled threshold logits](#partially-pooled-threshold-logits) | `cf_threshold` | 0.750200 | — |
| [Frozen auxiliary preferences](#frozen-auxiliary-preferences) | `cf_transfer` | 0.750229 | — |
| [Cross-fitted taste and timing views](#cross-fitted-taste-and-timing-views) | `cf_multiview` | 0.750490 | 12.75% |
| [User-kernel ridge](#user-kernel-ridge) | `cf_kernel` | 0.750585 | — |
| [Session-aware ridge](#session-aware-ridge) | `cf_session` | 0.750742 | — |
| [Personal normal-score regression](#personal-normal-score-regression) | `cf_ordinal` | 0.752934 | — |
| [Ordinal multi-movie attention](#ordinal-multi-movie-attention) | `cf_attention` | 0.753371 | 8.00% |
| [XGBoost carried forward from the preceding round](#xgboost-carried-forward-from-the-preceding-round) | `xgb_115_nested` | 0.753949 | 16.00% |
| [Static ridge](#static-ridge) | `cf_static` | 0.757440 | — |
| [Masked multi-movie regression](#masked-multi-movie-regression) | `cf_masked` | 0.763640 | — |

## Data and evaluation

One row is one user. Write $r_{ui}$ for the observed rating of auxiliary movie $i$ by user $u$, $m_{ui}$ for its observation indicator, $d_{ui}$ for its rating date, $t_u$ for the supplied rating date of the target film, and $y_u$ for the target rating. There are 99 auxiliary films. The first 14 are observed for every user. A raw rating of zero and a raw date of `0000` denote missing values. The packed input holds 99 ratings, 99 signed lags $\ell_{ui}=d_{ui}-t_u$, and $t_u$. Each estimator uses the sections it needs. Lag zero denotes a genuine same-day rating when the rating is observed. Positive lags are available to the competition predictor. Row numbers serve only to align files. [Input packing](../src/competition/collaborative.py#L13) · [Date and rating preparation](../src/competition/temporal_features.py)

Each outer fold fits on 9,000 users and evaluates on another 1,000. The shared split is shuffled 10-fold CV with seed 42. A new user contributes their own auxiliary ratings and dates at prediction time. Movie-level parameters, thresholds tuned across users, and supervised weights are learned within the relevant training set. The ordinal models also compute *personal* thresholds directly from each user's own auxiliary ratings. Training objectives differ across models. For evaluation, $C(s)=\min(5,\max(1,s))$ and

$$
\mathrm{RMSE}_{\mathrm{OOF}}=\sqrt{\frac{1}{10000}\sum_u \big[y_u-C(\hat y_u^{(-f(u))})\big]^2}.
$$

Here $-f(u)$ indicates a fit excluding the outer fold of user $u$. Under squared error the population target is the conditional mean of the star rating, which may be fractional. All reported predictions are continuous. These folds were used repeatedly during development. Differences on them describe the observed users and modeling procedure. [Validation code](../src/competition/validation.py) · [Paired-fold results](COLLABORATIVE_FILTERING_RESULTS.md)

## Movie factors and collaborative ridge models

### The shared low-rank representation

Suppose two users rated different subsets of films. To compare their tastes, `MovieFactors` puts each user in a common space learned from the 99 auxiliary films. Compute each movie's fitting-user mean $\mu_i$ from its observed entries. Initialize $A_{ui}=r_{ui}-\mu_i$ where observed and zero elsewhere. Repeat **12 times**: take the $k$ leading eigenvectors of $A^\top A$ as the columns of $V$, project to $AVV^\top$, and set **only missing entries** of $A$ to $0.85(AVV^\top)_{ui}$. The observed centered entries remain fixed. The code retains the basis computed during the twelfth pass. The eigenstep is a rank-$k$ least-squares projection of the current completed matrix. The damping and fixed iteration count define the completion procedure.

For any user, including one unseen in fitting, let $O_u$ be their observed movies and $V_{O_u}$ the corresponding rows of the learned basis. Solve a fresh ridge problem for their score $z_u$:

$$
z_u=(V_{O_u}^\top V_{O_u}+0.14I)^{-1}V_{O_u}^\top(r_{u,O_u}-\mu_{O_u}).
$$

The expected auxiliary rating is $g_{ui}=\mu_i+V_i^\top z_u$. The filled rating $x_{ui}$ equals the actual rating when observed and $g_{ui}$ otherwise. The observed surprise is $e_{ui}=m_{ui}(r_{ui}-g_{ui})$, implemented as zero for missing entries. The model assumes that a few shared patterns explain some co-variation between movies. A coordinate's sign is arbitrary. Projection and prediction depend on the jointly fitted directions. [`MovieFactors.fit` and `transform`](../src/competition/collaborative.py#L20)

### Static ridge

**`cf_static`.** Predict the target from five movie/taste blocks: $x$, the missing indicators, $(3-x)_+$, $(x-4)_+$, and ten taste scores. The two hinges allow low and very high ratings of a given movie to have different slopes. A user-style block adds the observed mean, population SD, fraction observed, and proportions at each of the five star levels. Each block is centered using fitting statistics, divided by its fitted scale with floor 0.18, and multiplied by its weight. In the above order the weights are 1, 0.48, 0.44, 0.35, 1, and 0.75. Thus shrinking a block limits its influence under the common ridge penalty.

For design row $h_u$, the assumption is additivity on this transformed scale. Fit

$$
\min_{b,\beta}\sum_u(y_u-b-h_u^\top\beta)^2+\alpha\|\beta\|_2^2 .
$$

Center the design and response, solve the penalized normal equations by Cholesky factorization, and recover the unpenalized intercept. Prediction is $b+h_u^\top\beta$. The two time-aware variants below use the same objective, optimizer and prediction rule with larger designs. All three selected $\alpha=2560$ in every outer fold, the top of the grid $\{10,40,160,640,2560\}$. Selection minimized mean clipped RMSE in three shuffled inner folds. The search establishes the best value among those tried. [Features and block scales](../src/competition/collaborative.py#L53) · [Ridge solver and tuning](../src/competition/collaborative.py#L181) · [Run settings](../configs/collaborative.json)

### Session-aware ridge

**`cf_session`.** The hypothesis is that a user's rating of another film carries a different signal if both ratings were entered together. To the static design add four per-film blocks: same-day indicator, same-day surprise, $e^{-|\ell|/32}(x-\mu)$ with zero weight for missing films, and signed lag direction. Their block weights are 0.45, 0.55, 0.60, and 0.25. Include the target date and user summaries computed with each of three kernels: same day, exponential decay over 32 days, and exponential decay over 240 days.

For each kernel with weights $w_i$ and total $S$, the added summaries are $\log(1+S)$, weighted surprise, weighted deviation from the user's mean, and the five weighted star counts. The latter seven are divided by $S+4$. An additional block projects weighted surprises into the ten taste coordinates, $(w\odot e)V/\sqrt{S+4}$, with block weight 0.65. The model learns a coefficient per transformed input. A same-day rating can therefore change prediction through its film identity, its surprise, and its contribution to the session summaries. [`design_blocks`](../src/competition/collaborative.py#L53)

### User-kernel ridge

**`cf_kernel`.** Add a nonlinear similarity between users to the session-aware design. Construct a vector from four standardized blocks: taste scores, filled ratings, missingness, and user style (including temporal style). Use scale floor 0.25, clip standardized values to $[-4,4]$, and multiply block $b$ of width $p_b$ by $\sqrt{a_b/p_b}$, where $a=(0.47,0.30,0.10,0.13)$. This controls how much each block contributes to squared Euclidean distance $D$.

Select 768 distinct fitting users as landmarks with seed 42. Define $K(D)=\tfrac12e^{-0.35D}+\tfrac12e^{-1.1D}$. With $LL^\top=K_{AA}+10^{-6}I$ for landmark set $A$, append the Nyström features $18K_{uA}L^{-\top}$. Apply the same supervised ridge fit and evaluate a new user's similarities against the saved landmarks. The extra assumption is smoothness of target rating across nearby user profiles. [`CollaborativeDesign`](../src/competition/collaborative.py#L112)

### Session covariance and chronology

**`cf_covariance`.** Two films rated together can provide overlapping evidence about taste. Start from the 768-landmark session design. Standardize observed ratings per movie (SD floor 0.2). Estimate a stable matrix $S$ by averaging cross-products of the same user's movie pairs rated on *different* days. Estimate a transient matrix $T$ by subtracting those averages from same-day cross-product averages and shrinking each difference by $n_{\mathrm{same}}/(n_{\mathrm{same}}+500)$. The fitting code sets the diagonals to 0.65 and 0.16 respectively before eigendecomposition, and floors eigenvalues at 0.06 and 0. These are modeling choices because pairwise comparisons cannot identify the variance split on the diagonal.

For a user's observed movies, construct a covariance matrix and solve for adjusted ratings $q$:

$$
H_{ij}=S_{ij}+T_{ij}\big(0.7\,\mathbf{1}_{d_i=d_j}+0.3e^{-|d_i-d_j|/45}\big)+0.24\,\mathbf{1}_{i=j},
\qquad Hq=r^{\mathrm{std}}.
$$

The code masks absent rows and columns before adding the diagonal. This gives a **precision-weighted** residual $H^{-1}r^{\mathrm{std}}$. Add $q$, its same-day and distance-weighted versions, within-movie empirical date percentile minus 0.5, log session size, interactions of percentile and session size with rating, log time since the user's first rating, signed log lag, and three user chronology summaries. The final ridge regression learns how to use these quantities to predict $y$. Three-fold inner CV compared $\alpha\in\{640,1600,4000,10000,25000,62500\}$ and selected 4000 in all ten outer folds and in the full-data submission fit. [Covariance estimation and solves](../src/competition/gaussian_cf.py#L12) · [Run settings](../configs/covariance_cf.json)

## Persistent and user-day matrix factorization

**`cf_session_mf`.** Consider a user who rates several films on the same date. Some of their ratings may reflect enduring taste, and some may move together only that day. Here each user has a persistent vector $p_u\in\mathbb{R}^{12}$ and a separate vector $s_{ud}\in\mathbb{R}^4$ for each observed rating day. Movie $i$ has corresponding loadings $a_i\in\mathbb{R}^{12}$ and $b_i\in\mathbb{R}^4$. A session is the pair (user, exact rating day), equivalently (user, signed lag). Two users who rated movies on the same calendar date have separate session vectors.

**What is fitted.** Fix each $\mu_i$ to its observed fitting-user mean. On observed auxiliary ratings $\Omega$, the conditional solves correspond to

$$
\begin{aligned}
\min_{p,s,a,b}\quad
&\sum_{(u,i)\in\Omega}
  (r_{ui}-\mu_i-p_u^\top a_i-s_{u,d_{ui}}^\top b_i)^2 \\
&+1.8\sum_u\|p_u\|_2^2+4.5\sum_{u,d}\|s_{ud}\|_2^2
 +24\sum_i(\|a_i\|_2^2+\|b_i\|_2^2).
\end{aligned}
$$

The heavier penalty on a session score pulls it towards zero when few movies were rated that day. The target film has **no loading in this factorization**. Target labels enter when the supervised heads are fitted below.

**How the alternating updates work.**

1. Compute the 12-column `MovieFactors` basis $V$ using auxiliary ratings alone. Initialize $a=\sqrt{12}\,V$. Initialize the four columns of $b$ as a constant 0.45 and twice the last three basis columns.
2. Hold movie loadings fixed. Initialize the user and session scores to zero and do **four alternating sweeps**. For each user, fit a 12-dimensional ridge with penalty 1.8 to observed centered ratings after subtracting the current session contribution. For each user-day, fit a 4-dimensional ridge with penalty 4.5 to the residual after subtracting the updated persistent contribution. For example, with design $B_d$ made of the local movie loadings observed that day and residual vector $v_d$, the update is $s_{ud}=(B_d^\top B_d+4.5I)^{-1}B_d^\top v_d$.
3. For each movie, stack the corresponding $[p_u,s_{ud}]$ into a design $Z_i$ and solve a joint 16-coefficient ridge with Gram matrix $Z_i^\top Z_i+24I$. Split the solution into updated $a_i$ and $b_i$. Repeat steps 2–3 **ten times**. Each call to score users starts its four sweeps from zero. This is a finite alternating least-squares schedule for a jointly nonconvex criterion.
4. With final loadings fixed, recompute the user and session scores. The same four sweeps infer a new user's factors from that user's available auxiliary ratings. No fitted user ID is required. [`observations`, `factor_scores` and `learn_movies`](../src/competition/session_mf.py#L12)

**From auxiliary reconstruction to the target.** Form three local profiles using same-day, 45-day decay and 240-day decay kernels. If $c_{ud}$ is the number of auxiliary films that user rated on day $d$, each profile is $\sum_d w_dc_{ud}s_{ud}/(2+\sum_d w_dc_{ud})$. Include $\log(1+\sum_d w_dc_{ud})$ for each. With no other movies on the target day, the same-day profile is zero and the two decay profiles can still contribute.

Both supervised heads receive persistent scores, local profiles and supports, four personal rating cuts (defined below), observed indicators, and a 99-column rating block with missing entries filled by $\mu_i+p_u^\top a_i$. The **ridge head** also receives 45-day-weighted deviations from this persistent estimate, the 45-day weights, same-day flags, and the same-day profile mapped back into 99-movie space through $b$. Its 625-column design is standardized with SD floor 0.2. Fit squared-error ridge with $\alpha=0.50n$. The **CatBoost head** adds the target date to its shared inputs (230 columns in total) and fits $y$ directly with 950 trees, depth 5, learning rate 0.038 and leaf L2 of 12. Average the two raw head predictions with weights 0.5 and 0.5, then clip for evaluation. The model's 0.749617 OOF RMSE belongs to this whole procedure. [Feature construction, heads and prediction](../src/competition/session_mf.py#L88) · [Run settings](../configs/session_mf.json)

## Movie neighborhoods and boosted trees

**`cf_cat_direct` and `cf_cat_resid`.** A user can have few ratings for individual movies but several ratings for a group of related movies. These two models learn the groups in two ways. First, fit rank-10 movie factors and normalize each movie's loading vector by its norm (floor 0.01). K-means minimizes within-cluster squared distances with eight clusters, ten initializations and seed 42. Second, rank the films using the fitting users' target ratings. Let $v_{ui}$ be the auxiliary rating minus the user's average, then centered across observed users of movie $i$. The score is

$$
h_i=\frac{\sum_{u\in O_i}v_{ui}(y_u-\bar y)}
{\max\!\left(1,\sqrt{\sum_{u\in O_i}v_{ui}^2}\sqrt{|O_i|}\right)} .
$$

The denominator scales by both movie variation and support. Choose the highest 5, 15 and 30 movies and the lowest 12. These four sets may overlap. The score is a supervised ranking statistic. Its denominator does not include the target SD on each movie's observed users.

For every cluster and every ranked set, compute six features: fraction rated, mean rating (zero for an empty set), average factor surprise shrunk by adding 2 to the count, same-day fraction with denominator $n+1$, and two 32-day decay-weighted averages with denominator $\sum w+2$ (surprise and rating minus 3.5). Other inputs include filled movie ratings, observation masks, ten factor scores, user and date summaries, and rating frequencies and surprises globally, on the target day and with 40-day decay weights. Training rows receive target-dependent neighborhood features by four-fold cross-fitting. Unsupervised factors and clusters for the fixed blocks are learned on all users of the *current fitting set*. At inference, neighborhood rankings use the whole fitting set. [Neighborhood ranking and features](../src/competition/neighborhood_boost.py#L12)

| Model | Response and optimization | Prediction for a new user |
| --- | --- | --- |
| `cf_cat_direct` | Fit numeric CatBoost regression to $y$ using 1,000 trees, depth 5, learning rate 0.035 and leaf L2 of 12. The base-score input is identically zero. | Evaluate the fitted tree ensemble on that user's movie and neighborhood summaries. |
| `cf_cat_resid` | Within four fitting-side folds train a temporal collaborative ridge (rank 10, 384 landmarks, $\alpha=0.50n_{\mathrm{fit}}$). Obtain a withheld base score $g_u$. Fit 440 CatBoost trees, with the same depth, rate and leaf penalty, to $y_u-g_u$. The base score is also an input feature. | Refit ridge on all fitting users. Evaluate the trees on the new features and the full-fit base prediction, then add that prediction back. |

CatBoost here and in the other sections uses its numeric regression default (RMSE), adding trees sequentially under squared-error regression with regularized leaf values. The code fixes the iteration counts for these heads; seed 42 is passed to the estimator. The direct model assumes nonlinearities in the summaries can explain $y$. The residual version assumes some errors of a strong additive base are themselves predictable. Cross-fitting gives the trees examples of errors the base makes on unseen users. The base predictions used to form residuals are raw. Clipping occurs on the model output. [`NeighborhoodBoost.fit` and `predict`](../src/competition/neighborhood_boost.py#L88) · [Both run configurations](../configs/neighbor_boost.json)

## Two ways to model an ordinal response

### Personal normal-score regression

**`cf_ordinal`.** A 4-star rating carries different information for someone who almost always gives 5 than for someone who usually gives 2. Estimate each user's rating scale from their 99 auxiliary films. For an observed movie use weight $1+e^{-|\ell|/45}$. If $n_{uk}$ is the weighted count for star $k$, set

$$
p_{uk}=\frac{n_{uk}+1.5}{\sum_j n_{uj}+7.5},\qquad
c_{uk}=\Phi^{-1}\!\left(\sum_{j\le k}p_{uj}\right),\quad k=1,\ldots,4 .
$$

$\Phi$ and $\phi$ are the standard normal CDF and density. Extend the cuts with $c_{u0}=-\infty$ and $c_{u5}=+\infty$. Assign each star category its conditional normal mean $a_{uk}=[\phi(c_{u,k-1})-\phi(c_{uk})]/p_{uk}$. The four cuts $c$ are also used as features by several other models.

Extend the 384-landmark temporal design with the 99 personal normal scores (zero for missing) and twice the four cuts. Fit squared-error ridge to the transformed target $a_{u,y_u}$ with $\alpha=np$. Given predicted latent value $\eta$, assume a normal spread $\sigma$ around it. The expected-star prediction is

$$
\hat y_u=1+\sum_{k=1}^4 \Phi\!\left((\eta-c_{uk})/\sigma\right).
$$

The fitting criterion is least squares on transformed labels; selection is on the original star scale. Three inner folds search $p\in\{0.12,0.35,0.9,2.4\}$ and $\sigma\in\{0.55,0.68,0.81,0.94,1.07\}$. Every outer fold chose $p=0.35$; five chose $\sigma=0.81$ and five chose 0.94. [Normal-score construction and tuning](../src/competition/ordinal_cf.py#L13) · [Configuration](../configs/ordinal_cf.json)

### Partially pooled threshold logits

**`cf_threshold`.** Use the same temporal design (384 landmarks) and append the four personal cuts. Fit four binary outcomes $g_{uk}=\mathbf{1}_{y_u>k}$. For thresholds $k=1,\ldots,4$, a shared coefficient vector $\beta$ captures effects common to all thresholds, and $\delta_k$ permits departures:

$$
\eta_{uk}=0.65\,\mathrm{logit}\!\big(1-\Phi(c_{uk})\big)+b_k+h_u^\top(\beta+\delta_k).
$$

Minimize $\sum_{u,k}[\log(1+e^{\eta_{uk}})-g_{uk}\eta_{uk}]/n+(0.085\|\beta\|^2+0.9\sum_k\|\delta_k\|^2)/2$. The stronger shrinkage on $\delta_k$ pools information across thresholds. The optimizer is L-BFGS-B with an analytic gradient and at most 160 iterations. Intercepts are unpenalized. The continuous prediction is $1+\sum_{k=1}^4\mathrm{sigmoid}(\eta_{uk})$. The code allows the threshold curves to cross. The sum stays in range, although individual exceedance estimates can violate ordinal ordering. [Threshold objective and prediction](../src/competition/threshold_cf.py#L12) · [Fixed penalties](../configs/threshold_cf.json)

## Cross-fitted taste and timing views

**`cf_multiview`.** This model asks whether high ratings, low ratings and patterns of movie selection convey different information. It learns five designs from a user's 99 ratings and dates. Factor residuals and personal ordinal scores refer to the definitions above.

| View | Main columns | Ridge penalty divided by fitting sample size |
| --- | --- | ---: |
| Taste | Filled ratings, low-rating hinges, personal ordinal scores, observation mask and ten factor scores | 0.55 |
| Selection and chronology | Observation mask, log days since first rating, log count of films rated that day, per-movie date percentile, signed log lag, same-day flag, 45-day weight, user behavior | 0.70 |
| Local evidence | Same-day and 45-day-weighted surprises, weighted ordinal scores, same-day flags, 45-day weights and local summaries | 0.85 |
| Rating extremes | Ordinal scores, high-rating hinges, session size and date percentile interacted with rating surprise, personal cuts | 0.70 |
| Combined | The above four standardized blocks concatenated with multipliers 1, 0.55, 0.65 and 0.45 | 0.48 |

The first four views are standardized on fitting users, with SD floor 0.2 and standardized values clipped to $[-8,8]$. Local summaries use same-day, 45-day and 240-day kernels. They include support, weighted surprise, weighted ordinal ratings and projections into factor space. User behavior includes observed count, target date, days from first rating to target, date span, rating SD and personal cuts.

Each view is a four-response ridge regression for $(y,\mathbf{1}_{y\le2},\mathbf{1}_{y\ge4},\mathbf{1}_{y=5})$. The solver uses the same penalized Gram matrix for all four least-squares right-hand sides. This yields 20 scores. Scores from the binary responses are useful summaries and can fall outside $[0,1]$. Four-fold cross-fitting produces all 20 scores for the correction model's training rows. Let $g_u$ be the combined view's prediction of $y$ (zero-based output column 16). Fit CatBoost to $y_u-g_u$ from the 20 scores and target-free context: taste factors, user behavior, user mean and local summaries. The trees use 500 iterations, depth 4, learning rate 0.032 and leaf L2 of 14. At prediction, compute all five views from the full fitting sample and return $g_u$ plus the tree correction. Cross-fitting the prediction columns also makes their meaning stable across folds where latent axes can change sign. [`RatingViews` and `MultiviewCF`](../src/competition/multiview_cf.py#L13) · [Run settings](../configs/multiview_cf.json)

## Three neural models

In these networks the query identifies *which movie to predict*. The 99 auxiliary films use zero-based indices 0–98. Index 99 denotes the competition target and appears only on the query/output side. On a training batch the code samples observed auxiliary movies without replacement within each user and hides **all** sampled ratings from the input together. For prediction of the target, all available auxiliary ratings become visible. This training design assumes that learning how a user rates other films can help with *Miss Congeniality*. The three experiments test different ways of transferring that information. [Input tensors and masking](../src/competition/masked_cf.py#L100)

### Masked multi-movie regression

**`cf_masked`.** For visible indicators $v_i$, fitting-set movie means $\mu_i$, observation frequencies $f_i$ and deviations $a_i=v_i(r_i-\mu_i)$, define the user's shrunk bias $b=\sum_i a_i/(4+\sum_i v_i)$. The encoder receives four 99-vectors: $v_i(a_i-b)$, $v_i-f_i$, $v_i(3-r_i)_+$ and $v_i(r_i-4)_+$. Withheld ratings contribute no star value to these channels. A missing rating's indicator still carries information.

| Branch | Implemented layers and role |
| --- | --- |
| User encoder | 396 → linear 112 → LayerNorm → SiLU → dropout 0.23 → linear 48 → tanh. The 48 coordinates encode a user's available rating history. |
| Global movie predictions | Linear 48 → 100. Add a bias-free 198 → 100 linear skip connection from the first two input blocks, the 100 movie means (the target uses its fitting-set mean), and the user's $b$. |
| Query-specific session correction | A learned $100\times99$ log-affinity matrix, initially zero, weights visible films by $\exp(\mathrm{clip}(a_{qi},-3,3))$. Summarize evidence both on the query day and with 45-day exponential decay. A 15 → 32 → SiLU → 1 network adds a scalar correction to the selected global prediction. |

Each time window contributes four quantities: weighted centered deviation, low-rating share ($\le2$), five-star share (all divided by weight sum plus 3), and $\log(1+\mathrm{weight\ sum})/3$. The eight quantities plus user bias, global query prediction minus 3.5, visible fraction, and a four-dimensional query embedding make the 15 inputs.

Fit one target query and ten hidden auxiliary queries per user. The batch loss is $\mathrm{MSE}_{\mathrm{target}}+3\,\mathrm{mean\ MSE}_{\mathrm{aux}}$, where the auxiliary term averages over users and hidden films. Train in shuffled batches of 192 with AdamW (learning rate 0.0018, weight decay 0.045), gradient norm cap 2 and seed 42. On one internal 80/20 user split compare epochs 6, 10, 16, 24, 36 and 52 by clipped target RMSE. Restart and fit all outer-training users for the selected duration. All ten outer folds chose 6 epochs. Inference switches dropout off and returns the global-plus-local scalar at index 99. Its auxiliary loss gives it many training labels, but this model had the highest target OOF RMSE in the round. [Network, losses and epoch selection](../src/competition/masked_cf.py#L23) · [Configuration](../configs/masked_cf.json)

### Frozen auxiliary preferences

**`cf_transfer`.** This variant uses the same 396 → 112 → 48 masked network, skip connection, and session head, but its pretraining loss is **only** the mean squared reconstruction error on 14 hidden auxiliary films per user. The target-movie placeholder mean is the average of the auxiliary movie means. The target ratings never enter this pretraining stage. Train for 36 epochs with AdamW, learning rate 0.0018, weight decay 0.05, batches of 192 and gradient norm cap 2. Multiply the learning rate by 0.35 after the first 24 epochs. Freeze the network for the downstream regression.

For each user, split the 99 films into five interleaved groups (column index modulo 5). Hide one complete group at a time. For each movie $i$ in the hidden group, predict twice from the remaining visible films: once as if rating it on the target date ($q_i^*$) and once at its supplied auxiliary date ($q_i^{\mathrm{own}}$). The tensor conversion uses lag zero for a missing date. Its two query dates therefore coincide for an unobserved movie. Concatenate the 99 values $q_i^*$ and the 99 differences $q_i^*-q_i^{\mathrm{own}}$. These 198 features describe the user's inferred preferences and how those preferences change with query date. Standardize them with scale floor 0.15 and append them to the 384-landmark temporal design. Fit the target by ridge with $\alpha=0.52n$ and use the resulting linear score for prediction. Only this last stage sees $y$. [Pretraining, inference groups and supervised head](../src/competition/transfer_cf.py#L13) · [Configuration](../configs/transfer_cf.json)

### Ordinal multi-movie attention

**`cf_attention`.** A useful comparison film may depend on which film the user is rating and on when they rated it. The network estimates five class probabilities and uses their mean rating as the numeric prediction.

| Stage | Computation |
| --- | --- |
| User and movie representations | The same four 99-vector input definitions as the masked regressor. A separate encoder maps 396 → 96 → LayerNorm → SiLU → dropout 0.30 → 40 → tanh. Concatenate a learned 24-dimensional query-movie embedding. |
| Attention over visible movies | Start with a fitting-set $100\times99$ affinity table. Subtract the user's observed auxiliary mean from each observed rating, including the target label when constructing the target's row. Center each movie on observed users and use normalized dot products of the zero-filled residual columns. Add a trainable affinity correction clipped to $[-2,2]$ to seven times the empirical affinity. |
| Four context summaries | For affinity score $a$, let $P=e^{\mathrm{clip}(a,-5,5)}$, $N=e^{\mathrm{clip}(-a,-5,5)}$, and $T=0.7\,\mathbf{1}_{\mathrm{same\ day}}+0.3e^{-\lvert\Delta d\rvert/45}$. Summarize with $P,N,T,TP$ on visible films. Each summary contains five weighted quantities divided by $3+\sum w$, and $\log(1+\sum w)/4$. The five markers are movie-centered rating, rating minus 3.5, and indicators of $\le2$, 4 and 5 stars. |
| Star distribution | The 40 user coordinates, 24 query coordinates and $4\times6$ summaries make **88** inputs. Decoder: linear 88 → 72 → LayerNorm → SiLU → dropout 0.12 → linear 5. Add five trainable movie-specific logits initialized from log star frequencies with one pseudo-count per category. Apply softmax and calculate $\sum_{k=1}^5 k\,p_k$. |

For true star $y$, the per-query loss is $(\sum k p_k-y)^2-0.65\log p_y$. The first term targets competition error. The second rewards probability assigned to the actual class. For each user query the target and 12 hidden auxiliary movies. Optimize $(L_{\mathrm{target}}+22\bar L_{\mathrm{aux}})/23$ using AdamW (learning rate 0.0017, weight decay 0.04), batch size 192 and gradient norm cap 2. Update an exponential moving average of parameters after each optimizer step, decay 0.975. Validation and inference use the averaged network.

The inner 80/20 split compared epochs 6, 12, 22, 36 and 54. The ten outer fits selected 22 twice, 36 twice and 54 six times. The full-data submission fit selected 54. The target output is a probability-weighted expected star value, naturally in $[1,5]$. The architecture learns query-specific pooling of movie evidence with the four explicit weight rules above. [Affinity, network and training loop](../src/competition/attentive_cf.py) · [Run settings](../configs/attentive_cf.json)

## XGBoost carried forward from the preceding round

**`xgb_115_nested`.** This was an existing ensemble member. Its design has 99 raw movie ratings with native missing-value routing, ten user summaries and six local rating summaries. The ten are mean, median, sample SD, quartiles (25% and 75%), mean and sample SD of the first 14 movies, and proportions rated at most 2, at least 4, and exactly 5. The six are the same-day mean, mean within ±30 days, that window mean minus the user's overall mean, a distance-weighted mean with 90-day half-life, its effective count $(\sum w)^2/\sum w^2$, and mean after minus mean before the target date (at least three ratings on each side). Unavailable summaries remain missing. [User features](../src/competition/user_features.py) · [Local time features](../src/competition/temporal_features.py)

XGBoost predicts an intercept plus an additive sequence of regression trees. Its working assumption is that splits on movie ratings and user summaries capture nonlinear patterns and interactions shared across users. The historical fit used `reg:squarederror`, CPU histogram split search, shrinkage by the learning rate, minimum child weight, row and column subsampling, and penalties on leaves: $\gamma$ per leaf, L1 and L2 penalties on leaf scores. Boosting builds each tree from the gradients and Hessians of the current squared-error objective. Missing values can follow a learned default branch at each split.

The original nested Optuna search chose tree and regularization settings on three internal folds with early stopping on clipped RMSE. The median of the three best tree counts was used to refit the outer model. In the submitted version the ten saved fold-specific recipes each refit on **all 10,000 users**. Their tree counts, in original fold order, were 556, 513, 702, 427, 368, 632, 981, 282, 340 and 548. Average the ten clipped test predictions to form the single XGBoost component. The historical outer OOF score used one selected recipe per fold. The older comparison blend (0.752460) was 75% of this XGBoost model's OOF predictions plus 25% of the earlier 99-film ridge model's OOF predictions. Its role in the research report is the previous best benchmark. [Previous tuning and selected recipes](XGB_115_RESULTS.md) · [Deployment implementation](../src/competition/research_ensemble.py#L353)

## How seven predictions became the submission

**`cf_nested_portfolio`.** Model averaging can reduce squared error when models make different errors on the same users. The calibration criterion uses these joint errors. Consequently a model with weaker individual RMSE can receive weight alongside stronger models.

Let $P$ be the matrix of **clipped** calibration predictions from five models: direct neighborhood CatBoost, residual neighborhood CatBoost, covariance ridge, multiview, and session MF. Set $E_{uj}=P_{uj}-y_u$ and $G=E^\top E/n$. Fit the five weights with SciPy's SLSQP and an analytic gradient:

$$
\min_{\substack{w_j\ge0\\\sum_jw_j=1}}
w^\top Gw+0.002\sum_{j=1}^5(w_j-1/5)^2 .
$$

Because weights sum to one, the first term is exactly the mean squared error of the five-member blend. The penalty shrinks weights toward equal shares. **The optimization is performed on these five predictions alone.** The code then scales their blend to 76% and adds two fixed anchors. With $\hat y_{\mathrm{XGB}}$ and $\hat y_{\mathrm{att}}$ denoting the clipped anchor predictions,

$$
\hat y=C\!\left(0.76Pw+0.16\hat y_{\mathrm{XGB}}+0.08\hat y_{\mathrm{att}}\right).
$$

These two fixed weights are research choices. A weight in the opening table is the model's *effective* share after the 0.76 multiplication, or its fixed anchor share. Its value tells us how heavily that prediction enters the final average. [Weight objective and mixing rule](../src/competition/research_ensemble.py#L77) · [Ensemble configuration](../configs/research_ensemble.json)

| Stage | Users supplying predictions for estimating weights | Users on whom the weighted model is evaluated |
| --- | --- | --- |
| Each outer fold | Split the 9,000 outer-training users with seed 711 into 6,750 for fitting the five members and 2,250 for predicting and calibrating the five weights. Any member tuning stays inside its fitting subset. | Apply these weights to the saved, aligned parent predictions for the other 1,000 users. Each parent for these users was trained on the 9,000 outer-training users. |
| Final submission | Use all 10,000 training users' **parent OOF predictions** and labels to estimate one set of weights. Refit the contributing models on all labeled users. | Apply the full fits and the frozen weights to the 2,931 test rows in original order. The predictions remain fractional. |

The nested ensemble improved over the prior benchmark in all ten paired outer folds. Its OOF RMSE refers to the outer-fold procedure, while the actual submission uses the full-data procedure in the second row. Hidden-test performance can only be measured by the course. [Outer-fold construction](../src/competition/research_ensemble.py#L110) · [Full-data export](../src/competition/research_ensemble.py#L266)

### One actual submission row

The first test user had **76** observed auxiliary ratings and **zero** auxiliary movies rated on the target day. For the session factor model, this means the same-day factor profile is zero. Persistent taste, the decay-weighted profiles and the other inputs still yield a prediction. Here is how that user's final score was computed. Component predictions and effective weights are displayed rounded; contributions use their saved precision.

| Component | Prediction | Effective weight | Contribution in stars |
| --- | ---: | ---: | ---: |
| `cf_attention` | 4.010049 | 0.080000 | 0.320804 |
| `cf_cat_direct` | 4.169802 | 0.237852 | 0.991796 |
| `cf_cat_resid` | 4.020287 | 0.155712 | 0.626006 |
| `cf_covariance` | 3.985767 | 0.060743 | 0.242106 |
| `cf_multiview` | 4.099120 | 0.127536 | 0.522787 |
| `cf_session_mf` | 3.828042 | 0.178157 | 0.681992 |
| `xgb_115_nested` | 4.021907 | 0.160000 | 0.643505 |

The weighted sum gives **4.0289969817** stars, the first value in the submitted file. This example uses only observed predictors and saved predictions. It does not require knowing the user's true target rating. [Saved component predictions](../outputs/submissions/20261118T181827393430Z_cf_nested_portfolio_77ba63a4/components.csv) · [Saved weights and full-data settings](../outputs/submissions/20261118T181827393430Z_cf_nested_portfolio_77ba63a4/manifest.json)

## Reading the evidence

- **Timing made a measurable difference in a matched design.** Static and session-aware ridge shared the factor construction, target, inner grid and outer folds. Introducing the time-aware feature blocks moved OOF RMSE from 0.757440 to 0.750742. This measures the effect of the complete block in this comparison; it cannot identify a single responsible feature.
- **Predicting a correction worked well.** The neighborhood residual model reached 0.747433 versus 0.749721 for direct neighborhood CatBoost. The methods also use different tree counts and input bases. Their comparison evaluates the two complete procedures.
- **A representation and its supervised head are evaluated together.** Session MF reached 0.749617 with both target heads. There is no separate score here for the isolated factor dot product on the target film. Likewise, the transfer network's 0.750229 is the score of its frozen features plus ridge. None of the ensemble weights establishes the gain from removing one model; that would require a matched ablation.
- **What can be audited.** Each run has a local `source_snapshot.zip`, `config.json`, `fold_metrics.csv`, `metrics.json` and aligned `oof_predictions.csv`. The table and worked example use these saved numbers and the submission manifest. Later code added an optional covariance block to the original collaborative design and an optional query-date override to the masked network. The early runs used the original paths; the covariance and transfer experiments used the extensions. [Experiment index](../outputs/experiments/experiment_log.csv) · [Results report](COLLABORATIVE_FILTERING_RESULTS.md)
