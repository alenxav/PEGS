\name{megasem}
\alias{megasem}
\title{MegaSEM: Multivariate Prediction Through Latent Spaces of Univariate GEBVs}
\usage{
megasem(Y, X, NumPCs = -1, maxit = 100, logtol = -4, covMinEv = 0.001)
}
\arguments{
\item{Y}{A numeric matrix (n x k) of dependent variables, where n is the number of
observations and k is the number of response variables. Missing values should be NA.}

\item{X}{A numeric matrix (n x p) of predictors (i.e., markers) for a single random
effect, or a named list of such matrices for multiple random effects.}

\item{NumPCs}{An integer giving the number of latent spaces (principal components of
the univariate GEBVs) used to model the response variables.
\itemize{
  \item \code{NumPCs = -1} (Default): uses \code{ceiling(sqrt(k))} latent spaces.
  \item \code{NumPCs = 0}: uses all k latent spaces (full-rank MegaSEM).
  \item \code{NumPCs > 0}: uses the specified number of latent spaces, with a
  minimum of 2 and a maximum of k.
}
Latent spaces whose singular value is not above \code{covMinEv} are dropped, so the
number actually used can be smaller.}

\item{maxit}{An integer specifying the maximum number of iterations of each
univariate \code{\link{pegs}} fit.}

\item{logtol}{A numeric value for the convergence tolerance on a log10 scale,
passed to each univariate \code{\link{pegs}} fit.}

\item{covMinEv}{The minimum singular value for a latent space to be kept. Latent
spaces with singular values at or below this threshold carry little or no
information (e.g. when response variables are collinear) and are removed before the
second stage, which avoids fitting near-degenerate predictors. An error is raised if
no latent space is above the threshold.}
}
\description{
This function implements the MegaSEM model for multi-trait and multi-environment
genomic prediction. Shared genetic signal among response variables is captured by
latent spaces obtained from univariate GEBVs, and every model is solved with the
univariate PEGS algorithm. It accepts the same \code{Y} and \code{X} inputs as
\code{\link{pegs}}, including missing values and multiple random effects.
}
\details{
MegaSEM (Xavier et al., 2025) is an intermediate parameterization between
structural equation models and MegaLMM. It captures genetic correlations among
response variables without estimating a k x k genetic covariance matrix, which makes
it suitable for a large number of traits or environments. The model is fitted in
two stages, each consisting of k univariate \code{\link{pegs}} models:

\enumerate{
  \item Each response variable is standardized (mean 0, standard deviation 1) and
  fitted with a univariate model on \code{X}, giving the matrix of univariate GEBVs
  \eqn{G_0 = X B_0}{G0 = X B0}. GEBVs are available for all individuals, so
  \eqn{G_0}{G0} has no missing values even when \code{Y} does.
  \item The principal components of \eqn{G_0}{G0} are obtained. With the singular
  value decomposition \eqn{G_0 = U_0 D_0 V_0'}{G0 = U0 D0 V0'}, the k x k matrix
  \eqn{G_0'G_0 = V_0 D_0^2 V_0'}{G0'G0 = V0 D0^2 V0'} is decomposed by
  \code{eigen()}, which gives \eqn{V_0}{V0} and \eqn{D_0}{D0} at a fraction of the
  cost of \code{svd()} when n is much larger than k. The leading principal
  components \eqn{F_0 = U_0 D_0 = G_0 V_0}{F0 = U0 D0 = G0 V0} with singular values
  above \code{covMinEv} are the latent spaces.
  \item Each response variable, on its original scale, is refitted with a univariate
  model on the latent spaces,
  \eqn{y_k = 1\mu_k + F_0\alpha_k + e_k}{y_k = 1 mu_k + F0 alpha_k + e_k}
  (equation 19 of Xavier et al., 2025).
  \item Marker effects are mapped back to the markers,
  \eqn{\hat{B} = B_0 V_0 \hat{A}}{B = B0 V0 A}, where
  \eqn{\hat{A} = [\hat{\alpha}_1, \dots, \hat{\alpha}_k]}{A = [alpha_1, ..., alpha_k]}.
}

Because each stage only runs univariate models, the runtime grows linearly with the
number of response variables. In comparison, \code{\link{pegs}} solves a k x k
system per marker.

With three or fewer response variables, MegaSEM offers no benefit, and the function
returns \code{pegs(Y, X)} instead; the output then has the format described in
\code{\link{pegs}}.
}
\value{
A list containing the following components:
\describe{
  \item{h2}{Vector of heritability estimates for each response variable, from the
    second stage, i.e. the proportion of phenotypic variance explained by the latent
    spaces.}
  \item{mu}{Vector of intercepts on the scale of the markers, so that
    \code{X \%*\% b + mu} (summed over random effects) reproduces \code{hat}.
    Predictions for new individuals are \code{Xnew \%*\% b} plus \code{mu}.}
  \item{hat}{Matrix of predicted values (n x k).}
  \item{b}{A matrix of marker effects (p x k) if a single \code{X} matrix is
    provided, or a named list of such matrices if a list is provided for \code{X}.}
  \item{GC}{Genetic correlation matrix (k x k). With a single \code{X} matrix it is
    the correlation among the univariate GEBVs of the first stage. With a list of
    matrices it is a named list with the correlation among the columns of each
    element of \code{b}.}
}
Unlike \code{\link{pegs}}, the output does not include \code{bend}, \code{numit},
or \code{cnv}, since no genetic covariance matrix is estimated or bent.
}
\references{
Xavier, A., Runcie, D. and Habier, D. (2025). Megavariate methods capture complex
genotype-by-environment interactions. \emph{Genetics}, 229(4), iyae179.
\doi{10.1093/genetics/iyae179}

Xavier, A. and Habier, D. (2022). A new approach fits multivariate genomic prediction
models efficiently. \emph{Genetics Selection Evolution}, 54, 45.
\doi{10.1186/s12711-022-00730-w}
}
\seealso{\code{\link{pegs}}}
\examples{
# Load simulated data with one random effect
data(test)

# Fit MegaSEM with the default number of latent spaces
set.seed(1)
fit <- megasem(Y, X)

# Heritability
print(fit$h2)

# Accuracy
print(mean(diag(cor(fit$hat, simu$tbv))))

\donttest{
# Full-rank MegaSEM, using all latent spaces
set.seed(1)
fit_full <- megasem(Y, X, NumPCs = 0)
print(mean(diag(cor(fit_full$hat, simu$tbv))))
}
}
