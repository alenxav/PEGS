\name{pegs-package}
\alias{pegs-package}
\alias{Y}
\alias{X}
\alias{simu}
\docType{package}
\title{\packageTitle{pegs}}
\description{\packageDescription{pegs}}
\details{
The package provides two model-fitting functions:
\describe{
  \item{\code{\link{pegs}}}{Multivariate ridge regression with an unstructured,
    factor-analytic (XFA), or diagonal genetic covariance matrix, solved with the
    PEGS algorithm.}
  \item{\code{\link{megasem}}}{MegaSEM, which fits univariate PEGS models on latent
    spaces of univariate GEBVs. It scales to many response variables because no
    genetic covariance matrix is estimated.}
}
The vignette describes the method and gives worked examples:
\code{vignette("pegs", package = "pegs")}.
}
\author{Alencar Xavier}
\seealso{\code{\link{pegs}}, \code{\link{megasem}}}
\examples{

# Load simulated data
data(test);

# Fit multivariate ridge regression
fit = pegs(Y,X);

# Heritability
print(fit$h2);

# Genetic correlations
print(fit$GC);

# Accuracy
print(mean(diag(cor(fit$hat,simu$tbv))));

}