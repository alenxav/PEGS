
megasem = function(Y, X, NumPCs = -1, maxit = 100, logtol = -4, covMinEv = 0.001){
  
  # Require at least 4 traits to run MegaSEM
  if(!is.matrix(Y)) Y <- as.matrix(Y)
  if(ncol(Y)<=3) return( pegs(Y, X, maxit=maxit, logtol=logtol) )
  
  # Minimum of 2 PCs 
  if(NumPCs>0&NumPCs<2) NumPCs = 2
  
  # Store response in original scale, work with normalized scale
  Y0 = Y
  sds = apply(Y0,2,sd,na.rm=T)
  Y = apply(Y,2,scale)
  dimnames(Y) = dimnames(Y0)
  
  # Fit univariate model, one response variable at a time
  fit_UV = list()
  for(i in 1:ncol(Y))  fit_UV[[i]] = pegs(Y[,i], X = X, maxit = maxit, logtol = logtol)
  
  # Collect fitted values
  hat = sapply( fit_UV, function(x) x$hat )
  dimnames(hat) = dimnames(Y)

  # Extract PC of fitted values
  npc = NumPCs
  if(npc==0) npc = ncol(Y)
  if(npc<0) npc = ceiling(sqrt(ncol(Y)))
  npc = min(npc, ncol(Y))

  # Leading singular vectors/values of hat from the k x k eigenproblem of
  # crossprod(hat) = V D^2 V'. Much faster than svd(hat) when n >> k.
  EVD = eigen(crossprod(hat), symmetric = TRUE)
  SVD = list(d = sqrt(pmax(EVD$values[1:npc], 0)),
             v = EVD$vectors[, 1:npc, drop = FALSE])

  # Drop latent spaces with (near) zero singular values
  keep = SVD$d > covMinEv
  if(!any(keep)) stop("No latent space has a singular value above covMinEv.")
  SVD$d = SVD$d[keep]
  SVD$v = SVD$v[, keep, drop = FALSE]

  # Principal components: PCs = U D = hat V
  PCs = hat %*% SVD$v

  # Refit model, one response variable at a time with latent spaces
  fit_MV = list()
  for(i in 1:ncol(Y))  fit_MV[[i]] = pegs(Y0[,i], X = PCs, maxit = maxit, logtol = logtol)
  
  # Create list to store outputs
  outputs = list()

  # Store heritabilities (h2), intercepts (mu) and fitted values (hat)
  outputs$h2 = sapply(fit_MV, function(x) x$h2 )
  names(outputs$h2) = colnames(Y)
  # Intercepts on the marker scale: the latent spaces (hat %*% V) include the
  # first-stage intercepts mu0, so their contribution is moved into mu. Then
  # X %*% b + mu reproduces hat.
  mu0 = sapply( fit_UV, function(x) x$mu )
  mu1 = sapply( fit_MV, function(x) x$mu )
  b1 = sapply( fit_MV, function(x) x$b )
  if(!is.matrix(b1)) b1 = matrix(b1, nrow = 1)
  outputs$mu = mu1 + as.vector(crossprod(SVD$v %*% b1, mu0))
  names(outputs$mu) = colnames(Y)
  outputs$hat = sapply( fit_MV, function(x) x$hat )
  dimnames(outputs$hat) = dimnames(Y0)
  
  # Add coefficients and covariances (need to be convert outputs back to original scale)
  if(!is.list(X)){   
    
    # Single random effect
    b0 = sapply( fit_UV, function(x) x$b )
    b_final = b0 %*% SVD$v %*% b1
    colnames(b_final) = colnames(Y)
    rownames(b_final) = colnames(X)
    outputs$b = b_final
    outputs$GC = cor(hat)

  }else{

    # Multiple random effects

    b0 = list()
    for(i in 1:length(X)) b0[[i]] = sapply( fit_UV, function(x) x$b[[i]] )
    b_final = lapply( b0, function(b0i) b0i %*% SVD$v %*% b1 )
    
    names(b_final) = names(X)
    for(i in 1:length(X)){
      colnames(b_final[[i]]) = colnames(Y)
      rownames(b_final[[i]]) = colnames(X[[i]])
    }
    outputs$b = b_final
    outputs$GC = lapply(b_final,cor)
    
  }
  
  # Return output
  return(outputs)
  
}


