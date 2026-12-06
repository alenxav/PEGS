
megasem = function(Y, X, NumPCs = -1, maxit = 100, logtol = -4, covMinEv = 0.001){
  # NumPCs = -1; maxit = 100; logtol = -4; covMinEv = 0.001
  
  # Require at least 4 traits to run MegaSEM
  if(!is.matrix(Y)) Y <- as.matrix(Y)
  if(ncol(Y)<=3) return( pegs(Y, X, maxit=100, logtol=-4) )
  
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
  SVD = svd(hat,npc,npc)
  SVD$d = SVD$d[1:npc]
    
  npc = sum(SVD$d>covMinEv)
  SVD$u = SVD$u[,1:npc]
  SVD$v = SVD$v[,1:npc]
  SVD$d = SVD$d[1:npc]
  PCs = SVD$u %*% diag(SVD$d)

  # Refit model, one response variable at a time with latent spaces
  fit_MV = list()
  for(i in 1:ncol(Y))  fit_MV[[i]] = pegs(Y0[,i], X = PCs, maxit = maxit, logtol = logtol)
  
  # Create list to store outputs
  outputs = list()

  # Store heritabilities (h2), intercepts (mu) and fitted values (hat)
  outputs$h2 = sapply(fit_MV, function(x) x$h2 )
  names(outputs$h2) = colnames(Y)
  outputs$mu = sapply(fit_MV, function(x) x$mu ) 
  names(outputs$mu) = colnames(Y)
  outputs$hat = sapply( fit_MV, function(x) x$hat )
  dimnames(outputs$hat) = dimnames(Y0)
  
  # Add coefficients and covariances (need to be convert outputs back to original scale)
  if(!is.list(X)){   
    
    # Single random effect
    b0 = sapply( fit_UV, function(x) x$b )
    b1 = sapply( fit_MV, function(x) x$b )    
    b_final = b0 %*% SVD$v %*% b1
    colnames(b_final) = colnames(Y)
    rownames(b_final) = colnames(X)
    outputs$b = b_final
    outputs$GC = cor(hat)

  }else{

    # Multiple random effects

    b0 = list()
    for(i in 1:length(X)) b0[[i]] = sapply( fit_UV, function(x) x$b[[i]] )    
    b1 = sapply( fit_MV, function(x) x$b )            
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


