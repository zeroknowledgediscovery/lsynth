# Run from repository root: Rscript scripts/generate_gss_synthpop.R
library(synthpop)
seed <- 2026L
args <- commandArgs(trailingOnly=TRUE)
if (length(args) >= 5) seed <- as.integer(args[5])
source <- if (length(args) >= 1) args[1] else 'data/gss_2018.csv'
out <- if (length(args) >= 2) args[2] else 'gss_synthetic'
prefix <- if (length(args) >= 3) args[3] else 'gss_2018'
x <- read.csv(source, colClasses='character', na.strings=NULL,
              check.names=FALSE, stringsAsFactors=FALSE)
# A sentinel lets the real synthpop package model empty responses as a category.
stopifnot(!any(x == '__GSS_BLANK__'))
x[x == ''] <- '__GSS_BLANK__'
x[] <- lapply(x, factor)
target_rows <- if (length(args) >= 4) as.integer(args[4]) else nrow(x)
p <- ncol(x)
# Bound CART complexity for wide categorical tables. The preceding 32 columns
# form an explicitly specified sequential synthesis predictor matrix.
pred <- matrix(0L, p, p, dimnames=list(names(x),names(x)))
eligible <- vapply(x, nlevels, integer(1)) <= 10L
if (p > 1L) for (j in 2:p) {
  previous <- seq.int(max(1L,j-32L),j-1L)
  pred[j,previous[eligible[previous]]] <- 1L
}
method <- rep('cart',p); method[rowSums(pred)==0] <- 'sample'
start <- proc.time()[3]
fit <- syn(x, m=1, k=target_rows, method=method, predictor.matrix=pred,
           visit.sequence=seq_len(p), seed=seed, print.flag=TRUE, cart.minbucket=10, cart.maxdepth=8,
           minnumlevels=1, maxfaclevels=max(300L, max(vapply(x, nlevels, integer(1)))), drop.not.used=FALSE)
y <- as.data.frame(lapply(fit$syn,as.character),check.names=FALSE)
y[y == '__GSS_BLANK__'] <- ''
stopifnot(identical(names(y),names(x)),nrow(y)==target_rows)
dir.create(out,showWarnings=FALSE,recursive=TRUE)
write.csv(y,file.path(out,paste0(prefix,'_synthpop.csv')),row.names=FALSE,na='')
capture.output(list(source=source,seed=seed,seconds=proc.time()[3]-start,
                    synthpop=as.character(packageVersion('synthpop')),
                    session=sessionInfo()),file=file.path(out,'synthpop_run.txt'))

write.csv(data.frame(column=names(x), method=fit$method),
          file.path(out,'synthpop_methods.csv'), row.names=FALSE)
write.csv(fit$predictor.matrix, file.path(out,'synthpop_predictor_matrix.csv'))
