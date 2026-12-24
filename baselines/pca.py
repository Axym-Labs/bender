"""PCA: a sheet without folds"""
import torch


def pca_error(X, Xt, d):
    """share of the variance of Xt that PCA with d components, fitted to X, loses"""
    mu = X.mean(0); x = (X - mu).double(); U = torch.linalg.eigh(x.T @ x)[1][:, -d:]; x = (Xt - mu).double(); return float(((x - x @ U @ U.T) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
