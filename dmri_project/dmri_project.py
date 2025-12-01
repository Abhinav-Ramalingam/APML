# -*- coding: utf-8 -*-
"""APML_Project.ipynb"""

# Imports

#Installs
!pip install DIPY

#IMPORTS
# Standard library: general utilities
import os
import pickle
import hashlib
from functools import wraps
from tqdm import tqdm

# NumPy and Matplotlib: math and plotting
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# SciPy: probability distributions, math functions, and optimization
from scipy.stats import gamma, norm, wishart, multivariate_normal
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp, digamma
from scipy.optimize import minimize

# DIPY: diffusion MRI utilities and models
from dipy.io.image import load_nifti   # for loading / saving imaging datasets
from dipy.io.gradients import read_bvals_bvecs     # for loading / saving our bvals and bvecs
from dipy.core.gradients import gradient_table     # for constructing gradient table from bvals/bvecs
from dipy.data import get_fnames                   # for small datasets that we use in tests and examples
from dipy.segment.mask import median_otsu          # for masking out the background
import dipy.reconst.dti as dti                     # for diffusion tensor model fitting and metrics

"""
===============================
Caching Utility
===============================
Provides disk-based memoization to avoid recomputation.
"""

def disk_memoize(cache_dir="cache"):
    """Decorator for caching function outputs on disk."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            force = kwargs.pop("force_recompute", False)
            os.makedirs(cache_dir, exist_ok=True)
            func_name = func.__name__
            key = (func_name, args, kwargs)
            hash_str = hashlib.md5(pickle.dumps(key)).hexdigest()
            cache_path = os.path.join(cache_dir, f"{func_name}_{hash_str}.pkl")

            if not force and os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    return pickle.load(f)

            result = func(*args, **kwargs)
            with open(cache_path, "wb") as f:
                pickle.dump(result, f)

            return result

        return wrapper
    return decorator

"""
===============================
Data Loading & Preprocessing
===============================
Loads the Stanford HARDI dataset, applies masking/cropping, and
extracts one voxel with a DTI point estimate for testing.
"""

@disk_memoize()
def get_preprocessed_data():
    """
    Load and preprocess a single voxel of diffusion MRI data.

    Returns
    -------
    y : ndarray
        Observed diffusion MRI signal vector for a single voxel.
    point_estimate : [S0, evals, evecs]
        Estimated baseline signal, eigenvalues, and eigenvectors.
    gtab : GradientTable
        Gradient table with b-values and b-vectors.
    """
    data, mask, gtab = get_data()
    tenmodel = dti.TensorModel(gtab, return_S0_hat=True)
    y = data[35, 35, 30, :]
    tenfit = tenmodel.fit(y)
    S0 = tenfit.S0_hat
    evals = tenfit.evals
    evecs = tenfit.evecs
    point_estimate = [S0, evals, evecs]

    return y, point_estimate, gtab

def get_data():
    """
    Load and preprocess the Stanford HARDI diffusion MRI dataset.

    Returns
    -------
    maskdata : ndarray
        The masked and cropped diffusion MRI data.
    mask : ndarray (boolean)
        The brain mask used to exclude background voxels.
    gtab : GradientTable
        Gradient information (b-values and b-vectors) for each measurement.
    """
    hardi_fname, hardi_bval_fname, hardi_bvec_fname = get_fnames('stanford_hardi')
    data, _ = load_nifti(hardi_fname)
    bvals, bvecs = read_bvals_bvecs(hardi_bval_fname, hardi_bvec_fname)
    gtab = gradient_table(bvals, bvecs)

    maskdata, mask = median_otsu(
        data, vol_idx=range(10, 50), median_radius=3, numpass=1, autocrop=True, dilate=2
    )

    print('Loaded data with shape: (%d, %d, %d, %d)' % maskdata.shape)

    return maskdata, mask, gtab

"""
===============================
Linear Algebra Helpers
===============================
Functions for reconstructing tensors and switching between
parameterizations.
"""

def compute_D(evals, V):
    """
    Reconstruct the diffusion tensor D from eigenvalues and eigenvectors.
    D = V Λ V.T

    Parameters
    ----------
    evals : ndarray
        Eigenvalues, shape (3,) or batched.
    V : ndarray
        Eigenvectors, shape (3, 3) or batched.

    Returns
    -------
    D : ndarray
        Diffusion tensor(s), shape (..., 3, 3).
    """

    if evals.ndim == 1:
        evals = evals[None, None, :]
    elif evals.ndim == 2:
        evals = evals[:, None, :]
    if V.ndim == 2:
        V = V[None, :, :]

    V_scaled = V * evals
    D = np.matmul(V, np.transpose(V_scaled, axes=[0, 2, 1]))

    return D


def theta_from_D(D):
    """
    Convert a diffusion tensor D into an unconstrained parameter vector theta.
    Follows Eq. (18): D = L L.T with L from Cholesky factorization.

    Parameters
    ----------
    D : ndarray (3, 3)
        Symmetric positive-definite diffusion tensor.

    Returns
    -------
    theta : ndarray (6,)
        Unconstrained parameter vector corresponding to the lower-triangular
        entries of L (log of diagonals, raw off-diagonals).
    """
    L = np.linalg.cholesky(D)
    p = D.shape[0]
    tril_indices = np.tril_indices(p)
    theta = []

    for i, j in zip(*tril_indices):
        if i == j:
            theta.append(np.log(L[i, j]))
        else:
            theta.append(L[i, j])

    return np.array(theta)


def D_from_theta(theta):
    """
    Convert unconstrained parameter vector theta back into diffusion tensor D.
    Follows Eq. (18): D = L L.T with L constructed from theta.

    Parameters
    ----------
    theta : ndarray (..., 6)
        Unconstrained parameters (log-diagonals, raw off-diagonals).

    Returns
    -------
    D : ndarray (..., 3, 3)
        Symmetric positive-definite diffusion tensor(s).
    """
    theta = np.asarray(theta)
    *batch_shape, _ = theta.shape
    assert theta.shape[-1] == 6, "Last dimension must be 6 for 3x3 lower-triangular matrices."

    L = np.zeros((*batch_shape, 3, 3), dtype=theta.dtype)

    tril_indices = np.tril_indices(3)
    for k, (i, j) in enumerate(zip(*tril_indices)):
        if i == j:
            L[..., i, j] = np.exp(theta[..., k])
        else:
            L[..., i, j] = theta[..., k]

    D = L @ np.swapaxes(L, -1, -2)

    return D.squeeze()


def grad_D_wrt_theta_at_D(D):
    """
    Compute nabla_theta D evaluated at D, using the parameterization
    D = L L.T.

    Returns
    -------
    grad_D : ndarray (3, 3, 6)
        Gradient of D w.r.t. theta, one 3x3 matrix per parameter.
    """
    p = D.shape[0]
    L = np.linalg.cholesky(D)
    tril_indices = np.tril_indices(p)
    num_params = len(tril_indices[0])
    grad_D = np.zeros((p, p, num_params))

    for k, (m, n) in enumerate(zip(*tril_indices)):
        E_mn = np.zeros((p, p))
        if m == n:
            factor = L[m, n]
        else:
            factor = 1.0
        E_mn[m, n] = factor

        dD_k = E_mn @ L.T + L @ E_mn.T
        grad_D[:, :, k] = dD_k

    return grad_D

"""
===============================
Bayesian Model Components
===============================
"""

class frozen_prior:
    """Prior distribution for (S0, Lam, V)."""

    def __init__(self):
      self.sigma = 29
      self.alpha_S = 2
      self.theta_S = 500
      self.alpha_Lam = 4
      self.theta_Lam = 2.5e-4

    def rvs(self):
      S_0 = gamma.rvs(self.alpha_S, scale= self.theta_S)
      Lam = gamma.rvs(self.alpha_Lam, scale= self.theta_Lam, size=3)
      V = Rotation.random().as_matrix()
      return S_0, Lam, V

    def logpdf(self, S0, lambdas, V):
      log_p_S0 = gamma.logpdf(S0, self.alpha_S, scale=self.theta_S)
      log_p_lambda1 = gamma.logpdf(lambdas[0], self.alpha_Lam, scale=self.theta_Lam)
      log_p_lambda2 = gamma.logpdf(lambdas[1], self.alpha_Lam, scale=self.theta_Lam)
      log_p_lambda3 = gamma.logpdf(lambdas[2], self.alpha_Lam, scale=self.theta_Lam)
      log_p_V = 0
      log_p_z = log_p_S0 + log_p_lambda1 + log_p_lambda2 + log_p_lambda3 + log_p_V
      return log_p_z


class frozen_likelihood:
    """Likelihood function for the diffusion tensor model."""

    def __init__(self, gtab, y, sigma=29):
        """
        Parameters:
        - gtab: Gradient table
        - y: Observed diffusion MRI signal
        - sigma: Noise standard deviation
        """
        self.gtab = gtab
        self.y = y
        self.sigma = sigma

    def logpdf(self, S0, evals, evecs):
        """
        Compute log-likelihood of observed signal given tensor parameters.
        Assumes Gaussian noise: log p(y|S0,D) = -0.5 * ||y - S||^2 / sigma^2 - const

        Parameters:
        - S0: Baseline signal (scalar)
        - evals: Eigenvalues of diffusion tensor (3,)
        - evecs: Eigenvectors of diffusion tensor (3,3)

        Returns:
        - log_likelihood: Log-probability of observed data
        """
        S0 = np.atleast_1d(S0)
        D = compute_D(evals, evecs)
        q = np.sqrt(self.gtab.bvals[:, None]) * self.gtab.bvecs

        # S_i = S0 * exp(-q_i^T D q_i)
        S = S0[:, None] * np.exp(-np.einsum('...j, ijk, ...k->i...', q, D, q))
        S = S.squeeze()

        residuals = self.y - S
        log_likelihood = -0.5 * np.sum(residuals**2) / (self.sigma**2)

        n_measurements = len(self.y)
        log_likelihood -= 0.5 * n_measurements * np.log(2 * np.pi * self.sigma**2)

        return log_likelihood

"""
===============================
Posterior Approximations
===============================
"""

class variational_posterior:
    """Variational posterior approximation q_theta(S0, D) = q(S0)q(D)."""

    def __init__(self, theta):
        self.shape = np.exp(theta[0])
        self.scale = np.exp(theta[1])
        self.df = np.exp(theta[8]) + 2
        self.Sigma = D_from_theta(theta[2:8])


    def logpdf(self, S0, D):
        logp_S0 = gamma.logpdf(S0, a=self.shape, scale=self.scale)
        if D.ndim == 3 and D.shape[0] == 1:
            D = D[0]
        logp_D = wishart.logpdf(D, df=self.df, scale=self.Sigma)

        return logp_S0 + logp_D

    def rvs(self, size):
        S0_samples = gamma.rvs(a=self.shape, scale=self.scale, size=size)
        D_samples = wishart.rvs(df=self.df, scale=self.Sigma, size=size)

        evals_samples = []
        evecs_samples = []

        for D_ in D_samples:
            evals, evecs = np.linalg.eigh(D_)
            idx = np.argsort(evals)[::-1]
            evals_samples.append(evals[idx])
            evecs_samples.append(evecs[:, idx])

        evals_samples = np.array(evals_samples)
        evecs_samples = np.array(evecs_samples)

        return S0_samples, evals_samples, evecs_samples


    def score(self, S0, D):
        # Combine score contributions from gamma and Wishart parts
        score_wrt_log_shape, score_wrt_log_scale = self.gamma_score(S0)
        score_wrt_theta, score_wrt_log_df = self.wishart_score(D)
        return np.concatenate([
            np.atleast_1d(score_wrt_log_shape),
            np.atleast_1d(score_wrt_log_scale),
            np.atleast_1d(score_wrt_theta),
            np.atleast_1d(score_wrt_log_df)
        ])

    def gamma_score(self, x):
        # Score function for gamma distribution
        score_wrt_log_shape = (np.log(x / self.scale) - digamma(self.shape)) * self.shape
        score_wrt_log_scale = (x / self.scale**2 - self.shape / self.scale) * self.scale
        return score_wrt_log_shape, score_wrt_log_scale

    def wishart_score(self, D):
        # Score function for Wishart distribution
        W = self.df * D
        Sigma_inv = np.linalg.inv(self.Sigma)
        score_wrt_Sigma = 0.5 * Sigma_inv @ (W - self.df * self.Sigma) @ Sigma_inv

        grad_D = grad_D_wrt_theta_at_D(self.Sigma)
        score_wrt_theta = np.tensordot(
            score_wrt_Sigma, grad_D, axes=([0, 1], [0, 1])
        )

        p = W.shape[0]
        _, logdet_W = np.linalg.slogdet(W)
        _, logdet_Sigma = np.linalg.slogdet(self.Sigma)
        digamma_sum = np.sum([digamma((self.df + 1 - j) / 2.0) for j in range(1, p + 1)])
        score_wrt_log_df = ((self.df - 2) / 2) * (logdet_W - p * np.log(2) - logdet_Sigma - digamma_sum)
        return score_wrt_theta, score_wrt_log_df


class mvn_reparameterized:
    """Multivariate Normal approximation for log(S0) and theta (6D D parameter)."""

    def __init__(self, mean_log_S0, var_log_S0, mean_theta, cov_theta):
        """
        Parameters:
        - mean_log_S0: Mean of log(S0)
        - var_log_S0: Variance of log(S0)
        - mean_theta: Mean of theta (6D vector parameterizing D)
        - cov_theta: Covariance matrix of theta (6x6)
        """
        self.mean_log_S0 = mean_log_S0
        self.var_log_S0 = var_log_S0
        self.mean_theta = mean_theta
        self.cov_theta = cov_theta

    def rvs(self, size=1):
        """
        Sample from the multivariate normal approximation.
        """
        log_S0_samples = np.random.normal(self.mean_log_S0, np.sqrt(self.var_log_S0), size)
        S0_samples = np.exp(log_S0_samples)

        theta_samples = np.random.multivariate_normal(self.mean_theta, self.cov_theta, size)

        D_samples = np.array([D_from_theta(theta) for theta in theta_samples])

        evals_samples = []
        evecs_samples = []

        for D in D_samples:
            evals, evecs = np.linalg.eigh(D)
            idx = np.argsort(evals)[::-1]
            evals = evals[idx]
            evecs = evecs[:, idx]

            evals_samples.append(evals)
            evecs_samples.append(evecs)

        evals_samples = np.array(evals_samples)
        evecs_samples = np.array(evecs_samples)

        if size == 1:
            return S0_samples[0], evals_samples[0], evecs_samples[0]
        else:
            return S0_samples, evals_samples, evecs_samples


    def logpdf(self, S0, D):
      '''
      Evaluate the log-probability of the multivariate normal approximation.
      '''
      log_S0 = np.log(S0)
      logp_S0 = norm.logpdf(log_S0, loc=self.mean_log_S0, scale=np.sqrt(self.var_log_S0))

      theta = theta_from_D(D)
      logp_theta = multivariate_normal.logpdf(theta, mean=self.mean_theta, cov=self.cov_theta)

      return logp_S0 + logp_theta

"""
===============================
Inference Methods
===============================
"""

@disk_memoize()
def metropolis_hastings(n_samples, S0_init, evals_init, evecs_init, gamma_param, nu_param, plot_traces=False):
  '''
  Metropolis-Hastings algorithm for Bayesian inference.
  '''
  prior = frozen_prior()
  y, point_estimate, gtab = get_preprocessed_data()
  likelihood = frozen_likelihood(gtab, y)
  S0_samples = np.zeros(n_samples)
  evals_samples = np.zeros((n_samples,3))
  evecs_samples = np.zeros((n_samples, 3, 3))

  S0_samples[0] = S0_init
  evals_samples[0] = evals_init
  evecs_samples[0] = evecs_init


  def proposal_sample(S0, evals, evecs, gamma_param, nu_param):
      """Computes a sample from the proposal distribution (Gamma for S0, Wishart for D)."""
      S0_new =gamma.rvs(np.power(gamma_param,-2), scale=(np.power(gamma_param,2)*S0))
      D_prev =compute_D(evals, evecs).squeeze()
      D_new =wishart.rvs(df=nu_param,scale=D_prev/nu_param)
      evals_new, evecs_new = np.linalg.eigh(D_new)
      idx = np.argsort(evals_new)[::-1]
      evals_new = evals_new[idx]
      evecs_new = evecs_new[:, idx]

      return S0_new, evals_new, evecs_new

  def proposal_pdf(S0_new, evals_new, evecs_new, S0_prev, evals_prev, evecs_prev, gamma_param, nu_param):
        """Compute the log probability density of the proposal."""
        scale_S0_prev = (gamma_param**2) * S0_prev
        log_q_S0_new_given_prev = gamma.logpdf(S0_new, a=1.0 / (gamma_param**2), scale=scale_S0_prev)

        D_prev = compute_D(evals_prev, evecs_prev).squeeze()
        D_new = compute_D(evals_new, evecs_new).squeeze()
        log_q_D_new_given_prev = wishart.logpdf(D_new, df=nu_param, scale=D_prev/nu_param)

        log_q_new_given_prev = log_q_S0_new_given_prev + log_q_D_new_given_prev

        return log_q_new_given_prev

  accepted=0
  for i in range(n_samples-1):
    S0_prev, evals_prev, evecs_prev = S0_samples[i], evals_samples[i], evecs_samples[i]
    S0_new, evals_new, evecs_new = proposal_sample(S0_prev, evals_prev, evecs_prev, gamma_param, nu_param)

    # Calculate acceptance ratio in log space
    log_prior_new = prior.logpdf(S0_new, evals_new, evecs_new)
    log_prior_prev = prior.logpdf(S0_prev, evals_prev, evecs_prev)

    log_q_new_given_prev = proposal_pdf(S0_new, evals_new, evecs_new, S0_prev, evals_prev, evecs_prev, gamma_param, nu_param)
    log_q_prev_given_new = proposal_pdf(S0_prev, evals_prev, evecs_prev, S0_new, evals_new, evecs_new, gamma_param, nu_param)

    log_like_new = likelihood.logpdf(S0_new, evals_new, evecs_new)
    log_like_prev = likelihood.logpdf(S0_prev, evals_prev, evecs_prev)

    log_a = (log_prior_new + log_like_new + log_q_prev_given_new) - (log_prior_prev + log_like_prev + log_q_new_given_prev)

    # Accept or reject
    if log_a>0 or np.log(np.random.rand()) < log_a:
        S0_samples[i+1] = S0_new
        evals_samples[i+1] = evals_new
        evecs_samples[i+1] = evecs_new
        accepted+=1
    else:
        S0_samples[i+1] = S0_prev
        evals_samples[i+1] = evals_prev
        evecs_samples[i+1] = evecs_prev

  print(f"Acceptance rate: {accepted/(n_samples-1)}")
  if plot_traces:
    plt.plot(S0_samples)
    plt.xlabel("Iteration")
    plt.ylabel("S0")
    plt.title("S0 Trace")
    plt.show()
    plt.plot(evals_samples[:, 0])
    plt.xlabel("Iteration")
    plt.ylabel("Eigenvalues")
    plt.title("Eigenvalues Trace")
    plt.show()
    plt.plot(evecs_samples[:, 0, 0])
    plt.xlabel("Iteration")
    plt.ylabel("Principal Eigenvector (z-component)")
    plt.title("Principal Eigenvector Trace")
    plt.show()


  return S0_samples, evals_samples, evecs_samples

@disk_memoize()
def importance_sampling(n_samples, gamma_param, nu_param, use_laplace_proposal=False):
    """Importance Sampling for Bayesian inference."""

    S0_samples = np.empty(n_samples)
    evals_samples = np.empty((n_samples, 3))
    evecs_samples = np.empty((n_samples, 3, 3))
    importance_weights = np.zeros(n_samples)
    log_weights = np.zeros(n_samples)

    y, point_estimate, gtab = get_preprocessed_data()
    S0_estimate = point_estimate[0]
    evals_estimate = point_estimate[1]
    evecs_estimate = point_estimate[2]
    D_estimate = compute_D(evals_estimate, evecs_estimate).squeeze()

    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab, y)
    if use_laplace_proposal:
      gauss_approx = laplace_approximation(force_recompute=True)

    for i in range(n_samples):
      if use_laplace_proposal:
        # Laplace approximation as proposal q
        S0_samples[i], evals_samples[i], evecs_samples[i] = gauss_approx.rvs()
        D = compute_D(evals_samples[i], evecs_samples[i]).squeeze()
        log_r = gauss_approx.logpdf(S0_samples[i], D)
      else:
        # Simple proposal q: Gamma for S0, Wishart for D
        S0_samples[i] = gamma.rvs(gamma_param**(-2), scale=gamma_param**2*S0_estimate)
        D = wishart.rvs(nu_param, D_estimate/nu_param)
        evals_samples[i], evecs_samples[i] = np.linalg.eigh(D)
        log_r_S0 = gamma.logpdf(S0_samples[i], gamma_param**(-2), scale=gamma_param**2*S0_estimate)
        log_r_D = wishart.logpdf(D, nu_param, D_estimate/nu_param)
        log_r = log_r_S0 + log_r_D

      idx = np.argsort(evals_samples[i])[::-1]
      evals_samples[i] = evals_samples[i][idx]
      evecs_samples[i] = evecs_samples[i][:, idx]

      # Log posterior (target pi_0)
      log_pi_0 = prior.logpdf(S0_samples[i], evals_samples[i], evecs_samples[i]) + likelihood.logpdf(S0_samples[i], evals_samples[i], evecs_samples[i])
      log_weights[i] = log_pi_0 - log_r

    log_weights -= np.max(log_weights)
    importance_weights = np.exp(log_weights)
    weight_sum = np.sum(importance_weights)
    importance_weights = np.array([w/weight_sum for w in importance_weights])
    ess = 1/np.sum(importance_weights**2)

    return importance_weights, S0_samples, evals_samples, evecs_samples, ess

@disk_memoize()
def variational_inference(max_iters=10000, K=256, learning_rate=1e-4, theta_init=None):
    """
    Variational Inference for fitting the variational posterior q_theta(z).
    """
    y, point_estimate, gtab = get_preprocessed_data()
    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab=gtab, y=y)

    # Initialize theta
    if theta_init is None:
        S0_init = np.mean(point_estimate[0])
        D_init = compute_D(point_estimate[1], point_estimate[2]).squeeze()

        theta_init = np.zeros(9)
        alpha = 100
        beta = S0_init/alpha

        theta_init[0] = np.log(alpha)
        theta_init[1] = np.log(beta)
        theta_init[8] = np.log(13)
        df = np.exp(theta_init[8]) + 2
        theta_init[2:8] = theta_from_D(D_init/df)

    theta = theta_init.copy()

    # Adam optimizer parameters
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    vp = variational_posterior(theta)

    for t in tqdm(range(1, max_iters + 1)):
        # Draw K samples from q_theta(z)
        S0_samples, evals_samples, evecs_samples = vp.rvs(size=K)
        D_samples = compute_D(evals_samples, evecs_samples)

        # Compute f(z) = log p(D, z) - log q_theta(z)
        f_z = np.array([prior.logpdf(S0, evals, evecs) +
                        likelihood.logpdf(S0, evals, evecs) -
                        vp.logpdf(S0, D)
                        for S0, D, evals, evecs in zip(S0_samples, D_samples, evals_samples, evecs_samples)])

        # Leave-one-out gradient estimator
        grads = []
        for k in range(K):
            f_loo = f_z[k] - np.mean(np.delete(f_z, k))
            grad_logq = vp.score(S0_samples[k], D_samples[k])
            grads.append(f_loo * grad_logq)
        grad_estimate = np.mean(grads, axis=0)

        # Adam update
        m = beta1 * m + (1 - beta1) * grad_estimate
        v = beta2 * v + (1 - beta2) * (grad_estimate ** 2)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        theta += learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        vp = variational_posterior(theta)

    return vp

@disk_memoize()
def laplace_approximation():
    """
    Laplace approximation: find MAP estimate and approximate posterior
    with multivariate normal distribution.

    Returns:
    - posterior: mvn_reparameterized object representing the approximation
    """
    y, point_estimate, gtab = get_preprocessed_data()
    S0_init, evals_init, evecs_init = point_estimate
    D_init = compute_D(evals_init, evecs_init).squeeze()

    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab, y)

    def neg_log_posterior(params):
        """Negative log-posterior for optimization (params = [log_S0, theta])."""
        log_S0 = params[0]
        theta = params[1:7]
        S0 = np.exp(log_S0)
        D = D_from_theta(theta)

        evals, evecs = np.linalg.eigh(D)
        evals = np.maximum(evals, 1e-8)
        idx = np.argsort(evals)[::-1]
        evals = evals[idx]
        evecs = evecs[:, idx]

        try:
            log_prior = prior.logpdf(S0, evals, evecs)
            log_like = likelihood.logpdf(S0, evals, evecs)
            log_posterior = log_prior + log_like
            return -log_posterior
        except:
            return 1e10

    log_S0_init = np.log(S0_init)
    theta_init = theta_from_D(D_init)
    params_init = np.concatenate([[log_S0_init], theta_init])

    print("======== Starting Laplace approximation optimization ========")
    print(f"Initial parameters: log_S0={log_S0_init:.3f}, theta shape={theta_init.shape}")

    result = minimize(
        neg_log_posterior,
        params_init,
        method='BFGS',
        options={'disp': True, 'maxiter': 1000}
    )

    if not result.success:
        print("Warning: Optimization did not converge!")
        print(f"Message: {result.message}")

    map_params = result.x
    map_log_S0 = map_params[0]
    map_theta = map_params[1:7]

    print(f"MAP estimate found: log_S0={map_log_S0:.3f}")
    print(f"MAP negative log-posterior: {result.fun:.3f}")

    def hessian_numerical(params, eps=1e-5):
        """Compute Hessian matrix numerically using finite differences."""
        n = len(params)
        hessian = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i <= j:
                    e_i = np.zeros(n); e_i[i] = eps
                    e_j = np.zeros(n); e_j[j] = eps

                    if i == j:
                        hessian[i, j] = (neg_log_posterior(params + e_i) -
                                       2*neg_log_posterior(params) +
                                       neg_log_posterior(params - e_i)) / (eps**2)
                    else:
                        hessian[i, j] = (neg_log_posterior(params + e_i + e_j) -
                                       neg_log_posterior(params + e_i - e_j) -
                                       neg_log_posterior(params - e_i + e_j) +
                                       neg_log_posterior(params - e_i - e_j)) / (4*eps**2)

                    hessian[j, i] = hessian[i, j]

        return hessian

    print("Computing Hessian at MAP estimate...")
    hessian = hessian_numerical(map_params)

    try:
        cov_matrix = np.linalg.inv(hessian + 1e-6 * np.eye(len(hessian)))
    except np.linalg.LinAlgError:
        print("Warning: Hessian is singular, using pseudo-inverse")
        cov_matrix = np.linalg.pinv(hessian)

    mean_log_S0 = map_log_S0
    var_log_S0 = cov_matrix[0, 0]
    mean_theta = map_theta
    cov_theta = cov_matrix[1:7, 1:7]

    print(f"Posterior approximation complete!")
    print(f"log(S0): mean={mean_log_S0:.3f}, std={np.sqrt(var_log_S0):.3f}")
    print(f"theta covariance determinant: {np.linalg.det(cov_theta):.2e}")

    return mvn_reparameterized(mean_log_S0, var_log_S0, mean_theta, cov_theta)

def plot_results(S0, evals, evecs, evec_ref, weights=None, method=""):
    """
    Plot posterior results as histograms and save to file.

    Creates histograms of baseline signal (S0), mean diffusivity (MD),
    fractional anisotropy (FA), and the angle between estimated and
    reference eigenvectors.
    """
    if weights is None:
        weights = np.ones_like(S0)
        weights /= np.sum(weights)

    n_bins = np.floor(np.sqrt(len(weights))).astype(int)

    weights = weights.squeeze()
    S0 = S0.squeeze()
    md = dti.mean_diffusivity(evals).squeeze()
    fa = dti.fractional_anisotropy(evals).squeeze()

    angle = 360/(2*np.pi) * np.arccos(np.abs(np.dot(evecs[:, :, 0], evec_ref)))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=False)

    axes[0, 0].hist(S0, bins=n_bins, density=True, weights=weights,
                    alpha=0.7, color='red', edgecolor='black')
    axes[0, 0].set_xlabel("S0", fontsize =14)
    axes[0, 0].set_ylabel("Density", fontsize =14)

    axes[0, 1].hist(md, bins=n_bins, density=True, weights=weights,
                    alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_xlabel("Mean diffusivity", fontsize =14)
    axes[0, 1].set_ylabel("Density", fontsize =14)
    axes[0, 1].xaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
    axes[0, 1].xaxis.get_major_formatter().set_scientific(True)
    axes[0, 1].xaxis.get_major_formatter().set_powerlimits((0, 0))

    axes[1, 0].hist(fa, bins=n_bins, density=True, weights=weights,
                     alpha=0.7, color='blue', edgecolor='black')
    axes[1, 0].set_xlabel("Fractional anisotropy", fontsize =14)
    axes[1, 0].set_ylabel("Density", fontsize =14)

    axes[1, 1].hist(angle, bins=n_bins, density=True, weights=weights,
                    alpha=0.7, color='magenta', edgecolor='black')
    axes[1, 1].set_xlabel("Acute angle", fontsize =14)
    axes[1, 1].set_ylabel("Density", fontsize =14)

    plt.tight_layout()
    plt.savefig("results_{}.png".format(method), dpi=300, bbox_inches='tight')
    plt.show()

# ===============================
# Initialization and Data Loading
# ===============================

y, point_estimate, gtab = get_preprocessed_data(force_recompute=False)
S0_init, evals_init, evecs_init = point_estimate
D_init = compute_D(evals_init, evecs_init).squeeze()

prior = frozen_prior()
likelihood = frozen_likelihood(gtab, y)

evec_principal = evecs_init[:, 0]

print("=" * 80)
print("INITIALIZATION VALUES (Point Estimate from DTI)")
print("=" * 80)
print(f"S0_init:           {S0_init:.4f}")
print(f"evals_init:        [{evals_init[0]:.6f}, {evals_init[1]:.6f}, {evals_init[2]:.6f}]")
print(f"MD_init:           {dti.mean_diffusivity(evals_init):.6f}")
print(f"FA_init:           {dti.fractional_anisotropy(evals_init):.6f}")
print(f"D_init trace:      {np.trace(D_init):.6f}")
print(f"Principal evec:    [{evec_principal[0]:.4f}, {evec_principal[1]:.4f}, {evec_principal[2]:.4f}]")
print(f"\nLog prior:         {prior.logpdf(S0_init, evals_init, evecs_init):.4f}")
print(f"Log likelihood:    {likelihood.logpdf(S0_init, evals_init, evecs_init):.4f}")
print(f"Log posterior:     {prior.logpdf(S0_init, evals_init, evecs_init) + likelihood.logpdf(S0_init, evals_init, evecs_init):.4f}")

np.random.seed(0)
n_samples = 10000

# ===============================
# Metropolis–Hastings
# ===============================

MH = True
if MH:
    gamma_param = 1e-2
    nu_param = 2000

    S0_mh, evals_mh, evecs_mh = metropolis_hastings(
        n_samples, S0_init, evals_init, evecs_init,
        gamma_param, nu_param,
        plot_traces=True, force_recompute=False
    )

    burn_in = 0

    print("=" * 80)
    print("METROPOLIS-HASTINGS RESULTS")
    print("=" * 80)
    print(f"Total samples:     {len(S0_mh)}")
    print(f"Burn-in:           {burn_in}")

    md_mh = dti.mean_diffusivity(evals_mh[burn_in:])
    fa_mh = dti.fractional_anisotropy(evals_mh[burn_in:])
    # angle_mh = 360/(2*np.pi) * np.arccos(np.abs(np.dot(evecs_mh[burn_in:, :, 2], evec_principal)))
    dotvals = np.einsum('ij,j->i', evecs_mh[burn_in:, :, 0], evec_principal)   # safer dot per-row
    dotvals = np.clip(np.abs(dotvals), -1.0, 1.0)   # numerical safety
    angle_mh = np.degrees(np.arccos(dotvals))

    print(f"\nMean Diffusivity Mean: {np.mean(md_mh):.6f}, FA Mean: {np.mean(fa_mh):.6f}")
    print(f"Angle Mean: {np.mean(angle_mh):.2f}°")

    plot_results(S0_mh[burn_in:], evals_mh[burn_in:], evecs_mh[burn_in:, :, :], evec_principal, method="mh")

# ===============================
# Importance Sampling
# ===============================

IS = True
if IS:
    gamma_param = 0.02
    nu_param = 200

    w_is, S0_is, evals_is, evecs_is, ess = importance_sampling(
        n_samples, gamma_param, nu_param,
        use_laplace_proposal=True,
        force_recompute=True
    )

    w_norm = w_is / np.sum(w_is)
    md_is = dti.mean_diffusivity(evals_is)
    fa_is = dti.fractional_anisotropy(evals_is)
    # angle_is = 360/(2*np.pi) * np.arccos(np.abs(np.dot(evecs_is[:, :, 2], evec_principal)))
    dotvals_is = np.einsum('ij,j->i', evecs_is[:, :, 0], evec_principal)
    dotvals_is = np.clip(np.abs(dotvals_is), -1.0, 1.0)
    angle_is = np.degrees(np.arccos(dotvals_is))

    print("=" * 80)
    print("IMPORTANCE SAMPLING RESULTS")
    print("=" * 80)
    print(f"Effective sample size: {ess:.1f}")
    print(f"S0 mean: {np.sum(w_norm * S0_is):.4f}, MD mean: {np.sum(w_norm * md_is):.6f}, FA mean: {np.sum(w_norm * fa_is):.6f}")

    plot_results(S0_is, evals_is, evecs_is, evec_principal, weights=w_is, method="is")

# ===============================
# Variational Inference
# ===============================

VI = True
if VI:
    posterior_vi = variational_inference(force_recompute=True)
    S0_vi, evals_vi, evecs_vi = posterior_vi.rvs(size=n_samples)

    md_vi = dti.mean_diffusivity(evals_vi)
    fa_vi = dti.fractional_anisotropy(evals_vi)

    dotvals = np.einsum('ij,j->i', evecs_vi[:, :, 0], evec_principal)
    dotvals = np.clip(np.abs(dotvals), -1.0, 1.0)
    angle_vi = np.degrees(np.arccos(dotvals))

    stats = {
        "S0": (np.mean(S0_vi), np.std(S0_vi)),
        "MD": (np.mean(md_vi), np.std(md_vi)),
        "FA": (np.mean(fa_vi), np.std(fa_vi)),
        "Angle": (np.mean(angle_vi), np.std(angle_vi))
    }

    print("=" * 80)
    print("VARIATIONAL INFERENCE RESULTS")
    print("=" * 80)
    for key, (mean_val, std_val) in stats.items():
        print(f"{key} mean: {mean_val:.6f}, {key} std: {std_val:.6f}")

    plot_results(S0_vi, evals_vi, evecs_vi, evec_principal, method="vi")

# ===============================
# Laplace Approximation
# ===============================

LA = True
if LA:
    posterior_laplace = laplace_approximation(force_recompute=False)
    S0_laplace, evals_laplace, evecs_laplace = posterior_laplace.rvs(size=n_samples)

    md_laplace = dti.mean_diffusivity(evals_laplace)
    fa_laplace = dti.fractional_anisotropy(evals_laplace)
    # angle_laplace = 360/(2*np.pi) * np.arccos(np.abs(np.dot(evecs_laplace[:, :, 2], evec_principal)))
    dotvals_lap = np.einsum('ij,j->i', evecs_laplace[:, :, 0], evec_principal)
    dotvals_lap = np.clip(np.abs(dotvals_lap), -1.0, 1.0)
    angle_laplace = np.degrees(np.arccos(dotvals_lap))

    print("=" * 80)
    print("LAPLACE APPROXIMATION RESULTS")
    print("=" * 80)
    print(f"S0 mean: {np.mean(S0_laplace):.4f}, MD mean: {np.mean(md_laplace):.6f}, FA mean: {np.mean(fa_laplace):.6f}, Angle mean: {np.mean(angle_laplace):.2f}°")

    plot_results(S0_laplace, evals_laplace, evecs_laplace, evec_principal, method="laplace")

print("=" * 80)
print("All experiments completed.")
print("=" * 80)