@disk_memoize()
def variational_inference(max_iters=500, K=10, learning_rate=1e-2, theta_init=None):
    """
    Variational Inference for fitting the variational posterior q_theta(z) to the data.

    Parameters
    ----------
    max_iters : int
        Maximum number of gradient steps.
    K : int
        Number of Monte Carlo samples per step.
    learning_rate : float
        Step size for Adam optimizer.
    theta_init : ndarray (9,)
        Initial unconstrained variational parameters (theta1..theta9).

    Returns
    -------
    vp : variational_posterior
        Fitted variational posterior.
    """

    # Load and preprocess data
    y, point_estimate, gtab = get_preprocessed_data()

    # Setup prior and likelihood objects
    prior = frozen_prior()
    likelihood = frozen_likelihood(gtab=gtab, y=y)

    # Initialize theta
    theta = theta_init.copy() if theta_init is not None else np.zeros(9)

    # Initialize Adam optimizer parameters
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for t in range(1, max_iters + 1):
        # Instantiate variational posterior with current theta
        vp = variational_posterior(theta)

        # Draw K samples from q_theta(z)
        S0_samples, evals_samples, evecs_samples = vp.rvs(size=K)


        # Compute diffusion tensors D for each sample
        D_samples = np.array([compute_D(evals, evecs) for evals, evecs in zip(evals_samples, evecs_samples)])
        print("D_samples shape:", D_samples.shape)

        # Compute f(z) = log p(D, z) - log q_theta(z) for each sample
        f_z = []
        for S0, D, evals, evecs in zip(S0_samples, D_samples, evals_samples, evecs_samples):
            log_prior = prior.logpdf(S0, evals, evecs)
            log_lik = likelihood.logpdf(S0, evals, evecs)
            log_q = vp.logpdf(S0, D)
            f_z.append(log_prior + log_lik - log_q)
        f_z = np.array(f_z)

        # Compute leave-one-out estimator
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


    # Return final fitted variational posterior
    return variational_posterior(theta)