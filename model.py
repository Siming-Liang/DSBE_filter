import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


class GMM(nn.Module):
    def __init__(self, w=None, mu=None, sigma=None):
        super(GMM, self).__init__()
        # Sigma = L*L^T
        # Omega = (Sigma)^-1 = L_inv^T * L_inv

        # log_w is stored (K)
        if w is None:
            self.register_buffer('log_w', None)
        else:
            self.register_buffer('log_w', torch.log(w))

        # mu: (K by d)
        self.register_buffer('mu', mu)

        # sigma: (K, d, d)
        if sigma is None:
            self.register_buffer('L', None)
            self.register_buffer('L_inv', None)
        else:
            self.set_sigma(sigma)


    def __repr__(self):
        if self.mu is None:
            ker_num = 0
        else:
            ker_num = self.mu.shape[0]
        return f'GMM with {ker_num} kernels.'

    def pdf(self, x):
        # x: (N, d)
        if self.log_w is None:
            return np.zeros(x.shape[0])
        else:
            # x_bar: (K,N,dim)
            x_bar = x[None, :, :] - self.mu[:, None, :]

            # Lx_bar: (K,N,dim)
            Lx_bar = torch.matmul(x_bar, self.L_inv.transpose(1, 2))

            # g:(K,N)
            g = -0.5 * torch.sum(Lx_bar**2, dim=2)  # K*N

            # p (N)
            p = torch.sum(torch.exp(g)*torch.exp(self.log_w)[:,None], dim=0)
            return p

    def sample(self, n):
        # generate samples
        ker_num = self.mu.shape[0]
        dim = self.mu.shape[1]

        # generate labels
        e_vec = self.get_energy_vec().cpu().numpy()
        prob = e_vec/np.sum(e_vec)
        label = np.random.choice(ker_num, size=n, replace=True, p=prob)
        label = torch.tensor(label, device=self.mu.device)

        sample_all = torch.zeros(n, dim, device=self.mu.device)
        for i in range(ker_num):
            cluster_size = torch.sum(label == i)
            if cluster_size > 0:
                sample = torch.randn(cluster_size, dim, device=self.mu.device)
                sample = torch.matmul(sample, self.L[i].t()) + self.mu[i]
                sample_all[label == i] = sample
        return sample_all, label

    def get_energy_vec(self):
        return torch.exp(self.get_energy_vec_log())

    def get_energy_vec_log(self):
        # get loc energy
        # e = w det(sigma)^0.5 (2pi)^(k/2)

        c = np.log(np.pi*2) * self.L.shape[1] / 2

        # diag_L:(K,dim)
        diag_L = torch.diagonal(self.L, dim1=-2, dim2=-1)

        # log_det_sigma: (K)
        log_det_sigma = 2 * torch.sum(torch.log(diag_L), dim=1)

        # log_e: (K)
        log_e = self.log_w + log_det_sigma / 2 + c
        return log_e

    def get_kernel_data(self, ker_id):
        ker_data = {'log_w': self.log_w[ker_id], 'mu': self.mu[ker_id],
                    'L': self.L[ker_id], 'L_inv': self.L_inv[ker_id],
                    'ker_id': ker_id}
        return ker_data

    def get_sub_GMM(self, select):
        pass

    # add a kernel to model
    def set_data(self, data):
        self.log_w = data['log_w']
        self.mu = data['mu']
        self.L = data['L']
        self.L_inv = data['L_inv']

    def set_total_energy(self, e_target):
        # set total energy
        # e = e*e_target/e_total
        # log(e) = log(e) + log(e_target) - log(e_total)

        log_e_total = torch.log(torch.sum(self.get_energy_vec()))
        self.log_w += np.log(e_target) - log_e_total

    def SDE_update(self, dt, drift, sigma_SDE):
        self.mu = self.mu + dt*drift
        sigma = self.get_sigma()
        dim = sigma.shape[2]
        sigma += torch.eye(dim, device=sigma.device)*sigma_SDE*np.sqrt(dt)
        self.set_sigma(sigma)

    def get_sigma(self):
        # sigma_all: (K, d, d)
        sigma = torch.matmul(self.L, self.L.transpose(1, 2))
        return sigma

    def set_sigma(self, sigma):
        L = torch.linalg.cholesky(sigma)
        L_inv = torch.linalg.solve_triangular(L, torch.eye(L.shape[1]), upper=False)
        self.L = L
        self.L_inv = L_inv

class PosteriorFit(nn.Module):
    def __init__(self, obs_fun, obs_sigma):
        super(PosteriorFit, self).__init__()

        # obs_fun: dim_state -> dim_obs
        self.obs_fun = obs_fun
        self.obs_sigma = obs_sigma

        self.tol = 1e-05
        self.optimizer = 'adam'
        self.max_iter = 500  #500 /100
        self.lr = 0.01   # 0.01/0.1

    def likelihood(self, x, obs, log=False):
        # x: (n, dim_state)
        # obs: (dim_obs)
        # return: (n)
        er = self.obs_fun(x) - obs
        log_l = -0.5 * torch.sum(er**2, dim=1) / self.obs_sigma**2
        if log:
            return log_l
        else:
            return torch.exp(log_l)

    def noisy_obs(self, x):
        true_obs = self.obs_fun(x)
        noisy_obs = true_obs + self.obs_sigma * torch.randn_like(true_obs)
        return noisy_obs

    def log_posterior(self, x, ker_data, obs):
        # x: (n,d)
        # mu: (d)
        mu = ker_data['mu']
        L_inv = ker_data['L_inv']
        log_w = ker_data['log_w']

        # Lx_bar: (n, d)
        x_bar = x - mu
        Lx_bar = torch.matmul(x_bar, L_inv.T)

        # log_prior: (n)
        log_prior = -0.5 * torch.sum(Lx_bar ** 2, dim=1) + log_w

        # log_l
        log_l = self.likelihood(x=x, obs=obs, log=True)

        log_post = log_l + log_prior
        return log_post, log_l, log_prior

    def mle(self, ker_data, obs):
        max_iter = self.max_iter
        tol = self.tol
        lr = self.lr

        info = {'x_path': [], 'log_posterior': [], 'grad_path': [], 'converge_flag': False}

        # optimization
        x0 = ker_data['mu'].clone()[None, :]
        x0.requires_grad_(True)
        optimizer = optim.Adam([x0], lr=lr)
        # best_loss = 100000
        # best_sol = x0
        # TODO: track best solution
        for i in range(max_iter):
            log_post, log_l, log_prior = self.log_posterior(x=x0, ker_data=ker_data, obs=obs)
            loss = -log_post
            optimizer.zero_grad()
            loss.backward()
            grad_2norm = torch.mean(x0.grad.data ** 2).item()

            # record info
            info['x_path'].append(x0.clone().detach().cpu())
            info['log_posterior'].append(loss.item())
            info['grad_path'].append(grad_2norm)

            # check convergence
            if grad_2norm < tol:
                info['converge_flag'] = True
                break
            optimizer.step()
        return x0.detach(), info

    def get_gmm_post(self, gmm_prior, obs):
        ker_data = gmm_prior.get_kernel_data(ker_id=0)

        # mle
        post_mu, info = self.mle(ker_data=ker_data, obs=obs)

        # linearize
        func = lambda x: self.log_posterior(x=x[None, :], ker_data=ker_data, obs=obs)[0][0]
        hess = torch.autograd.functional.hessian(func=func, inputs=post_mu[0])

        # fill in data
        omega = -hess
        sigma = torch.linalg.inv(omega)
        L = torch.linalg.cholesky(sigma)
        L_inv = torch.linalg.solve_triangular(L, torch.eye(L.shape[1]), upper=False)

        data = {'log_w': torch.zeros(1),
                'mu': post_mu,
                'L': L[None, :, :],
                'L_inv': L_inv[None, :, :]}

        post_gmm = GMM()
        post_gmm.set_data(data)
        post_gmm.set_total_energy(e_target=1)
        return post_gmm, info

