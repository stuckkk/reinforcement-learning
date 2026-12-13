"""DDPG with exchangeable exploration noise (white / colored / OU) and an optional
Random Network Distillation (RND) exploration bonus.

Based on the DDPG implementation of the previous exercise. Changes:
 - exploration noise is selected with --noise (see colored_noise.py)
 - actions are clipped to the action space
 - discount factor can be set with --discount (default 0.99)
 - soft (Polyak) target network updates with --tau (use --tau 0 for hard updates every -u episodes)
 - optional RND exploration bonus with --rnd <coefficient>
"""
import torch
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import optparse
import pickle
import os

import memory as mem
from feedforward import Feedforward
from colored_noise import make_noise

torch.set_num_threads(1)


class UnsupportedSpace(Exception):
    """Exception raised when the Sensor or Action space are not compatible"""
    def __init__(self, message="Unsupported Space"):
        self.message = message
        super().__init__(self.message)


class QFunction(Feedforward):
    def __init__(self, observation_dim, action_dim, hidden_sizes=[100, 100],
                 learning_rate=0.0002):
        super().__init__(input_size=observation_dim + action_dim, hidden_sizes=hidden_sizes,
                         output_size=1)
        self.optimizer = torch.optim.Adam(self.parameters(),
                                          lr=learning_rate,
                                          eps=0.000001)
        self.loss = torch.nn.SmoothL1Loss()

    def fit(self, observations, actions, targets):  # all arguments should be torch tensors
        self.train()  # put model in training mode
        self.optimizer.zero_grad()
        pred = self.Q_value(observations, actions)
        loss = self.loss(pred, targets)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def Q_value(self, observations, actions):
        return self.forward(torch.hstack([observations, actions]))


class RunningMeanStd:
    """Tracks mean and variance of a data stream (parallel algorithm of Chan et al.)."""
    def __init__(self, shape=()):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self):
        return np.sqrt(self.var) + 1e-8


class RND:
    """Random Network Distillation (Burda et al. 2018).

    A fixed, randomly initialized target network f(s, w_fixed) and a trained predictor f(s, w).
    The prediction error ||f(s, w_fixed) - f(s, w)||^2 is small for states that were seen often
    and large for novel states -> used as an intrinsic reward (exploration bonus).
    """
    def __init__(self, observation_dim, embedding_dim=32, hidden_sizes=[64, 64], learning_rate=1e-4):
        self.target = Feedforward(observation_dim, hidden_sizes, embedding_dim,
                                  activation_fun=torch.nn.ReLU())
        self.predictor = Feedforward(observation_dim, hidden_sizes, embedding_dim,
                                     activation_fun=torch.nn.ReLU())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=learning_rate)
        self.obs_rms = RunningMeanStd(shape=(observation_dim,))  # to normalize observations
        self.rew_rms = RunningMeanStd(shape=())                  # to normalize the bonus

    def _normalize(self, obs):
        obs = (obs - torch.as_tensor(self.obs_rms.mean, dtype=torch.float32)) \
              / torch.as_tensor(self.obs_rms.std, dtype=torch.float32)
        return torch.clamp(obs, -5.0, 5.0)

    def update_obs_stats(self, observations):
        self.obs_rms.update(observations)

    def bonus_and_update(self, observations):
        """Returns the (normalized) intrinsic reward for a batch of observations, shape (batch, 1),
        and trains the predictor on that batch."""
        # TODO (Bonus): implement RND
        # 1. normalize the observations with self._normalize
        # 2. compute the squared prediction error between self.predictor and self.target
        #    (sum over the embedding dimension) -> shape (batch, 1)
        # 3. update the running statistics of the bonus: self.rew_rms.update(...)
        # 4. train the predictor: minimize the mean prediction error with self.optimizer
        # 5. return the bonus divided by self.rew_rms.std (as a float32 torch tensor, shape (batch,1))
        #    and the loss value
        observations = self._normalize(observations)
        error = (self.predictor(observations) - self.target(observations)) ** 2
        error = error.sum(dim=-1, keepdim=True)
        self.rew_rms.update(error.detach().numpy().ravel())

        loss = error.mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return error.detach() / float(self.rew_rms.std), loss.item()


class DDPGAgent(object):
    """
    Agent implementing DDPG (Q-learning with a deterministic actor).
    """
    def __init__(self, observation_space, action_space, **userconfig):

        if not isinstance(observation_space, spaces.box.Box):
            raise UnsupportedSpace('Observation space {} incompatible '
                                   'with {}. (Require: Box)'.format(observation_space, self))
        if not isinstance(action_space, spaces.box.Box):
            raise UnsupportedSpace('Action space {} incompatible with {}.'
                                   ' (Require Box)'.format(action_space, self))

        self._observation_space = observation_space
        self._obs_dim = self._observation_space.shape[0]
        self._action_space = action_space
        self._action_n = action_space.shape[0]
        self._config = {
            "eps": 0.5,            # noise strength (scale of the action noise)
            "noise": "white",      # 'white', 'pink', 'red', 'ou' or a number (beta)
            "noise_seq_len": 1000, # length of the colored noise sequences (= episode length)
            "discount": 0.99,
            "buffer_size": int(1e6),
            "batch_size": 128,
            "learning_rate_actor": 0.0001,
            "learning_rate_critic": 0.0005,
            "hidden_sizes_actor": [128, 128],
            "hidden_sizes_critic": [128, 128, 64],
            "tau": 0.005,          # soft target update rate. If 0: hard updates every `update_target_every`
            "update_target_every": 20,
            "rnd_coef": 0.0,       # weight of the RND exploration bonus (0: no bonus)
        }
        self._config.update(userconfig)
        self._eps = self._config['eps']

        self.action_noise = make_noise(self._config["noise"], self._action_n,
                                       self._config["noise_seq_len"])

        self.buffer = mem.Memory(max_size=self._config["buffer_size"])

        # Q Network
        self.Q = QFunction(observation_dim=self._obs_dim,
                           action_dim=self._action_n,
                           hidden_sizes=self._config["hidden_sizes_critic"],
                           learning_rate=self._config["learning_rate_critic"])
        # target Q Network
        self.Q_target = QFunction(observation_dim=self._obs_dim,
                                  action_dim=self._action_n,
                                  hidden_sizes=self._config["hidden_sizes_critic"],
                                  learning_rate=0)

        # the policy outputs actions in [-1,1], they are rescaled to the action space in act()
        self.policy = Feedforward(input_size=self._obs_dim,
                                  hidden_sizes=self._config["hidden_sizes_actor"],
                                  output_size=self._action_n,
                                  activation_fun=torch.nn.ReLU(),
                                  output_activation=torch.nn.Tanh())
        self.policy_target = Feedforward(input_size=self._obs_dim,
                                         hidden_sizes=self._config["hidden_sizes_actor"],
                                         output_size=self._action_n,
                                         activation_fun=torch.nn.ReLU(),
                                         output_activation=torch.nn.Tanh())

        self._copy_nets()

        self.optimizer = torch.optim.Adam(self.policy.parameters(),
                                          lr=self._config["learning_rate_actor"],
                                          eps=0.000001)

        self.rnd = RND(self._obs_dim) if self._config["rnd_coef"] > 0 else None
        self.train_iter = 0

    def _copy_nets(self):
        self.Q_target.load_state_dict(self.Q.state_dict())
        self.policy_target.load_state_dict(self.policy.state_dict())

    def _soft_update(self):
        tau = self._config["tau"]
        with torch.no_grad():
            for net, target in [(self.Q, self.Q_target), (self.policy, self.policy_target)]:
                for p, p_targ in zip(net.parameters(), target.parameters()):
                    p_targ.mul_(1.0 - tau).add_(tau * p)

    def act(self, observation, eps=None):
        if eps is None:
            eps = self._eps
        action = self.policy.predict(observation) + eps * self.action_noise()  # in [-1,1] + noise
        action = np.clip(action, -1.0, 1.0)
        # rescale from [-1,1] to the action space
        return self._action_space.low + (action + 1.0) / 2.0 * (self._action_space.high - self._action_space.low)

    def _to_policy_scale(self, action):
        """Inverse of the rescaling in act(): action space -> [-1,1]."""
        low, high = self._action_space.low, self._action_space.high
        return 2.0 * (action - low) / (high - low) - 1.0

    def store_transition(self, transition):
        ob, a, rew, ob_new, done = transition
        self.buffer.add_transition((ob, self._to_policy_scale(a), rew, ob_new, done))

    def state(self):
        return (self.Q.state_dict(), self.policy.state_dict())

    def restore_state(self, state):
        self.Q.load_state_dict(state[0])
        self.policy.load_state_dict(state[1])
        self._copy_nets()

    def reset(self):
        self.action_noise.reset()

    def train(self, iter_fit=32):
        to_torch = lambda x: torch.from_numpy(x.astype(np.float32))
        losses = []
        self.train_iter += 1
        if self._config["tau"] <= 0 and self.train_iter % self._config["update_target_every"] == 0:
            self._copy_nets()
        for i in range(iter_fit):

            # sample from the replay buffer
            data = self.buffer.sample(batch=self._config['batch_size'])
            s = to_torch(np.stack(data[:, 0]))  # s_t
            a = to_torch(np.stack(data[:, 1]))  # a_t
            rew = to_torch(np.stack(data[:, 2])[:, None])  # rew  (batchsize,1)
            s_prime = to_torch(np.stack(data[:, 3]))  # s_t+1
            done = to_torch(np.stack(data[:, 4])[:, None])  # done signal  (batchsize,1)

            # exploration bonus: reward novelty of the next state
            rnd_loss = 0.0
            if self.rnd is not None:
                # TODO (Bonus): compute the RND bonus for s_prime (and train the predictor)
                #               and add it with weight self._config["rnd_coef"] to rew
                bonus, rnd_loss = self.rnd.bonus_and_update(s_prime)
                rew += self._config["rnd_coef"] * bonus

            q_prime = self.Q_target.Q_value(s_prime, self.policy_target.forward(s_prime))
            gamma = self._config['discount']
            td_target = rew + gamma * (1.0 - done) * q_prime.detach()

            # optimize the Q objective
            fit_loss = self.Q.fit(s, a, td_target)

            # optimize actor objective
            self.optimizer.zero_grad()
            q = self.Q.Q_value(s, self.policy.forward(s))
            actor_loss = -torch.mean(q)
            actor_loss.backward()
            self.optimizer.step()

            if self._config["tau"] > 0:
                self._soft_update()

            losses.append((fit_loss, actor_loss.item(), rnd_loss))

        return losses


def main():
    optParser = optparse.OptionParser()
    optParser.add_option('-e', '--env', action='store', type='string',
                         dest='env_name', default="MountainCarContinuous-v0",
                         help='Environment (default %default)')
    optParser.add_option('-N', '--noise', action='store', type='string',
                         dest='noise', default="white",
                         help='Noise type: white, pink, red, ou or a number for beta (default %default)')
    optParser.add_option('-n', '--eps', action='store', type='float',
                         dest='eps', default=0.5,
                         help='Policy noise scale (default %default)')
    optParser.add_option('-t', '--train', action='store', type='int',
                         dest='train', default=1000,
                         help='number of training batches per episode (default %default)')
    optParser.add_option('-l', '--lr', action='store', type='float',
                         dest='lr', default=0.0001,
                         help='learning rate for actor/policy (default %default)')
    optParser.add_option('-g', '--discount', action='store', type='float',
                         dest='discount', default=0.99,
                         help='discount factor (default %default)')
    optParser.add_option('-m', '--maxepisodes', action='store', type='int',
                         dest='max_episodes', default=50,
                         help='number of episodes (default %default)')
    optParser.add_option('--tau', action='store', type='float',
                         dest='tau', default=0.005,
                         help='soft target update rate, 0 for hard updates (default %default)')
    optParser.add_option('-u', '--update', action='store', type='int',
                         dest='update_every', default=20,
                         help='episodes between hard target network updates if tau=0 (default %default)')
    optParser.add_option('-r', '--rnd', action='store', type='float',
                         dest='rnd', default=0.0,
                         help='coefficient of the RND exploration bonus (default %default: off)')
    optParser.add_option('--evalevery', action='store', type='int',
                         dest='eval_every', default=10,
                         help='evaluate the policy without noise every n episodes (default %default)')
    optParser.add_option('-s', '--seed', action='store', type='int',
                         dest='seed', default=None,
                         help='random seed (default %default)')
    opts, args = optParser.parse_args()
    ############## Hyperparameters ##############
    env_name = opts.env_name
    env = gym.make(env_name)
    log_interval = 10            # print avg reward in the interval
    max_episodes = opts.max_episodes  # max training episodes
    max_timesteps = env.spec.max_episode_steps or 1000  # max timesteps in one episode
    warmup_episodes = 1          # only collect data in the first episode(s)

    train_iter = opts.train      # update networks for given batched after every episode
    eps = opts.eps               # noise scale
    lr = opts.lr                 # learning rate of DDPG policy
    random_seed = opts.seed
    #############################################

    if random_seed is not None:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

    ddpg = DDPGAgent(env.observation_space, env.action_space, eps=eps, learning_rate_actor=lr,
                     noise=opts.noise, noise_seq_len=max_timesteps, discount=opts.discount,
                     tau=opts.tau, update_target_every=opts.update_every, rnd_coef=opts.rnd)
    print(f"Training DDPG on {env_name} with {ddpg.action_noise} (scale {eps}), RND: {opts.rnd}")

    # logging variables
    rewards = []
    lengths = []
    successes = []
    losses = []
    visited = []  # (subsampled) visited states, to analyse exploration
    evaluations = []  # (episode, return, success) of the policy without noise
    eval_env = gym.make(env_name)

    def evaluate():
        ob, _info = eval_env.reset()
        total = 0
        for t in range(max_timesteps):
            ob, reward, done, trunc, _info = eval_env.step(ddpg.act(ob, eps=0.0))
            total += reward
            if done or trunc:
                break
        return total, bool(done)

    os.makedirs("results", exist_ok=True)
    tag = f"DDPG_{env_name}-noise{opts.noise}-eps{eps}-rnd{opts.rnd}-s{random_seed}"

    def save_statistics():
        with open(f"./results/{tag}-stat.pkl", 'wb') as f:
            pickle.dump({"rewards": rewards, "lengths": lengths, "successes": successes,
                         "eps": eps, "noise": opts.noise, "rnd": opts.rnd, "train": train_iter,
                         "lr": lr, "losses": losses, "visited": np.asarray(visited),
                         "evaluations": np.asarray(evaluations), "seed": random_seed}, f)

    # training loop
    for i_episode in range(1, max_episodes + 1):
        ob, _info = env.reset(seed=None if random_seed is None or i_episode > 1 else random_seed)
        ddpg.reset()
        total_reward = 0
        episode_obs = []
        for t in range(max_timesteps):
            a = ddpg.act(ob)
            (ob_new, reward, done, trunc, _info) = env.step(a)
            total_reward += reward
            ddpg.store_transition((ob, a, reward, ob_new, done))
            episode_obs.append(ob_new)
            ob = ob_new
            if done or trunc:
                break
        visited.extend(episode_obs[::10])
        if ddpg.rnd is not None:
            ddpg.rnd.update_obs_stats(np.asarray(episode_obs))

        if i_episode > warmup_episodes:
            losses.extend(ddpg.train(train_iter))

        rewards.append(total_reward)
        lengths.append(t)
        successes.append(bool(done))

        if i_episode % opts.eval_every == 0:
            evaluations.append((i_episode, *evaluate()))

        # save a checkpoint every 25 episodes
        if i_episode % 25 == 0:
            torch.save(ddpg.state(), f'./results/{tag}_{i_episode}.pth')
            save_statistics()

        # logging
        if i_episode % log_interval == 0:
            avg_reward = np.mean(rewards[-log_interval:])
            avg_length = int(np.mean(lengths[-log_interval:]))
            n_succ = int(np.sum(successes[-log_interval:]))
            eval_str = f' \t eval (no noise): {evaluations[-1][1]:.1f}' if len(evaluations) else ''
            print(f'Episode {i_episode} \t avg length: {avg_length} \t reward: {avg_reward:.1f}'
                  f' \t successes: {n_succ}/{log_interval}' + eval_str, flush=True)
    torch.save(ddpg.state(), f'./results/{tag}_final.pth')
    save_statistics()


if __name__ == '__main__':
    main()
