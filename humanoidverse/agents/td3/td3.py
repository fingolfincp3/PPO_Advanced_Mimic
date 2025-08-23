import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from humanoidverse.agents.modules.td3_modules import TD3Actor, TD3Critic
from humanoidverse.agents.modules.data_utils import ReplayBuffer
from humanoidverse.envs.base_task.base_task import BaseTask
from humanoidverse.agents.base_algo.base_algo import BaseAlgo
from humanoidverse.agents.callbacks.base_callback import RL_EvalCallback
from humanoidverse.utils.average_meters import TensorAverageMeterDict

from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter
import time
import os
import statistics
from collections import deque
from hydra.utils import instantiate
from loguru import logger
from rich.progress import track
from rich.console import Console
from rich.panel import Panel
from rich.live import Live
console = Console()

class TD3(BaseAlgo):
    def __init__(self,
                 env: BaseTask,
                 config,
                 log_dir=None,
                 device='cpu'):

        self.device = device
        self.env = env
        self.config = config
        self.log_dir = log_dir
        self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)

        self.start_time = 0
        self.stop_time = 0
        self.collection_time = 0
        self.learn_time = 0

        self._init_config()

        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0

        # Book keeping
        self.ep_infos = []
        self.rewbuffer = deque(maxlen=100)
        self.lenbuffer = deque(maxlen=100)
        self.cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        self.cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        self.eval_callbacks: list[RL_EvalCallback] = []
        self.episode_env_tensors = TensorAverageMeterDict()
        _ = self.env.reset_all()

    def _init_config(self):
        # Env related Config
        self.num_envs = self.env.config.num_envs
        self.algo_obs_dim_dict = self.env.config.robot.algo_obs_dim_dict
        self.num_act = self.env.config.robot.actions_dim
        self.max_action = self.env.action_space.high[0]

        # Logging related Config
        self.save_interval = self.config.save_interval

        # Training related Config
        self.num_learning_iterations = self.config.num_learning_iterations
        self.load_optimizer = self.config.load_optimizer

        # Algorithm related Config
        self.buffer_size = self.config.buffer_size
        self.batch_size = self.config.batch_size
        self.gamma = self.config.gamma
        self.tau = self.config.tau
        self.policy_noise = self.config.policy_noise
        self.noise_clip = self.config.noise_clip
        self.policy_freq = self.config.policy_freq
        self.actor_learning_rate = self.config.actor_learning_rate
        self.critic_learning_rate = self.config.critic_learning_rate
        self.expl_noise = self.config.expl_noise
        self.start_timesteps = self.config.start_timesteps

    def setup(self):
        logger.info("Setting up TD3")
        self._setup_models_and_optimizer()
        logger.info("Setting up Replay Buffer")
        self._setup_storage()

    def _setup_models_and_optimizer(self):
        # Actor and Critics
        self.actor = TD3Actor(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.actor,
            num_actions=self.num_act,
            max_action=self.max_action
        ).to(self.device)
        self.actor_target = TD3Actor(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.actor,
            num_actions=self.num_act,
            max_action=self.max_action
        ).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic_1 = TD3Critic(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.critic,
            num_actions=self.num_act
        ).to(self.device)
        self.critic_2 = TD3Critic(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.critic,
            num_actions=self.num_act
        ).to(self.device)
        self.critic_1_target = TD3Critic(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.critic,
            num_actions=self.num_act
        ).to(self.device)
        self.critic_2_target = TD3Critic(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.critic,
            num_actions=self.num_act
        ).to(self.device)
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.critic_2_target.load_state_dict(self.critic_2.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_learning_rate)
        self.critic_optimizer = optim.Adam(list(self.critic_1.parameters()) + list(self.critic_2.parameters()), lr=self.critic_learning_rate)

    def _setup_storage(self):
        self.storage = ReplayBuffer(self.num_envs, self.buffer_size, self.algo_obs_dim_dict, self.num_act, self.device)

    def _train_mode(self):
        self.actor.train()
        self.critic_1.train()
        self.critic_2.train()

    def _eval_mode(self):
        self.actor.eval()
        self.critic_1.eval()
        self.critic_2.eval()

    def load(self, ckpt_path):
        if ckpt_path is not None:
            logger.info(f"Loading checkpoint from {ckpt_path}")
            loaded_dict = torch.load(ckpt_path, map_location=self.device)
            self.actor.load_state_dict(loaded_dict["actor_model_state_dict"])
            self.actor_target.load_state_dict(loaded_dict["actor_model_state_dict"])
            self.critic_1.load_state_dict(loaded_dict["critic_1_model_state_dict"])
            self.critic_2.load_state_dict(loaded_dict["critic_2_model_state_dict"])
            self.critic_1_target.load_state_dict(loaded_dict["critic_1_model_state_dict"])
            self.critic_2_target.load_state_dict(loaded_dict["critic_2_model_state_dict"])

            if self.load_optimizer:
                self.actor_optimizer.load_state_dict(loaded_dict["actor_optimizer_state_dict"])
                self.critic_optimizer.load_state_dict(loaded_dict["critic_optimizer_state_dict"])
            
            self.current_learning_iteration = loaded_dict["iter"]
            self.tot_timesteps = self.current_learning_iteration * self.num_envs
            logger.info(f"Successfully loaded checkpoint. Resuming from iteration {self.current_learning_iteration}")
            return loaded_dict.get("infos")

    def save(self, path, infos=None):
        logger.info(f"Saving checkpoint to {path}")
        torch.save({
            'actor_model_state_dict': self.actor.state_dict(),
            'critic_1_model_state_dict': self.critic_1.state_dict(),
            'critic_2_model_state_dict': self.critic_2.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
        }, path)

    def learn(self):
        obs_dict = self.env.reset_all()
        for obs_key in obs_dict.keys():
            obs_dict[obs_key] = obs_dict[obs_key].to(self.device)
            
        self._train_mode()

        tot_iter = self.num_learning_iterations
        
        for it in track(range(self.current_learning_iteration, tot_iter), description="Learning Iterations"):
            self.start_time = time.time()

            # Select action randomly or from policy
            if self.tot_timesteps < self.start_timesteps:
                actions = torch.rand((self.num_envs, self.num_act), device=self.device) * 2 - 1
            else:
                actions = self.actor.act(obs_dict["actor_obs"])
                noise = torch.randn_like(actions) * self.expl_noise
                actions = (actions + noise).clamp(-self.max_action, self.max_action)

            # Perform action
            actor_state = {"actions": actions}
            next_obs_dict, rewards, dones, infos = self.env.step(actor_state)
            for obs_key in next_obs_dict.keys():
                next_obs_dict[obs_key] = next_obs_dict[obs_key].to(self.device)
            rewards, dones = rewards.to(self.device), dones.to(self.device)

            # Store data in replay buffer
            self.storage.add(obs_dict, actions, next_obs_dict, rewards, dones)

            # Update current obs
            obs_dict = next_obs_dict

            self.collection_time = time.time() - self.start_time

            # Train agent after collecting sufficient data
            loss_dict = {}
            if self.tot_timesteps >= self.start_timesteps:
                loss_dict = self._training_step(it)
            
            self.learn_time = time.time() - self.start_time - self.collection_time

            # Logging
            self._process_env_step_logging(rewards, dones, infos)
            log_dict = {
                'it': it,
                'loss_dict': loss_dict,
                'collection_time': self.collection_time,
                'learn_time': self.learn_time,
                'ep_infos': self.ep_infos,
                'rewbuffer': self.rewbuffer,
                'lenbuffer': self.lenbuffer,
                'num_learning_iterations': tot_iter
            }
            self._post_epoch_logging(log_dict)
            
            if (it + 1) % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f'model_{it+1}.pt'))
            
            self.ep_infos.clear()
            self.current_learning_iteration = it
            self.tot_timesteps += self.num_envs

        self.save(os.path.join(self.log_dir, f'model_{self.current_learning_iteration}.pt'))

    def _training_step(self, total_it):
        loss_dict = {'Critic': 0, 'Actor': 0}
        
        # Sample replay buffer 
        data = self.storage.sample(self.batch_size)

        with torch.no_grad():
            # Select action according to policy and add clipped noise
            noise = (torch.randn_like(data.actions) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(data.next_obs["actor_obs"]) + noise).clamp(-self.max_action, self.max_action)

            # Compute the target Q value
            target_Q1 = self.critic_1_target(data.next_obs["critic_obs"], next_action)
            target_Q2 = self.critic_2_target(data.next_obs["critic_obs"], next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = data.rewards.unsqueeze(1) + (~data.dones.unsqueeze(1)) * self.gamma * target_Q

        # Get current Q estimates
        current_Q1 = self.critic_1(data.obs["critic_obs"], data.actions)
        current_Q2 = self.critic_2(data.obs["critic_obs"], data.actions)

        # Compute critic loss
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        loss_dict['Critic'] = critic_loss.item()

        # Optimize the critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Delayed policy updates
        if total_it % self.policy_freq == 0:
            # Compute actor loss
            actor_loss = -self.critic_1(data.obs["critic_obs"], self.actor(data.obs["actor_obs"])).mean()
            loss_dict['Actor'] = actor_loss.item()
            
            # Optimize the actor 
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            # Update the frozen target models
            for param, target_param in zip(self.critic_1.parameters(), self.critic_1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.critic_2.parameters(), self.critic_2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return loss_dict

    def _process_env_step_logging(self, rewards, dones, infos):
        if self.log_dir is not None:
            if 'episode' in infos:
                self.ep_infos.append(infos['episode'])
            self.cur_reward_sum += rewards
            self.cur_episode_length += 1
            new_ids = (dones > 0).nonzero(as_tuple=False)
            self.rewbuffer.extend(self.cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
            self.lenbuffer.extend(self.cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
            self.cur_reward_sum[new_ids] = 0
            self.cur_episode_length[new_ids] = 0

    def _post_epoch_logging(self, log_dict, width=80, pad=35):
        self.tot_time += log_dict['collection_time'] + log_dict['learn_time']
        iteration_time = log_dict['collection_time'] + log_dict['learn_time']

        ep_string = f''
        if log_dict['ep_infos']:
            for key in log_dict['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in log_dict['ep_infos']:
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, log_dict['it'])
                ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        fps = int(self.num_envs / (iteration_time + 1e-8))
        
        # Log losses
        for loss_key, loss_value in log_dict['loss_dict'].items():
            self.writer.add_scalar(f'Loss/{loss_key}', loss_value, log_dict['it'])

        self.writer.add_scalar('Perf/total_fps', fps, log_dict['it'])
        if len(log_dict['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(log_dict['rewbuffer']), log_dict['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(log_dict['lenbuffer']), log_dict['it'])

        str_ = f" \033[1m Learning iteration {log_dict['it']}/{log_dict['num_learning_iterations']} \033[0m "

        if len(log_dict['rewbuffer']) > 0:
            log_string = (f"""{str_.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (Collection: {log_dict['collection_time']:.3f}s, Learning {log_dict['learn_time']:.3f}s)\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(log_dict['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(log_dict['lenbuffer']):.2f}\n""")
        else:
            log_string = (f"""{str_.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {log_dict['collection_time']:.3f}s, learning {log_dict['learn_time']:.3f}s)\n""")

        for k, v in log_dict['loss_dict'].items():
            log_string += f"""{f'{k} Loss:':>{pad}} {v:.4f}\n"""

        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (log_dict['it'] + 1) * (log_dict['num_learning_iterations'] - log_dict['it']):.1f}s\n""")
        log_string += f"Logging Directory: {self.log_dir}"

        with Live(Panel(log_string, title="Training Log"), refresh_per_second=1, console=console):
            pass

    ##########################################################################################
    # Code for Evaluation
    ##########################################################################################

    @property
    def inference_model(self):
        return {
            "actor": self.actor,
            "critic": self.critic_1 # Return one of the critics for potential use
        }

    def env_step(self, actor_state):
        obs_dict, rewards, dones, extras = self.env.step(actor_state)
        actor_state.update(
            {"obs": obs_dict, "rewards": rewards, "dones": dones, "extras": extras}
        )
        return actor_state

    @torch.no_grad()
    def get_example_obs(self):
        obs_dict = self.env.reset_all()
        for obs_key in obs_dict.keys():
            print(obs_key, sorted(self.env.config.obs.obs_dict[obs_key]))
        # move to cpu
        for k in obs_dict:
            obs_dict[k] = obs_dict[k].cpu()
        return obs_dict

    @torch.no_grad()
    def evaluate_policy(self):
        self._create_eval_callbacks()
        self._pre_evaluate_policy()
        actor_state = self._create_actor_state()
        step = 0
        self.eval_policy = self._get_inference_policy()
        obs_dict = self.env.reset_all()
        init_actions = torch.zeros(self.env.num_envs, self.num_act, device=self.device)
        actor_state.update({"obs": obs_dict, "actions": init_actions})
        actor_state = self._pre_eval_env_step(actor_state)
        while True:
            actor_state["step"] = step
            actor_state = self._pre_eval_env_step(actor_state)
            actor_state = self.env_step(actor_state)
            actor_state = self._post_eval_env_step(actor_state)
            step += 1
        self._post_evaluate_policy()

    def _create_actor_state(self):
        return {"done_indices": [], "stop": False}

    def _create_eval_callbacks(self):
        if hasattr(self.config, 'eval_callbacks') and self.config.eval_callbacks is not None:
            for cb in self.config.eval_callbacks:
                self.eval_callbacks.append(instantiate(self.config.eval_callbacks[cb], training_loop=self))

    def _pre_evaluate_policy(self, reset_env=True):
        self._eval_mode()
        self.env.set_is_evaluating()
        if reset_env:
            _ = self.env.reset_all()

        for c in self.eval_callbacks:
            c.on_pre_evaluate_policy()

    def _post_evaluate_policy(self):
        for c in self.eval_callbacks:
            c.on_post_evaluate_policy()

    def _pre_eval_env_step(self, actor_state: dict):
        actions = self.eval_policy(actor_state["obs"]['actor_obs'])
        actor_state.update({"actions": actions})
        for c in self.eval_callbacks:
            actor_state = c.on_pre_eval_env_step(actor_state)
        return actor_state

    def _post_eval_env_step(self, actor_state):
        for c in self.eval_callbacks:
            actor_state = c.on_post_eval_env_step(actor_state)
        return actor_state

    def _get_inference_policy(self, device=None):
        self.actor.eval() # switch to evaluation mode
        if device is not None:
            self.actor.to(device)
        # For TD3, the deterministic actor output is the inference action
        return self.actor.act
