import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gc

from humanoidverse.agents.modules.td3_modules import TD3Actor, TD3TwinQCritic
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

def get_gpu_memory_info():
    """Get current GPU memory usage information"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return allocated, reserved, total
    return 0, 0, 0

class TD3(BaseAlgo):
    def __init__(self, env: BaseTask, config, log_dir=None, device='cpu'):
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

        # TD3 specific: policy update counter for delayed updates
        self.total_iterations = 0

    def _init_config(self):
        # Env related Config
        self.num_envs: int = self.env.config.num_envs
        self.algo_obs_dim_dict = self.env.config.robot.algo_obs_dim_dict
        self.num_act = self.env.config.robot.actions_dim

        # Logging related Config
        self.save_interval = self.config.save_interval
        
        # Training related Config
        self.num_steps_per_env = self.config.num_steps_per_env
        self.load_optimizer = self.config.load_optimizer
        self.num_learning_iterations = self.config.num_learning_iterations
        self.init_at_random_ep_len = self.config.init_at_random_ep_len

        # TD3 specific Config
        self.actor_learning_rate = self.config.actor_learning_rate
        self.critic_learning_rate = self.config.critic_learning_rate
        self.gamma = self.config.gamma
        self.tau = self.config.tau
        self.num_learning_epochs = self.config.num_learning_epochs
        self.num_mini_batches = self.config.num_mini_batches
        self.max_grad_norm = self.config.max_grad_norm
        
        # TD3 specific parameters
        self.policy_delay = self.config.policy_delay
        self.target_noise = self.config.target_noise
        self.noise_clip = self.config.noise_clip
        self.exploration_noise = self.config.exploration_noise
        self.replay_buffer_size = self.config.replay_buffer_size

    def setup(self):
        allocated, reserved, total = get_gpu_memory_info()
        logger.info(f"Initial GPU memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, Total: {total:.2f}GB")
        
        logger.info("Setting up TD3")
        self._setup_models_and_optimizer()
        
        allocated, reserved, total = get_gpu_memory_info()
        logger.info(f"After models GPU memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
        
        logger.info(f"Setting up Storage")
        self._setup_storage()
        
        allocated, reserved, total = get_gpu_memory_info()
        logger.info(f"Final GPU memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

    def _setup_models_and_optimizer(self):
        self.actor = TD3Actor(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.actor,
            num_actions=self.num_act
        ).to(self.device)

        self.critic = TD3TwinQCritic(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.critic,
            num_actions=self.num_act
        ).to(self.device)

        # Target networks for stable learning
        self.target_actor = TD3Actor(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.actor,
            num_actions=self.num_act
        ).to(self.device)
        
        self.target_critic = TD3TwinQCritic(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config_dict=self.config.module_dict.critic,
            num_actions=self.num_act
        ).to(self.device)

        # Initialize target networks with same weights
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_learning_rate)

    def _setup_storage(self):
        # TD3 uses experience replay buffer with dynamic size adjustment
        total_obs_dim = sum(self.algo_obs_dim_dict.values())
        estimated_memory_per_step = (
            total_obs_dim * 2 + self.num_act + 2
        ) * self.num_envs * 4 / (1024**3)
        
        max_memory_gb = 2.0
        max_buffer_size = int(max_memory_gb / estimated_memory_per_step)
        actual_buffer_size = min(self.replay_buffer_size, max_buffer_size)
        
        if actual_buffer_size < self.replay_buffer_size:
            logger.warning(f"Reducing replay buffer size from {self.replay_buffer_size} to {actual_buffer_size} due to memory constraints")
        
        self.replay_buffer = ReplayBuffer(
            num_envs=self.num_envs,
            buffer_size=actual_buffer_size,
            obs_dim_dict=self.algo_obs_dim_dict,
            action_dim=self.num_act,
            device=self.device
        )
        
        self.actual_replay_buffer_size = actual_buffer_size

    def _eval_mode(self):
        self.actor.eval()
        self.critic.eval()

    def _train_mode(self):
        self.actor.train()
        self.critic.train()

    def load(self, ckpt_path):
        if ckpt_path is not None:
            logger.info(f"Loading checkpoint from {ckpt_path}")
            loaded_dict = torch.load(ckpt_path, map_location=self.device)
            self.actor.load_state_dict(loaded_dict["actor_model_state_dict"])
            self.critic.load_state_dict(loaded_dict["critic_model_state_dict"])
            self.target_actor.load_state_dict(loaded_dict["target_actor_model_state_dict"])
            self.target_critic.load_state_dict(loaded_dict["target_critic_model_state_dict"])
            
            if self.load_optimizer:
                self.actor_optimizer.load_state_dict(loaded_dict["actor_optimizer_state_dict"])
                self.critic_optimizer.load_state_dict(loaded_dict["critic_optimizer_state_dict"])
                    
            self.current_learning_iteration = loaded_dict["iter"]
            self.total_iterations = loaded_dict.get("total_iterations", 0)
            return loaded_dict["infos"]

    def save(self, path, infos=None):
        logger.info(f"Saving checkpoint to {path}")
        save_dict = {
            'actor_model_state_dict': self.actor.state_dict(),
            'critic_model_state_dict': self.critic.state_dict(),
            'target_actor_model_state_dict': self.target_actor.state_dict(),
            'target_critic_model_state_dict': self.target_critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'total_iterations': self.total_iterations,
            'infos': infos,
        }
            
        torch.save(save_dict, path)

    def learn(self):
        if self.init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, high=int(self.env.max_episode_length))
        
        obs_dict = self.env.reset_all()
        for obs_key in obs_dict.keys():
            obs_dict[obs_key] = obs_dict[obs_key].to(self.device)
            
        self._train_mode()

        num_learning_iterations = self.num_learning_iterations
        tot_iter = self.current_learning_iteration + num_learning_iterations
        
        for it in range(self.current_learning_iteration, tot_iter):
            self.start_time = time.time()

            obs_dict = self._rollout_step(obs_dict)
            
            # TD3 updates after collecting enough data - 降低训练启动门槛
            min_buffer_threshold = min(self.num_steps_per_env * 5, self.actual_replay_buffer_size // 20)
            if self.replay_buffer.pos > min_buffer_threshold or self.replay_buffer.full:
                loss_dict = self._training_step()
            else:
                loss_dict = {'Actor': 0.0, 'Critic': 0.0}
                # 添加调试信息
                if it % 10 == 0:
                    logger.info(f"TD3 waiting for more data: {self.replay_buffer.pos}/{min_buffer_threshold}, full: {self.replay_buffer.full}")

            self.stop_time = time.time()
            self.learn_time = self.stop_time - self.start_time

            # Logging
            log_dict = {
                'it': it,
                'loss_dict': loss_dict,
                'collection_time': self.collection_time,
                'learn_time': self.learn_time,
                'ep_infos': self.ep_infos,
                'rewbuffer': self.rewbuffer,
                'lenbuffer': self.lenbuffer,
                'num_learning_iterations': num_learning_iterations
            }
            self._post_epoch_logging(log_dict)
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(it)))
            self.ep_infos.clear()
        
        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, 'model_{}.pt'.format(self.current_learning_iteration)))

    def _rollout_step(self, obs_dict):
        with torch.inference_mode():
            for i in range(self.num_steps_per_env):
                current_obs = obs_dict.copy()
                actions = self.actor.act(obs_dict["actor_obs"], noise_scale=self.exploration_noise)

                actor_state = {"actions": actions}
                next_obs_dict, rewards, dones, infos = self.env.step(actor_state)
                
                for obs_key in next_obs_dict.keys():
                    next_obs_dict[obs_key] = next_obs_dict[obs_key].to(self.device)
                rewards, dones = rewards.to(self.device), dones.to(self.device)

                self.replay_buffer.add(
                    obs=current_obs,
                    action=actions,
                    next_obs=next_obs_dict,
                    reward=rewards,
                    done=dones.float()
                )

                obs_dict = next_obs_dict
                self.episode_env_tensors.add(infos["to_log"])
                self._process_env_step(rewards, dones, infos)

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

            self.stop_time = time.time()
            self.collection_time = self.stop_time - self.start_time
            self.start_time = self.stop_time

        return obs_dict

    def _process_env_step(self, rewards, dones, infos):
        self.actor.reset(dones)
        self.critic.reset(dones)

    def _training_step(self):
        loss_dict = {'Actor': 0, 'Critic': 0}

        for epoch in range(self.num_learning_epochs):
            for _ in range(self.num_mini_batches):
                available_samples = self.replay_buffer.pos if not self.replay_buffer.full else self.actual_replay_buffer_size
                # 调整批处理大小策略以确保足够大的批处理量
                batch_size = min(512, available_samples // 2, self.num_envs * 2)
                batch_size = max(batch_size, 64)
                
                batch_data = self.replay_buffer.sample(batch_size)
                loss_dict = self._update_td3_step(batch_data, loss_dict)

        num_updates = self.num_learning_epochs * self.num_mini_batches
        for key in loss_dict.keys():
            loss_dict[key] /= num_updates
            
        return loss_dict

    def _update_td3_step(self, batch_data, loss_dict):
        obs_dict = batch_data.obs
        actions = batch_data.actions
        rewards = batch_data.rewards.unsqueeze(1)
        next_obs_dict = batch_data.next_obs
        dones = batch_data.dones.unsqueeze(1)
        
        obs = obs_dict['actor_obs']
        next_obs = next_obs_dict['actor_obs']

        # Update critic
        critic_loss = self._update_critic(obs_dict, actions, rewards, next_obs_dict, dones)
        loss_dict['Critic'] += critic_loss.item()

        # TD3: Delayed policy update
        if self.total_iterations % self.policy_delay == 0:
            # Pass the complete obs_dict instead of just actor_obs
            actor_loss = self._update_actor(obs_dict)
            loss_dict['Actor'] += actor_loss.item()
            self._soft_update_target_networks()
            
            # 添加调试信息
            if self.total_iterations % (self.policy_delay * 10) == 0:
                logger.info(f"TD3 Training - Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}")
                logger.info(f"Reward stats - Mean: {rewards.mean().item():.4f}, Min: {rewards.min().item():.4f}, Max: {rewards.max().item():.4f}")

        self.total_iterations += 1
        return loss_dict

    def _update_critic(self, obs_dict, actions, rewards, next_obs_dict, dones):
        with torch.no_grad():
            next_actions = self.target_actor(next_obs_dict['actor_obs'])
            noise = (torch.randn_like(next_actions) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
            next_actions = (next_actions + noise).clamp(-1, 1)
            
            next_q1, next_q2 = self.target_critic(next_obs_dict, next_actions)
            next_q = torch.min(next_q1, next_q2)
            target_q = rewards + (1 - dones) * self.gamma * next_q

        current_q1, current_q2 = self.critic(obs_dict, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        return critic_loss

    def _update_actor(self, obs_dict):
        # Extract actor observation from obs_dict
        if isinstance(obs_dict, dict):
            actor_obs = obs_dict['actor_obs']
        else:
            actor_obs = obs_dict
            obs_dict = self._create_obs_dict_for_critic(obs_dict)
        
        actions = self.actor(actor_obs)
        q1_value = self.critic.q1(obs_dict, actions)
        actor_loss = -q1_value.mean()
        
        # 诊断信息
        if self.total_iterations % (self.policy_delay * 20) == 0:
            with torch.no_grad():
                action_std = actions.std().item()
                action_mean = actions.mean().item()
                q_mean = q1_value.mean().item()
                logger.info(f"Actor Update - Q mean: {q_mean:.4f}, Action std: {action_std:.4f}, Action mean: {action_mean:.4f}")

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        return actor_loss

    def _soft_update_target_networks(self):
        for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        for target_param, param in zip(self.target_actor.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def _create_obs_dict_for_critic(self, obs_tensor):
        obs_dict = {}
        if isinstance(obs_tensor, dict):
            return obs_tensor
            
        start_idx = 0
        for obs_key in sorted(self.algo_obs_dim_dict.keys()):
            obs_dim = self.algo_obs_dim_dict[obs_key]
            obs_dict[obs_key] = obs_tensor[:, start_idx:start_idx + obs_dim]
            start_idx += obs_dim
            
        return obs_dict

    @property
    def inference_model(self):
        return {"actor": self.actor, "critic": self.critic}

    def _post_epoch_logging(self, log_dict, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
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

        train_log_dict = {}
        fps = int(self.num_steps_per_env * self.env.num_envs / (log_dict['collection_time'] + log_dict['learn_time']))
        train_log_dict['fps'] = fps
        train_log_dict['exploration_noise'] = self.exploration_noise

        env_log_dict = self.episode_env_tensors.mean_and_clear()
        env_log_dict = {f"Env/{k}": v for k, v in env_log_dict.items()}

        self._logging_to_writer(log_dict, train_log_dict, env_log_dict)

        str = f" \033[1m Learning iteration {log_dict['it']}/{self.current_learning_iteration + log_dict['num_learning_iterations']} \033[0m "

        if len(log_dict['rewbuffer']) > 0:
            log_string = (f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {train_log_dict['fps']:.0f} steps/s (Collection: {log_dict[
                            'collection_time']:.3f}s, Learning {log_dict['learn_time']:.3f}s)\n"""
                          f"""{'Exploration noise:':>{pad}} {train_log_dict['exploration_noise']:.3f}\n"""
                          f"""{'Mean reward:':>{pad}} {statistics.mean(log_dict['rewbuffer']):.2f}\n"""
                          f"""{'Mean episode length:':>{pad}} {statistics.mean(log_dict['lenbuffer']):.2f}\n""")
        else:
            log_string = (f"""{str.center(width, ' ')}\n\n"""
                          f"""{'Computation:':>{pad}} {train_log_dict['fps']:.0f} steps/s (collection: {log_dict[
                            'collection_time']:.3f}s, learning {log_dict['learn_time']:.3f}s)\n"""
                          f"""{'Exploration noise:':>{pad}} {train_log_dict['exploration_noise']:.3f}\n""")

        env_log_string = ""
        for k, v in env_log_dict.items():
            entry = f"{f'{k}:':>{pad}} {v:.4f}"
            env_log_string += f"{entry}\n"
        log_string += env_log_string
        log_string += ep_string
        log_string += (f"""{'-' * width}\n"""
                       f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
                       f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
                       f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
                       f"""{'ETA:':>{pad}} {self.tot_time / (log_dict['it'] + 1) * (
                               log_dict['num_learning_iterations'] - log_dict['it']):.1f}s\n""")
        log_string += f"Logging Directory: {self.log_dir}"

        with Live(Panel(log_string, title="Training Log"), refresh_per_second=4, console=console):
            pass

    def _logging_to_writer(self, log_dict, train_log_dict, env_log_dict):
        for loss_key, loss_value in log_dict['loss_dict'].items():
            self.writer.add_scalar(f'Loss/{loss_key}', loss_value, log_dict['it'])
        self.writer.add_scalar('Loss/actor_learning_rate', self.actor_learning_rate, log_dict['it'])
        self.writer.add_scalar('Loss/critic_learning_rate', self.critic_learning_rate, log_dict['it'])
        self.writer.add_scalar('Perf/total_fps', train_log_dict['fps'], log_dict['it'])
        self.writer.add_scalar('Perf/collection time', log_dict['collection_time'], log_dict['it'])
        self.writer.add_scalar('Perf/learning_time', log_dict['learn_time'], log_dict['it'])
        self.writer.add_scalar('Policy/exploration_noise', train_log_dict['exploration_noise'], log_dict['it'])
        if len(log_dict['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(log_dict['rewbuffer']), log_dict['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(log_dict['lenbuffer']), log_dict['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(log_dict['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(log_dict['lenbuffer']), self.tot_time)
        if len(env_log_dict) > 0:
            for k, v in env_log_dict.items():
                self.writer.add_scalar(k, v, log_dict['it'])

    # Evaluation methods (compatible with PPO interface)
    def env_step(self, actor_state):
        obs_dict, rewards, dones, extras = self.env.step(actor_state)
        actor_state.update({"obs": obs_dict, "rewards": rewards, "dones": dones, "extras": extras})
        return actor_state

    @torch.no_grad()
    def get_example_obs(self):
        obs_dict = self.env.reset_all()
        for obs_key in obs_dict.keys():
            print(obs_key, sorted(self.env.config.obs.obs_dict[obs_key]))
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
        if self.config.eval_callbacks is not None:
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
        self.actor.eval()
        if device is not None:
            self.actor.to(device)
        return self.actor.act_inference