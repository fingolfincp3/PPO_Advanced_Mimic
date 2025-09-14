from __future__ import annotations
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import BaseModule

class TD3Actor(nn.Module):
    def __init__(self,
                obs_dim_dict,
                module_config_dict,
                num_actions,
                action_scale=1.0,
                action_bias=0.0):
        super(TD3Actor, self).__init__()

        # Process module config for TD3 actor (deterministic policy)
        module_config_dict = self._process_module_config(module_config_dict, num_actions)

        self.actor_module = BaseModule(obs_dim_dict, module_config_dict)
        
        self.num_actions = num_actions
        self.action_scale = action_scale
        self.action_bias = action_bias

    def _process_module_config(self, module_config_dict, num_actions):
        # TD3 actor outputs deterministic actions, so output dim is num_actions
        for idx, output_dim in enumerate(module_config_dict['output_dim']):
            if output_dim == 'robot_action_dim':
                module_config_dict['output_dim'][idx] = num_actions
        return module_config_dict

    @property
    def actor(self):
        return self.actor_module

    def reset(self, dones=None):
        pass

    def forward(self, obs):
        """
        Forward pass that returns deterministic actions
        """
        action = self.actor(obs)
        # Apply tanh to bound actions
        action = torch.tanh(action)
        # Scale and shift actions
        action = action * self.action_scale + self.action_bias
        return action

    def act(self, obs, noise_scale=0.0):
        """
        Interface compatible with PPO - returns action with optional noise for exploration
        """
        action = self.forward(obs)
        
        # Add exploration noise during training
        if noise_scale > 0.0:
            noise = torch.randn_like(action) * noise_scale
            action = action + noise
            # Clamp to action bounds
            action = torch.clamp(action, 
                               self.action_bias - self.action_scale,
                               self.action_bias + self.action_scale)
        
        return action

    def act_inference(self, obs):
        """
        Deterministic action for inference (compatible with PPO interface)
        """
        return self.forward(obs)

    def to_cpu(self):
        self.actor = deepcopy(self.actor).to('cpu')


class TD3TwinQCritic(nn.Module):
    def __init__(self,
                obs_dim_dict,
                module_config_dict,
                num_actions):
        super(TD3TwinQCritic, self).__init__()

        self.num_actions = num_actions
        self.obs_dim_dict = obs_dim_dict
        
        # Calculate total observation dimension correctly
        # Sum all observation dimensions to get the total input size
        self.total_obs_dim = sum(obs_dim_dict.values())
        self.total_input_dim = self.total_obs_dim + num_actions
        
        print(f"TD3TwinQCritic - Obs dims: {obs_dim_dict}")
        print(f"TD3TwinQCritic - Total obs dim: {self.total_obs_dim}, Action dim: {num_actions}")
        print(f"TD3TwinQCritic - Total input dim: {self.total_input_dim}")
        
        # Create modified config for Q-networks that includes action dimension
        q_module_config_dict = self._create_q_network_config(module_config_dict, obs_dim_dict, num_actions)
        
        # Create twin Q-networks with correct input dimension
        self.q1_module = BaseModule({'q_input': self.total_input_dim}, q_module_config_dict)
        self.q2_module = BaseModule({'q_input': self.total_input_dim}, q_module_config_dict)

    def _create_q_network_config(self, module_config_dict, obs_dim_dict, num_actions):
        """
        Create configuration for Q-networks that includes action dimensions
        """
        q_config = module_config_dict.copy()
        # Modify input dimension to be the concatenated obs+action
        q_config['input_dim'] = ['q_input']  # Single input that combines obs and actions
        return q_config

    def reset(self, dones=None):
        pass

    def forward(self, obs, actions):
        """
        Forward pass for both Q-networks
        Returns Q-values from both networks
        """
        # Concatenate all observations into a single tensor
        if isinstance(obs, dict):
            # Concatenate all observation types
            obs_list = []
            for key in sorted(obs.keys()):  # Sort for consistent order
                obs_list.append(obs[key])
            obs_concat = torch.cat(obs_list, dim=-1)
        else:
            obs_concat = obs
            
        # Concatenate observations and actions
        obs_action = torch.cat([obs_concat, actions], dim=-1)
        
        q1_value = self.q1_module(obs_action)
        q2_value = self.q2_module(obs_action)
        
        return q1_value, q2_value

    def q1(self, obs, actions):
        """
        Return Q1 value only
        """
        if isinstance(obs, dict):
            obs_list = []
            for key in sorted(obs.keys()):
                obs_list.append(obs[key])
            obs_concat = torch.cat(obs_list, dim=-1)
        else:
            obs_concat = obs
            
        obs_action = torch.cat([obs_concat, actions], dim=-1)
        return self.q1_module(obs_action)

    def q2(self, obs, actions):
        """
        Return Q2 value only
        """
        if isinstance(obs, dict):
            obs_list = []
            for key in sorted(obs.keys()):
                obs_list.append(obs[key])
            obs_concat = torch.cat(obs_list, dim=-1)
        else:
            obs_concat = obs
            
        obs_action = torch.cat([obs_concat, actions], dim=-1)
        return self.q2_module(obs_action)

    def evaluate(self, obs, actions):
        """
        Interface compatible with PPO critic - returns minimum of twin Q values
        """
        q1, q2 = self.forward(obs, actions)
        return torch.min(q1, q2)


class TD3ValueCritic(nn.Module):
    """
    Optional value function for TD3 (if needed for compatibility)
    """
    def __init__(self,
                obs_dim_dict,
                module_config_dict):
        super(TD3ValueCritic, self).__init__()

        self.value_module = BaseModule(obs_dim_dict, module_config_dict)

    def reset(self, dones=None):
        pass

    def forward(self, obs):
        """
        Forward pass for value function
        """
        if isinstance(obs, dict):
            # Concatenate all observation types
            obs_list = []
            for key in sorted(obs.keys()):
                obs_list.append(obs[key])
            obs_concat = torch.cat(obs_list, dim=-1)
        else:
            obs_concat = obs
            
        return self.value_module(obs_concat)

    def evaluate(self, obs):
        """
        Interface compatible with PPO critic
        """
        return self.forward(obs)