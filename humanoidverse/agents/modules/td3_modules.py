from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import BaseModule

class TD3Actor(nn.Module):
    def __init__(self,
                 obs_dim_dict,
                 module_config_dict,
                 num_actions,
                 max_action):
        super(TD3Actor, self).__init__()
        self.max_action = max_action

        # 确保输出维度被正确设置为动作维度
        for idx, output_dim in enumerate(module_config_dict['output_dim']):
            if output_dim == 'robot_action_dim':
                module_config_dict['output_dim'][idx] = num_actions
        
        self.actor_module = BaseModule(obs_dim_dict, module_config_dict)

    def forward(self, actor_obs):
        # BaseModule的输出已经是MLP的最后一层
        # TD3的actor输出确定性动作，通常使用tanh激活函数将输出限制在[-1, 1]
        action = torch.tanh(self.actor_module(actor_obs))
        return action * self.max_action

    def act(self, actor_obs):
        # 提供一个与PPO actor兼容的接口
        return self.forward(actor_obs)

class TD3Critic(nn.Module):
    def __init__(self,
                 obs_dim_dict,
                 module_config_dict,
                 num_actions):
        super(TD3Critic, self).__init__()

        # Critic需要处理状态和动作的拼接输入
        # 我们将修改module_config_dict以适应BaseModule
        
        # 1. 计算拼接后的总输入维度
        total_input_dim = 0
        for key in module_config_dict['input_dim']:
            total_input_dim += obs_dim_dict[key]
        total_input_dim += num_actions

        # 2. 创建一个新的obs_dim_dict和module_config_dict给BaseModule
        #    这样BaseModule就可以处理拼接后的向量
        critic_obs_dim_dict = {"concatenated_input": total_input_dim}
        critic_module_config_dict = module_config_dict.copy()
        critic_module_config_dict['input_dim'] = ["concatenated_input"]
        
        # 确保输出维度为1 (Q-value)
        for idx, output_dim in enumerate(critic_module_config_dict['output_dim']):
            if output_dim == '1':
                critic_module_config_dict['output_dim'][idx] = 1

        self.critic_module = BaseModule(critic_obs_dim_dict, critic_module_config_dict)

    def forward(self, critic_obs, action):
        # critic_obs 是一个字典, 我们需要从中提取所有需要的观测值
        # BaseModule内部会处理拼接，但这里我们需要手动拼接obs和action
        obs_tensors = []
        for key in self.critic_module.input_keys:
            # 我们的BaseModule配置现在只有一个key: "concatenated_input"
            # 所以这个循环不会按预期工作。我们需要手动拼接。
            # 我们回到原始的critic_obs字典来获取观测值
            pass

        # 从原始的critic_obs字典中提取并拼接观测值
        # 注意：BaseModule的input_keys是根据原始配置设置的，所以我们可以用它
        obs_list = [critic_obs[key] for key in self.critic_module.input_keys]
        obs_cat = torch.cat(obs_list, dim=-1)
        
        # 拼接状态和动作
        concatenated_input = torch.cat([obs_cat, action], dim=-1)
        
        # 将拼接后的张量包装成字典以匹配BaseModule的输入格式
        input_dict = {"concatenated_input": concatenated_input}
        
        q_value = self.critic_module(input_dict)
        return q_value

    def evaluate(self, critic_obs, action):
        # 提供一个与PPO critic兼容的接口
        return self.forward(critic_obs, action)