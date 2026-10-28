from mto_env.EasyEnv import *
from gym.envs.registration import register


register(
    id='eCarrier-v1',
    entry_point='mto_env.EasyEnv:CarrySmallRectToTableEasy',
    max_episode_steps=800
)

register(
    id='eBeamSlider-v0',
    entry_point='mto_env.EasyEnv:SlideBeamEasy',
    max_episode_steps=800
)

register(
    id='eLifter-v0',
    entry_point='mto_env.EasyEnv:LiftSmallRectEasy',
    max_episode_steps=240
)

register(
    id='eObstacleTraverser-v1',
    entry_point='mto_env.EasyEnv:WalkingBumpyEasy',
    max_episode_steps=800
)

register(
    id='eHurdler-v0',
    entry_point='mto_env.EasyEnv:VerticalBarrierEasy',
    max_episode_steps=800
)

register(
    id='ePlatformJumper-v0',
    entry_point='mto_env.EasyEnv:FloatingPlatformEasy',
    max_episode_steps=800
)

register(
    id='eGapJumper-v0',
    entry_point='mto_env.EasyEnv:GapsEasy',
    max_episode_steps=800
)