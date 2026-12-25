"""B492-00 六自由度刚体无人机仿真与四阶段强化学习课程环境包。"""

from .specs import B492PhysicalSpec, MotorSpec, load_b492_spec
from .dynamics import B492RigidBodySim, B492State, run_physics_self_checks
from .sensors import B492SensorSuite, LidarScanSummary, ImuSample
from .curriculum_env import B492CurriculumEnv, STAGE_NAMES
from .ppo_trainer import CurriculumPPOTrainer, evaluate_policy

__all__ = [
    "B492PhysicalSpec",
    "MotorSpec",
    "load_b492_spec",
    "B492RigidBodySim",
    "B492State",
    "run_physics_self_checks",
    "B492SensorSuite",
    "LidarScanSummary",
    "ImuSample",
    "B492CurriculumEnv",
    "STAGE_NAMES",
    "CurriculumPPOTrainer",
    "evaluate_policy",
]
