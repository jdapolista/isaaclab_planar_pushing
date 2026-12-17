"""Nominal wrist-camera distillation configuration for SO-101 planar pushing."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from isaaclab_planar_pushing.tasks.planar_pushing import mdp

from .env_cfg import JOINTS, PolicyStateGroupCfg, SO101PlanarPushingEnvCfg, SO101SceneCfg


def _camera_renderer_cfg() -> MultiBackendRendererCfg:
    """Enable shadows on each supported renderer backend."""
    cfg = MultiBackendRendererCfg()
    cfg.newton_renderer.enable_shadows = True
    cfg.default.enable_shadows = True
    cfg.ovrtx.enable_shadows = True
    return cfg


POLICY_IMAGE_SIZE = (48, 64)
_FOCAL_LENGTH = 13.6
_HORIZONTAL_APERTURE = 20.955 * 80 / 64
WRIST_FOCAL_LENGTH_PIXELS = 80 * _FOCAL_LENGTH / _HORIZONTAL_APERTURE


@configclass
class SO101CameraSceneCfg(SO101SceneCfg):
    """Planar-pushing scene with the robot's wrist RGB camera."""

    wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(focal_length=_FOCAL_LENGTH, horizontal_aperture=_HORIZONTAL_APERTURE),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=["rgb"],
        width=80,
        height=60,
        update_period=1.0 / 30.0,
        update_latest_camera_pose=True,
        renderer_cfg=_camera_renderer_cfg(),
    )


@configclass
class WristImageCfg(ObsGroup):
    """Two-frame, policy-resolution wrist RGB observations."""

    image = ObsTerm(
        func=mdp.wrist_rgb,
        params={
            "sensor_cfg": SceneEntityCfg("wrist_camera"),
            "exposure_range": (0.75, 1.25),
            "contrast_range": (0.85, 1.15),
            "white_balance_range": (0.90, 1.10),
            "brightness_range": (-0.05, 0.05),
            "gamma_range": (1.0, 1.0),
            "blur_range": (0.0, 0.0),
            "history_length": 2,
            "projection_size": POLICY_IMAGE_SIZE,
            "focal_length_pixels": WRIST_FOCAL_LENGTH_PIXELS,
            "focal_scale_range": (1.0, 1.0),
            "principal_point_pixels": 0.0,
            "radial_distortion_range": (0.0, 0.0),
        },
        noise=UniformNoiseCfg(n_min=-0.025, n_max=0.025),
    )

    def __post_init__(self):
        self.enable_corruption = True


@configclass
class ProprioceptionCfg(ObsGroup):
    """Deployable joint feedback, targets, and previous arm action."""

    joint_pos = ObsTerm(
        func=mdp.encoder_joint_pos,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINTS)},
        noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINTS)},
        noise=UniformNoiseCfg(n_min=-0.02, n_max=0.02),
    )
    joint_target = ObsTerm(
        func=mdp.encoder_joint_target,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINTS)},
        noise=UniformNoiseCfg(n_min=-0.005, n_max=0.005),
    )
    previous_action = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CameraObservationsCfg:
    """Student camera inputs and the state teacher's policy observations."""

    wrist_rgb: WristImageCfg = WristImageCfg()
    proprioception: ProprioceptionCfg = ProprioceptionCfg()
    teacher_state: PolicyStateGroupCfg = PolicyStateGroupCfg()


@configclass
class SO101PlanarPushingCameraEnvCfg(SO101PlanarPushingEnvCfg):
    """Camera student environment distilled from the planar-pushing state teacher."""

    scene: SO101CameraSceneCfg = SO101CameraSceneCfg(num_envs=1024, env_spacing=0.9, replicate_physics=True)
    observations: CameraObservationsCfg = CameraObservationsCfg()

    def play_mode(self):
        super().play_mode()
        self.observations.wrist_rgb.enable_corruption = False
        self.observations.proprioception.enable_corruption = False
