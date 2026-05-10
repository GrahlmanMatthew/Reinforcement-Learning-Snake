import os

# Training hyperparameters
LR: float = float(os.environ.get("LR", 0.001))
GAMMA: float = float(os.environ.get("GAMMA", 0.9))
EPSILON_START: float = 1.0
EPSILON_MIN: float = 0.01
EPSILON_DECAY: float = 0.995
BATCH_SIZE: int = 128
MEMORY_CAPACITY: int = 100_000
TARGET_UPDATE_FREQ: int = 100  # update target network every N agent steps

# Training run defaults
DEFAULT_EPISODES: int = 1000
CHECKPOINT_FREQ: int = 100  # save checkpoint every N episodes
RENDER_FPS: int = 24  # FPS when rendering during training
WATCH_FPS: int = 10  # FPS when watching a trained agent

# Step limit per episode prevents infinite loops
# Grows with snake length so long snakes still have time to manoeuvre
STEP_LIMIT_BASE: int = 100
STEP_LIMIT_PER_SEGMENT: int = 20
