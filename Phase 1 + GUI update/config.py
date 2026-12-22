GRID_SIZE = 6
DEFAULT_MAP_SEED = 2024
# Map layouts used to train the bundled Q-tables.
TRAINED_MAP_SEEDS = (2024,)

FOREST_DENSITY = 0.70

INITIAL_FOREST_HEALTH = 100
FIRE_DAMAGE_PER_TICK = 10
FIRE_NEW_TICK_GRACE = 4
FIRE_PEAK_PROBABILITY = 0.5
FIRE_PROBABILITY_SIGMA = 12.5
FIRE_TICK_SUBDIVISIONS = 2
CARRYING_MOVE_TICK_COST = 1.5

BUCKET_CAPACITY_UNITS = 3
WATER_UNIT_LITERS = 10
WATER_SOURCE_INITIAL_UNITS = 3
RANDOM_WATER_SOURCE_COUNT_RANGES = {
    6: (3, 6),
    8: (8, 12),
}
YOUNG_FIRE_WATER_UNITS = 1
MATURE_FIRE_WATER_UNITS = 2

FOREST_HEALTH_LOSS_REWARD = -0.01
STEP_COST_REWARD = 0.0
EXTINGUISH_END_BONUS = 100.0

GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_PER_EPISODE = 0.999
ALPHA_VALUES = (0.01, 0.02, 0.05, 0.1, 0.3)
GAMMA_VALUES = (0.9, 0.95, 0.99)
EPSILON_DECAYS = (0.999, 0.9995)
N_STEP_VALUES = (3, 5, 7, 10, 13, 20, 30, 40, 50)

LOCAL_VIEW_RADIUS = 2
FULL_STATE_WINDOW_RADIUS = 1
FIRE_HIDDEN_RADIUS = 1
LOCAL_VIEW_SIZE = 5
DISTANCE_BUCKETS = (0, 1, 2, 3, 4, 6, 7)
FIRE_HIDDEN = False
VIEW_MODE = "full"

FIRE_ONLY_CALIBRATION_EPISODES = 1000
RANDOM_CALIBRATION_EPISODES = 1000
MAX_EPISODE_ACTIONS_MULTIPLIER = 10

# Fire-spread seed splits prevent training data from appearing in validation
# or test episodes. The default test set contains seeds 1000 through 1099.
# Each training seed gets its own pool of fire seeds. All pools stay outside
# validation (500–999) and test (1000–1499).
TRAINING_FIRE_SEEDS = tuple(range(10000, 11000))  # Backward-compatible default
TRAINING_FIRE_POOLS = tuple(
    tuple(range(10000 + seed * 1000, 11000 + seed * 1000))
    for seed in range(10)
)
VALIDATION_FIRE_SEEDS = tuple(range(500, 1000))
TEST_FIRE_SEEDS = tuple(range(1000, 1500))

FIXED_FIRE_POSITION = (5, 5)
FIXED_AGENT_POSITION = (0, 0)

ACTIONS = (
    "MOVE_N",
    "MOVE_E",
    "MOVE_S",
    "MOVE_W",
    "FILL",
    "DROP_N",
    "DROP_E",
    "DROP_S",
    "DROP_W",
    "WAIT",
)
ACTION_TO_ID = {name: index for index, name in enumerate(ACTIONS)}

MOVE_DELTAS = {
    "MOVE_N": (-1, 0),
    "MOVE_E": (0, 1),
    "MOVE_S": (1, 0),
    "MOVE_W": (0, -1),
}
DROP_DELTAS = {
    "DROP_N": (-1, 0),
    "DROP_E": (0, 1),
    "DROP_S": (1, 0),
    "DROP_W": (0, -1),
}
